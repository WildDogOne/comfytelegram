"""Async client for a ComfyUI server's HTTP + WebSocket API.

Talks directly to a running ComfyUI instance (POST /prompt, GET /history,
GET /view, GET /object_info, WS /ws) — no dependency on the `comfy` CLI,
since the bot needs to handle many concurrent users itself.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import aiohttp


class ComfyUIError(RuntimeError):
    """Raised when ComfyUI rejects a prompt or a job fails during execution."""


class NodeNotInstalledError(ComfyUIError):
    """`GET /object_info/<class_type>` answered 200 with an empty envelope:
    that node type isn't in this ComfyUI at all (an older core version, or
    a missing custom pack). Subclasses `ComfyUIError`, so callers that only
    care about "couldn't ask" keep working; callers that want to tell the
    user "your ComfyUI is too old" can catch this one first."""


def job_failed_message(prompt_id: str, detail: object) -> str:
    """Shared message shape for every `ComfyUIError` reporting a queued job
    that failed during execution — raised from the websocket event
    (`JobEvents.watch`) and from the `/history` status
    (`generation._run_graph`) alike, so the user sees the same shape no
    matter which path noticed the failure."""
    return f"ComfyUI job {prompt_id} failed: {detail}"


@dataclass
class JobProgress:
    """One event from `JobEvents.watch()`: either a step update
    (`node_id`/`value`/`max` set) or the terminal `done=True` event, which
    carries no node/value info. Callers already know the `prompt_id` they
    passed to `watch()`, so the event doesn't repeat it."""

    node_id: str | None
    value: int | None
    max: int | None
    done: bool = False


class ComfyClient:
    """Not thread-safe; create one per event loop. Use as an async context manager,
    or pass in a shared `aiohttp.ClientSession` you own the lifecycle of."""

    def __init__(
        self,
        http_base: str,
        ws_base: str,
        *,
        session: aiohttp.ClientSession | None = None,
    ):
        """`session`, if given, is used as-is and never closed by
        `__aexit__` — the caller owns its lifecycle. Otherwise a session is
        opened on `__aenter__` and closed on `__aexit__`."""
        self.http_base = http_base.rstrip("/")
        self.ws_base = ws_base.rstrip("/")
        self._session = session
        self._owns_session = session is None

    async def __aenter__(self) -> Self:
        """Open an owned `aiohttp.ClientSession` if none was passed in."""
        if self._session is None:
            self._session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Close the session, but only if this client opened it itself."""
        if self._owns_session and self._session is not None:
            await self._session.close()

    @property
    def session(self) -> aiohttp.ClientSession:
        """The active `aiohttp.ClientSession`. Raises if used outside the
        `async with` context (or before a passed-in session was set)."""
        if self._session is None:
            raise RuntimeError("ComfyClient must be used as an async context manager")
        return self._session

    async def get_node_info(self, class_type: str) -> dict[str, Any]:
        """`GET /object_info/<class_type>` — one node type's info, unwrapped
        from the `{class_type: {...}}` envelope the endpoint returns. An
        unknown class answers 200 with `{}`, so the unwrapping raises
        `NodeNotInstalledError` instead of a `KeyError` — callers already
        handle the `ComfyUIError` branch, and a node class not existing is
        a ComfyUI problem, not a parsing bug."""
        async with self.session.get(f"{self.http_base}/object_info/{class_type}") as resp:
            resp.raise_for_status()
            data = await resp.json()
        if class_type not in data:
            raise NodeNotInstalledError(f"ComfyUI doesn't know the node type {class_type!r}")
        return data[class_type]

    async def list_background_removal_models(self) -> list[str]:
        """The `LoadBackgroundRemovalModel` combo — the background-removal
        weights staged in ComfyUI's `models/background_removal/`, since
        that folder is what builds the list. Raises `NodeNotInstalledError`
        on a ComfyUI without core background removal."""
        info = await self.get_node_info("LoadBackgroundRemovalModel")
        return _enum_choices(info, "bg_removal_name")

    async def list_checkpoints(self) -> list[str]:
        """Checkpoint filenames ComfyUI has installed: single-file
        checkpoints (`CheckpointLoaderSimple`'s `ckpt_name` enum) plus
        split-loader UNET files (`UNETLoader`'s `unet_name` enum — the
        architecture models like Anima ship as; see `ModelProfile.loader`).
        Both are offered from the same `/model` list; which loader a given
        entry actually needs is decided later by profile resolution."""
        ckpt_info, unet_info = await asyncio.gather(
            self.get_node_info("CheckpointLoaderSimple"), self.get_node_info("UNETLoader")
        )
        return _enum_choices(ckpt_info, "ckpt_name") + _enum_choices(unet_info, "unet_name")

    async def list_loras(self) -> list[str]:
        """LoRA filenames ComfyUI has installed (from `LoraLoader`'s
        `lora_name` enum)."""
        info = await self.get_node_info("LoraLoader")
        return _enum_choices(info, "lora_name")

    async def list_samplers(self) -> list[str]:
        """Sampler names ComfyUI supports (from `KSampler`'s `sampler_name`
        enum)."""
        info = await self.get_node_info("KSampler")
        return _enum_choices(info, "sampler_name")

    async def list_schedulers(self) -> list[str]:
        """Scheduler names ComfyUI supports (from `KSampler`'s `scheduler`
        enum)."""
        info = await self.get_node_info("KSampler")
        return _enum_choices(info, "scheduler")

    async def get_system_stats(self) -> dict[str, Any]:
        """`GET /system_stats` — the raw device/system report. The part
        callers use is `devices[]`'s `vram_free`/`vram_total` (**bytes**),
        the device's real free/total VRAM, which already nets out loaded
        weights — see `generation._clamp_batch_for_vram`. (`torch_vram_*`
        only tracks torch's allocator pool; on a `cudaMallocAsync` backend
        that stays tiny and says nothing about real free VRAM.)"""
        async with self.session.get(f"{self.http_base}/system_stats") as resp:
            resp.raise_for_status()
            return await resp.json()

    async def queue_prompt(self, prompt: dict[str, Any], *, client_id: str) -> str:
        """`POST /prompt` — submit an API-format graph for execution.
        Returns the assigned `prompt_id`; raises `ComfyUIError` if ComfyUI
        rejects it (e.g. `required_input_missing`)."""
        payload = {"prompt": prompt, "client_id": client_id}
        async with self.session.post(f"{self.http_base}/prompt", json=payload) as resp:
            # check the status *before* touching the body: a reverse proxy
            # in front of ComfyUI answers 502 with an HTML error page, and
            # `resp.json()` would raise an aiohttp decode error instead of
            # the ComfyUIError every caller already catches
            if resp.status != 200:
                raise ComfyUIError(f"ComfyUI rejected prompt: {await resp.text()}")
            return (await resp.json())["prompt_id"]

    async def get_history(self, prompt_id: str) -> dict[str, Any] | None:
        """`GET /history/<prompt_id>` — that job's status/outputs, or None
        if ComfyUI has no history entry for it (not yet finished, or an
        unknown id)."""
        async with self.session.get(f"{self.http_base}/history/{prompt_id}") as resp:
            resp.raise_for_status()
            data = await resp.json()
            return data.get(prompt_id)

    async def get_image_bytes(self, filename: str, subfolder: str, folder_type: str) -> bytes:
        """`GET /view` — download one output image's raw bytes, addressed
        by the `{filename, subfolder, type}` triple a history entry's
        `outputs` reports."""
        params = {"filename": filename, "subfolder": subfolder, "type": folder_type}
        async with self.session.get(f"{self.http_base}/view", params=params) as resp:
            resp.raise_for_status()
            return await resp.read()

    async def upload_image(
        self,
        source: Path | bytes,
        *,
        filename: str | None = None,
        subfolder: str = "",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Upload a file into ComfyUI's `input` directory, for a subsequent LoadImage.

        `source` may be a `Path` (read from disk, `filename` defaults to
        `path.name`) or raw `bytes` (`filename` required, since there's no
        path to infer one from — e.g. a bot forwarding an image it already
        holds in memory, without writing it to disk first).
        """
        if isinstance(source, Path):
            payload = source.read_bytes()
            name = filename or source.name
        else:
            if filename is None:
                raise ValueError("filename is required when uploading raw bytes")
            payload = source
            name = filename

        data = aiohttp.FormData()
        data.add_field("image", payload, filename=name)
        data.add_field("subfolder", subfolder)
        data.add_field("overwrite", "true" if overwrite else "false")
        async with self.session.post(f"{self.http_base}/upload/image", data=data) as resp:
            resp.raise_for_status()
            return await resp.json()

    @asynccontextmanager
    async def connect_events(self, *, client_id: str) -> AsyncIterator[JobEvents]:
        """Open the progress websocket for `client_id`.

        Must be entered *before* `queue_prompt` is called with that same
        `client_id`. ComfyUI targets every execution event at the
        submitting client's socket and drops it outright when that socket
        isn't connected yet — its `send_json` is `elif sid in self.sockets`,
        with no buffering and no replay. Queueing first therefore leaves a
        window where a job that finishes inside it (a warm model, a
        few-step turbo checkpoint, an execution-cache hit) fires its
        terminal event into the void, and the watcher then waits forever
        for an event that already happened.
        """
        url = f"{self.ws_base}/ws?clientId={client_id}"
        async with self.session.ws_connect(url) as ws:
            yield JobEvents(ws)


class JobEvents:
    """A live ComfyUI progress websocket, handed out by
    `ComfyClient.connect_events` so the connection can be established
    before the prompt it watches is submitted — see there for why."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self._ws = ws

    async def watch(self, prompt_id: str) -> AsyncIterator[JobProgress]:
        """Stream progress events for `prompt_id` until it's terminal.

        The final yielded event has done=True. The websocket stream itself
        doesn't carry output file references — follow up with
        `get_history(prompt_id)` for those. An `execution_error` or
        `execution_interrupted` for this prompt raises `ComfyUIError`
        instead of ending the stream — both mean the job will never finish.
        """
        async for msg in self._ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            event = json.loads(msg.data)
            etype = event.get("type")
            data = event.get("data", {})

            if etype == "progress" and data.get("prompt_id") == prompt_id:
                yield JobProgress(
                    node_id=data.get("node"),
                    value=data.get("value"),
                    max=data.get("max"),
                )
            elif (
                etype == "executing"
                and data.get("prompt_id") == prompt_id
                and data.get("node") is None
            ):
                # node becomes None once the whole prompt has finished executing
                yield JobProgress(node_id=None, value=None, max=None, done=True)
                return
            elif etype == "execution_error" and data.get("prompt_id") == prompt_id:
                raise ComfyUIError(job_failed_message(prompt_id, data))
            elif etype == "execution_interrupted" and data.get("prompt_id") == prompt_id:
                # a cancelled job never completes — waiting for the terminal
                # `executing{node: null}` event (or for `completed` in
                # /history, which ComfyUI may not write for interrupted
                # jobs) would hang the caller forever
                raise ComfyUIError(job_failed_message(prompt_id, "interrupted"))


def _enum_choices(node_info: dict[str, Any], input_name: str) -> list[str]:
    """Pull the enum choice list for one required input out of a
    `/object_info` node entry. ComfyUI has shipped an enum input in two
    shapes: the older `[[choice, ...], {...}]` pair (the choices *are*
    `[0]`, the dict is only a tooltip) and the newer
    `["COMBO", {"options": [...]}]` (the choices live in the dict). Both
    must be read: which one a node uses depends on the ComfyUI version
    *and* on the node, and taking the dict unconditionally would report
    the old shape's choices as empty. Returns `[]` if `input_name` isn't
    a required input or isn't enum-shaped."""
    required = (node_info.get("input") or {}).get("required") or {}
    spec = required.get(input_name)
    if not isinstance(spec, (list, tuple)) or not spec:
        return []
    if isinstance(spec[0], list):
        return [str(choice) for choice in spec[0]]
    if len(spec) > 1 and isinstance(spec[1], dict):
        options = spec[1].get("options")
        if isinstance(options, list):
            return [str(choice) for choice in options]
    return []
