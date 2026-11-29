"""Public-host relay backing comfytelegram's "🖌️ Draw Mask"/"🩹 Fix Artifact"
and "✏️ Detail Prompt" options (see the main repo's `handlers.py`/
`Settings.inpaint_relay_url`).

Deliberately dumb and generic: this service never talks to ComfyUI, never
sees the Telegram bot token, and doesn't know what a "hand" or a "mask" is
for — it just shuttles a source image in and a drawn mask (plus, for
"✏️ Detail Prompt", a one-shot prompt/denoise submitted alongside it) back
out, between comfytelegram (reachable only outbound, from a home box with
no public exposure) and a Telegram client opening this page as a WebApp
(https://core.telegram.org/bots/webapps). `Job.mode` ("mask",
"mask_prompt" or "regions") just picks which fields the editor page shows
next to its canvas — every job submits a mask either way, through the same
endpoint, and this relay never interprets any of it beyond that one
rendering decision. The one exception is `mode="pose"` (`/pose`'s editor):
a different page (`static/pose.html`) that submits OpenPose keypoint JSON
instead of a mask — still opaque here, just carried back.

Job state lives in memory only — a restart here just orphans whatever jobs
were in flight; comfytelegram's own `inpaint_job` table times them out on
its side instead of waiting forever. See the main repo's plan/README for
the full architecture.

Two trust boundaries:
  - `POST /jobs`, `PUT /jobs/{token}/embedding`, `GET /jobs/{token}/result`,
    `DELETE /jobs/{token}` are gated by a shared secret (`INPAINT_RELAY_SHARED_SECRET`) known only to
    comfytelegram and this relay.
  - `GET /jobs/{token}`, `GET /jobs/{token}/image`, `GET /jobs/{token}/meta`,
    `GET /jobs/{token}/embedding`, `POST /jobs/{token}/mask` have no such auth — they're the URLs
    Telegram's client itself opens/calls from the user's phone, so they're
    only as secret as the unguessable per-job token (same trust model as a
    Telegram file_id download link). This relay can't validate that a
    submission actually came from Telegram (it doesn't hold the bot token)
    — that check happens back on comfytelegram, against
    `Telegram.WebApp.initData`, before anything here is acted on.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

#: How long a job can sit undrawn (or drawn-but-unpicked-up) before it's
#: dropped from memory — an abandoned WebApp tab, or comfytelegram being
#: down, shouldn't grow this dict forever. Doesn't need to match
#: comfytelegram's own `INPAINT_JOB_TTL_SECONDS` — whichever side times a
#: job out first just means the other one gets a 404/None on its next
#: check, and both already handle that.
JOB_TTL_SECONDS = float(os.environ.get("INPAINT_RELAY_JOB_TTL_SECONDS", "1800"))


@dataclass
class Job:
    #: Exactly the bytes comfytelegram uploaded, served back verbatim to
    #: the editor page — never the thing anything gets generated from.
    #: Compression happens on the *bot* side before upload (see its
    #: `handlers._to_display_jpeg`), not here: this relay used to re-encode
    #: on arrival, which meant a ~19MB PNG crossed the internet only to be
    #: discarded at this end. `image_content_type` is sniffed from the
    #: bytes rather than trusted from the request, since it's what the
    #: browser is told to decode them as.
    image: bytes
    image_content_type: str
    created_at: float = field(default_factory=time.time)
    status: str = "pending"  # "pending" -> "submitted"
    #: "mask" (default, for "🖌️ Draw Mask"/"🩹 Fix Artifact" — just a canvas),
    #: "mask_prompt" (for "✏️ Detail Prompt" — the same canvas, plus
    #: editable positive/negative/denoise fields shown alongside it) or
    #: "regions" (for "🎨 Paint Regions" — the canvas splits the image into
    #: what's painted and the rest, with the whole-image positive/negative
    #: plus one prompt per side; see `region_prompts`). Set at creation from
    #: the `meta` comfytelegram sends (see `create_job`); pure rendering
    #: hint for the page, since every mode submits through the same
    #: `POST /jobs/{token}/mask`.
    mode: str = "mask"
    mask: bytes | None = None
    #: `positive_prompt`/`negative_prompt` start out holding whatever
    #: comfytelegram says this image's current prompt is (`create_job`'s
    #: `meta` — `GET /jobs/{token}/meta` hands them back so the editor can
    #: pre-fill its fields with something to edit down, rather than a blank
    #: box), for a `mode == "mask_prompt"` job only. `submit_mask`
    #: overwrites all three with whatever was actually submitted alongside
    #: the mask — `denoise` has no pre-fill (there's no "current" value to
    #: start it from, each detailer has its own fixed default), so it's
    #: `None` until then. One-shot either way: none of the three are saved
    #: anywhere beyond that one submission — see `DETAIL_PROMPT_CALLBACK_KIND`
    #: in the main package.
    positive_prompt: str | None = None
    negative_prompt: str | None = None
    denoise: float | None = None
    #: Read-only reference info for the page to display next to the
    #: editable fields (e.g. the detailer's own default steps/cfg/sampler/
    #: denoise) — set at creation from `meta`, this relay never reads it,
    #: just carries it through.
    readonly_info: dict[str, Any] | None = None
    #: Whether comfytelegram's tile-ControlNet experiment
    #: (`ModelProfile.detail_prompt_tile_controlnet`) is even relevant for
    #: this checkpoint at all (i.e. `tile_controlnet` is also set) — set at
    #: creation from `meta`, `False` for a plain "mask" job. The editor page
    #: hides its checkbox entirely when this is `False`, since there'd be
    #: nothing for it to actually turn on. `tile_controlnet_default` is that
    #: checkbox's starting checked state, mirroring the profile's own
    #: default at the moment the job was created — this relay never
    #: interprets either, just carries them through the same way as
    #: `readonly_info`.
    tile_controlnet_available: bool = False
    tile_controlnet_default: bool = False
    #: The actual submitted checkbox state, for a `mode == "mask_prompt"`
    #: job only — `None` until `submit_mask` runs, and always `None` for a
    #: plain "mask" job (which never shows the checkbox at all, so there's
    #: nothing to submit). Unlike `denoise`, there's no "blank means no
    #: override" here — a checkbox is always either checked or unchecked,
    #: so `submit_mask` always records a definite `True`/`False` for a
    #: `mask_prompt` job's submission, never leaves this `None`.
    tile_controlnet: bool | None = None
    #: Same "available"/"default"/submitted-value shape as
    #: `tile_controlnet_available`/`tile_controlnet_default`/
    #: `tile_controlnet` above, for comfytelegram's
    #: `PostProcessBaseParams.detailer_disable_lora` toggle — but *not*
    #: scoped to `mode == "mask_prompt"` the way the tile-ControlNet
    #: checkbox is: that one is specific to "✏️ Detail Prompt"'s own
    #: experiment, while this one is relevant to any detailer pass, so the
    #: editor page shows it for a plain "mask" job ("🖌️ Draw Mask") too, not
    #: just "mask_prompt" ("✏️ Detail Prompt"). `_available` is whether this
    #: image actually has any LoRAs attached at all — comfytelegram computes
    #: it off the image's own `GenerationParams.loras`, not anything this
    #: relay knows about — since toggling the checkbox is a no-op otherwise.
    detailer_disable_lora_available: bool = False
    detailer_disable_lora_default: bool = False
    detailer_disable_lora: bool | None = None
    #: `$name` autocomplete entries for a `mode == "mask_prompt"` job's
    #: prompt fields — `{"name", "kind", "preview"}` for the chat's saved
    #: characters and the user's favorites, which comfytelegram expands
    #: when the submission comes back. Display-only here, like
    #: `readonly_info`.
    references: list[dict[str, str]] = field(default_factory=list)
    #: `<lora:…>` autocomplete entries for the same prompt fields —
    #: `{"name", "strength", "preview"}` for the checkpoint profile's LoRAs —
    #: and the LoRAs the image was generated with (`{"name",
    #: "strength_model", "strength_clip"}`), shown read-only since typed
    #: tags add to them. Display-only here too; comfytelegram resolves the
    #: tags when the submission comes back.
    loras: list[dict[str, str]] = field(default_factory=list)
    active_loras: list[dict[str, Any]] = field(default_factory=list)
    #: "✨ Smart" select (a SAM point-prompted segmenter) — `{"decoder_url",
    #: "width", "height"}` from `meta` when comfytelegram has an image
    #: encoder staged, else `None` and the page never offers the button.
    #: `width`/`height` are the frame the encoder saw (the image resized to
    #: a longest side of 1024), which the page's decoder points live in.
    #: `embedding` is that encoder's output, uploaded separately after the
    #: job exists (`PUT /jobs/{token}/embedding`) so encoding never delays
    #: the editor button; opaque bytes here, decoded by the page.
    segmentation: dict[str, Any] | None = None
    embedding: bytes | None = None
    #: A mask the editor opens with already drawn (white = masked, the
    #: source's size) — comfytelegram's suggestion for a "🎭 Region LoRAs"
    #: region, from the optional `initial_mask` part of `POST /jobs`.
    #: Served verbatim by `GET /jobs/{token}/initial-mask`.
    initial_mask: bytes | None = None
    #: Where the editor's denoise override starts, checked: the regional
    #: LoRA pass's denoise for a "🎭 Region LoRAs" job. `None` leaves the
    #: override unchecked (the detailer's own default), as for any other
    #: "✏️ Detail Prompt".
    denoise_default: float | None = None
    #: A "regions" job's two region prompts — `[painted, rest]`, pre-filled
    #: from `meta["regions"]` (served back by `GET /jobs/{token}/meta`) and
    #: overwritten by `submit_mask` with what was submitted, each `None` if
    #: left blank. Always `None` for every other mode. `positive_prompt`/`negative_prompt` carry the
    #: whole-image prompt alongside them, same as for "mask_prompt".
    region_prompts: list[str | None] | None = None
    #: A "pose" job's OpenPose JSON: what the editor opens with
    #: (`meta["pose"]`, an object), then the submitted pose (a JSON string,
    #: `submit_mask`). Opaque here either way — comfytelegram validates it.
    #: `pose_has_background` says whether `image` is a photo to trace over
    #: or just a blank canvas (where the page has no photo to dim or hide).
    pose: Any = None
    pose_has_background: bool = False
    init_data: str | None = None


#: Largest pose JSON `submit_mask` accepts — a dozen people's 18 keypoints
#: are about 6KB.
MAX_POSE_BYTES = 64 * 1024

#: Largest mask `submit_mask` accepts. The editor exports a grayscale PNG
#: at the source's size, a few MB at most even for a 4096px upscale.
MAX_MASK_BYTES = 32 * 1024 * 1024

#: Largest `image`/`initial_mask` parts `POST /jobs` accepts. Secret-gated
#: like every job route, but jobs are held in RAM, so a leaked shared
#: secret must not turn into unbounded memory: comfytelegram sends a
#: display-JPEG-compressed source (`handlers._to_display_jpeg`), well
#: under this.
MAX_IMAGE_BYTES = 50 * 1024 * 1024

#: Largest body `PUT /jobs/{token}/embedding` accepts — the SAM encoder's
#: embedding tensor, a couple of MB.
MAX_EMBEDDING_BYTES = 10 * 1024 * 1024

#: Every `Job.mode` the relay has an editor page and submit path for.
#: An unknown mode (a bot-side typo, or meta from an incompatible build)
#: must 400 — silently falling back to the plain "mask" canvas would hide
#: the mismatch and hand the user the wrong editor.
KNOWN_JOB_MODES = {"mask", "mask_prompt", "regions", "pose"}

#: Only the editor pages run scripts: their own inline code,
#: `telegram-web-app.js`, and onnxruntime-web for "✨ Smart" select (pinned
#: to the exact version `index.html` loads, and integrity-checked there
#: too). `blob:` is how that page hands onnxruntime its hash-checked
#: `.mjs`; `wasm-unsafe-eval` lets it compile the matching `.wasm`.
#: `connect-src` stays open to https because the SAM decoder's URL is the
#: bot's setting (`sam_decoder_url`), which this relay never sees.
_EDITOR_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob: https://telegram.org/js/ "
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.29.0/; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' blob: data:; "
    "connect-src 'self' https:; "
    "worker-src 'self' blob:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none'"
)

#: Sent with every response. The token is in every URL, so no Referer.
_SECURITY_HEADERS = {
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


#: Magic-byte prefixes for the image formats comfytelegram can upload,
#: mapped to what `GET /jobs/{token}/image` should claim they are.
_IMAGE_SIGNATURES = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"RIFF", "image/webp"),
)


def _sniff_content_type(image: bytes) -> str:
    """The media type to serve `image` back as, read from its own leading
    bytes rather than from the upload's `Content-Type` header — the header
    is a claim, these are the file. Falls back to
    `application/octet-stream`, which browsers refuse to render as an
    image, making a wrong guess visible immediately instead of producing a
    silently blank editor canvas."""
    for signature, content_type in _IMAGE_SIGNATURES:
        if image.startswith(signature):
            return content_type
    logger.warning("Uploaded image matched no known signature; serving it untyped")
    return "application/octet-stream"


# No /docs, /redoc or /openapi.json: nothing here is meant to be explored.
app = FastAPI(title="inpaint-relay", docs_url=None, redoc_url=None, openapi_url=None)
_jobs: dict[str, Job] = {}


@app.middleware("http")
async def _add_security_headers(request: Request, call_next: Any) -> Response:
    response = await call_next(request)
    for name, value in _SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    return response


def _shared_secret() -> str:
    """Read the shared secret fresh from the environment on every check
    rather than caching it at import time, so a `docker compose up` that
    starts this before the env var is actually populated (or a bad
    deployment that forgets to set it) fails every authenticated request
    loudly instead of silently running with `None == None`-style auth."""
    secret = os.environ.get("INPAINT_RELAY_SHARED_SECRET")
    if not secret:
        raise HTTPException(
            status_code=503,
            detail="INPAINT_RELAY_SHARED_SECRET is not configured on this relay",
        )
    return secret


def require_shared_secret(request: Request) -> None:
    """FastAPI dependency gating comfytelegram's own job-management calls
    (create/poll/delete) — never applied to the routes Telegram's client
    itself opens/calls (see module docstring)."""
    expected = _shared_secret()
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")


def _get_job_or_404(token: str) -> Job:
    """The job for `token`, or a 404 — shared by every route below that
    needs an existing job rather than just checking one exists."""
    job = _jobs.get(token)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown or expired job")
    return job


def _prune_expired_jobs() -> None:
    """Drop jobs older than `JOB_TTL_SECONDS`. Called at the top of every
    request rather than on a separate background timer — this dict is
    small (one entry per in-flight mask draw across the whole bot), so an
    O(n) scan per request is cheap, and it keeps this file free of any
    asyncio-task-lifecycle bookkeeping."""
    cutoff = time.time() - JOB_TTL_SECONDS
    for token in [token for token, job in _jobs.items() if job.created_at < cutoff]:
        del _jobs[token]


def _parse_job_meta(value: Any) -> dict[str, Any]:
    """Decode the optional `meta` part of `POST /jobs` (JSON). Absent or
    malformed just means "no metadata, this is a plain mask job" — the
    common case, and the shape every job had before "✏️ Detail Prompt"
    started sending one. It used to be a base64'd `X-Job-Meta` header,
    until the autocomplete lists in it outgrew uvicorn's 16KB header
    limit."""
    if not isinstance(value, str) or not value:
        return {}
    try:
        decoded = json.loads(value)
    except ValueError:
        logger.warning("Ignoring malformed job meta")
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _parse_references(value: Any) -> list[dict[str, str]]:
    """`meta["references"]`, keeping only well-formed entries — the page
    renders these, so anything else is dropped rather than passed on."""
    if not isinstance(value, list):
        return []
    return [
        {
            "name": item["name"],
            "kind": str(item.get("kind", "")),
            "preview": str(item.get("preview", "")),
        }
        for item in value
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]


def _parse_loras(value: Any) -> list[dict[str, str]]:
    """`meta["loras"]`, keeping only well-formed entries (see `Job.loras`)."""
    if not isinstance(value, list):
        return []
    return [
        {
            "name": item["name"],
            "strength": item["strength"],
            "preview": str(item.get("preview", "")),
        }
        for item in value
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and isinstance(item.get("strength"), str)
    ]


def _parse_active_loras(value: Any) -> list[dict[str, Any]]:
    """`meta["active_loras"]`, keeping only well-formed entries (see
    `Job.active_loras`)."""
    if not isinstance(value, list):
        return []
    return [
        {
            "name": item["name"],
            "strength_model": float(item["strength_model"]),
            "strength_clip": float(item["strength_clip"]),
        }
        for item in value
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and isinstance(item.get("strength_model"), (int, float))
        and isinstance(item.get("strength_clip"), (int, float))
    ]


def _parse_denoise_default(value: Any) -> float | None:
    """`meta["denoise_default"]` if it's a usable denoise, else `None`."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if 0 < value <= 1 else None


def _parse_region_prompts(value: Any) -> list[str | None] | None:
    """`meta["regions"]` as the two pre-filled region prompts, or `None`
    unless it's a list of exactly two strings (or nulls)."""
    if not isinstance(value, list) or len(value) != 2:
        return None
    if not all(item is None or isinstance(item, str) for item in value):
        return None
    return list(value)


def _parse_segmentation(value: Any) -> dict[str, Any] | None:
    """`meta["segmentation"]` if well-formed, else `None` — the page builds
    a decoder off these, so a partial entry is dropped rather than passed on."""
    if not isinstance(value, dict):
        return None
    url, width, height = value.get("decoder_url"), value.get("width"), value.get("height")
    if not isinstance(url, str) or not isinstance(width, int) or not isinstance(height, int):
        return None
    return {"decoder_url": url, "width": width, "height": height}


async def _read_capped(upload, limit: int, label: str) -> bytes:
    """Read a multipart file part with a hard size cap — read one byte
    past the limit so "too large" is distinguishable from "exactly the
    limit" without buffering the whole part first."""
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"{label} too large")
    return data


async def _read_body_capped(request: Request, limit: int, label: str) -> bytes:
    """Read a raw request body chunk-by-chunk with a hard size cap — the
    way `await request.body()` cannot be capped: it buffers the whole
    (possibly enormous) body before the caller ever sees a length."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"{label} too large")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/jobs", dependencies=[Depends(require_shared_secret)])
async def create_job(request: Request) -> dict[str, str]:
    """comfytelegram pushes the source image here (multipart: an `image`
    file part) and gets back an unguessable token to build the WebApp
    button's URL from. An optional `meta` part (JSON, see
    `_parse_job_meta`) carries the job's
    `mode` plus, for a `mode="mask_prompt"` job, the image's current
    positive/negative prompt to pre-fill the editable fields with (the
    usual reason to open "✏️ Detail Prompt" is to cut a scene-wide prompt
    down to what the marked region needs, not type one from scratch — but
    these are only ever read back once, off `GET /jobs/{token}/result`;
    nothing is saved beyond that one submission), read-only reference info
    to display, and whether/how to pre-check the tile-ControlNet checkbox
    (`tile_controlnet_available`/`tile_controlnet_default` — see `Job`)
    the `$name` autocomplete entries (`Job.references`) and the
    `<lora:…>` ones (`Job.loras`/`Job.active_loras`), and for a
    `mode="regions"` job the two region prompts to pre-fill
    (`Job.region_prompts`) —
    a plain "mask" job (the common case) sends none of this, though it can
    still send `detailer_disable_lora_available`/`detailer_disable_lora_default`
    (see `Job.detailer_disable_lora_available`), which isn't tied to
    `mode="mask_prompt"` the way the rest of this is.

    The image is stored and later served verbatim — comfytelegram
    compresses before uploading (`handlers._to_display_jpeg`), so there is
    nothing useful left to do to these bytes here. Doing it the other way
    round, as this did originally, meant re-encoding a ~19MB PNG that had
    already spent the whole upload crossing the internet."""
    _prune_expired_jobs()
    async with request.form() as form:
        upload = form.get("image")
        if upload is None or isinstance(upload, str):
            raise HTTPException(status_code=400, detail="Missing image part")
        image = await _read_capped(upload, MAX_IMAGE_BYTES, "Image")
        meta = _parse_job_meta(form.get("meta"))
        mask_part = form.get("initial_mask")
        initial_mask = (
            await _read_capped(mask_part, MAX_IMAGE_BYTES, "Initial mask")
            if mask_part is not None and not isinstance(mask_part, str)
            else None
        )
    if not image:
        raise HTTPException(status_code=400, detail="Empty image")
    mode = meta.get("mode", "mask")
    if mode not in KNOWN_JOB_MODES:
        raise HTTPException(status_code=400, detail=f"Unknown job mode {mode!r}")
    token = secrets.token_urlsafe(24)
    _jobs[token] = Job(
        image=image,
        image_content_type=_sniff_content_type(image),
        mode=mode,
        positive_prompt=meta.get("positive"),
        negative_prompt=meta.get("negative"),
        readonly_info=meta.get("readonly"),
        tile_controlnet_available=bool(meta.get("tile_controlnet_available", False)),
        tile_controlnet_default=bool(meta.get("tile_controlnet_default", False)),
        detailer_disable_lora_available=bool(meta.get("detailer_disable_lora_available", False)),
        detailer_disable_lora_default=bool(meta.get("detailer_disable_lora_default", False)),
        references=_parse_references(meta.get("references")),
        loras=_parse_loras(meta.get("loras")),
        active_loras=_parse_active_loras(meta.get("active_loras")),
        segmentation=_parse_segmentation(meta.get("segmentation")),
        initial_mask=initial_mask or None,
        denoise_default=_parse_denoise_default(meta.get("denoise_default")),
        region_prompts=_parse_region_prompts(meta.get("regions")),
        pose=meta.get("pose") if isinstance(meta.get("pose"), dict) else None,
        pose_has_background=bool(meta.get("pose_has_background", False)),
    )
    return {"token": token}


@app.put("/jobs/{token}/embedding", dependencies=[Depends(require_shared_secret)])
async def put_embedding(token: str, request: Request) -> dict[str, bool]:
    """comfytelegram uploads the "✨ Smart" select image embedding here once
    it has one (see `Job.segmentation`) — after `POST /jobs`, not with it,
    so the editor button never waits on the encoder."""
    _prune_expired_jobs()
    job = _get_job_or_404(token)
    body = await _read_body_capped(request, MAX_EMBEDDING_BYTES, "Embedding")
    if not body:
        raise HTTPException(status_code=400, detail="Empty request body")
    job.embedding = body
    return {"ok": True}


@app.get("/jobs/{token}/embedding")
async def get_embedding(token: str) -> Response:
    """The embedding for the page's decoder, or 204 while comfytelegram is
    still encoding/uploading it — the page polls until it shows up."""
    _prune_expired_jobs()
    job = _get_job_or_404(token)
    if job.embedding is None:
        return Response(status_code=204)
    return Response(content=job.embedding, media_type="application/octet-stream")


@app.get("/jobs/{token}")
async def mask_editor_page(token: str) -> FileResponse:
    """The page Telegram opens as a WebApp — a static file, not templated;
    its own JS reads `token` back out of `location.pathname`. 404s (rather
    than silently serving the editor) once the job has expired or been
    consumed, since there'd be nothing left for it to load.

    `no-cache` makes the webview revalidate (a cheap 304 via the ETag
    `FileResponse` sets) instead of heuristically reusing a stale copy —
    without it, Telegram's webview could keep running an old editor for a
    while after the relay was redeployed with a new one."""
    _prune_expired_jobs()
    job = _get_job_or_404(token)
    page = "pose.html" if job.mode == "pose" else "index.html"
    return FileResponse(
        STATIC_DIR / page,
        headers={"Cache-Control": "no-cache", "Content-Security-Policy": _EDITOR_CSP},
    )


@app.get("/jobs/{token}/image")
async def job_image(token: str) -> Response:
    """The source image, for the editor's `<canvas>` to draw over."""
    _prune_expired_jobs()
    job = _get_job_or_404(token)
    return Response(content=job.image, media_type=job.image_content_type)


@app.get("/jobs/{token}/initial-mask")
async def job_initial_mask(token: str) -> Response:
    """The mask the editor opens with already drawn (`Job.initial_mask`) —
    404 when the job has none, which the page only asks for when
    `GET /jobs/{token}/meta` said it does."""
    _prune_expired_jobs()
    job = _get_job_or_404(token)
    if job.initial_mask is None:
        raise HTTPException(status_code=404, detail="No initial mask")
    return Response(content=job.initial_mask, media_type="image/png")


@app.get("/jobs/{token}/meta")
async def job_meta(token: str) -> JSONResponse:
    """What the editor page needs before it can even decide what to render:
    which `mode` it's in (whether to show the prompt/denoise fields next to
    the canvas), what to pre-fill them with, and read-only reference info
    to display alongside them (see `Job`). Same no-extra-auth tier as
    `/jobs/{token}/image` — the page calls this itself, before it has
    proven anything beyond holding the token."""
    _prune_expired_jobs()
    job = _get_job_or_404(token)
    return JSONResponse(
        {
            "mode": job.mode,
            "positive": job.positive_prompt,
            "negative": job.negative_prompt,
            "readonly": job.readonly_info or {},
            "tile_controlnet_available": job.tile_controlnet_available,
            "tile_controlnet_default": job.tile_controlnet_default,
            "detailer_disable_lora_available": job.detailer_disable_lora_available,
            "detailer_disable_lora_default": job.detailer_disable_lora_default,
            "references": job.references,
            "loras": job.loras,
            "active_loras": job.active_loras,
            "segmentation": job.segmentation,
            "has_initial_mask": job.initial_mask is not None,
            "denoise_default": job.denoise_default,
            "regions": job.region_prompts,
            "pose": job.pose if job.status != "submitted" else None,
            "pose_has_background": job.pose_has_background,
        }
    )


def _parse_denoise(value: Any) -> float | None:
    """A submitted `denoise` field: blank means "no override" (`None`),
    anything else must be a number in (0, 1] or the request is a 400."""
    text = _none_if_blank(value)
    if text is None:
        return None
    try:
        denoise = float(text)
    except ValueError:
        raise HTTPException(status_code=400, detail="'denoise' must be a number") from None
    if not math.isfinite(denoise) or not 0 < denoise <= 1:
        raise HTTPException(status_code=400, detail="'denoise' must be in (0, 1]")
    return denoise


def _none_if_blank(value: Any) -> str | None:
    """A submitted form field, blank-or-missing collapsed to `None` — "no
    override" rather than an empty-string override, matching how
    comfytelegram's own storage represents "use the image's own/detailer's
    own value"."""
    text = str(value).strip() if value is not None else ""
    return text or None


@app.post("/jobs/{token}/mask")
async def submit_mask(token: str, request: Request) -> dict[str, bool]:
    """The editor's "Done" button POSTs here: a multipart body with a
    `mask` file field (grayscale PNG, white = inpaint) and an `init_data`
    text field (`Telegram.WebApp.initData`, opaque to this relay — see
    module docstring for why it's forwarded rather than checked here).
    `mode="regions"` jobs submit `positive`/`negative` (the whole image)
    plus `region_painted`/`region_rest` (see `Job.region_prompts`), all
    possibly blank. `mode="mask_prompt"` jobs also submit `positive`/`negative`/`denoise`/
    `tile_controlnet` fields alongside the mask, in this same POST — one
    Done tap, one request, covering both what got drawn and what should
    happen there (`positive`/`negative`/`denoise` may be blank, meaning "no
    override"; `tile_controlnet` is a checkbox, always either "true" or
    "false", never blank). `detailer_disable_lora` is a checkbox too,
    submitted the same explicit-true/false way whenever
    `job.detailer_disable_lora_available` is set — unlike the three fields
    above, that isn't scoped to `mode == "mask_prompt"`; see `Job.
    detailer_disable_lora_available`'s own docstring for why."""
    _prune_expired_jobs()
    job = _get_job_or_404(token)
    if job.status == "submitted":
        # One submission per job: comfytelegram may already be acting on
        # it, and a second POST shouldn't be able to swap it underneath.
        raise HTTPException(status_code=409, detail="Already submitted")
    form = await request.form()
    init_data = form.get("init_data")
    if init_data is not None and not isinstance(init_data, str):
        raise HTTPException(status_code=400, detail="'init_data' must be a text field")
    if job.mode == "pose":
        # `/pose`'s editor submits keypoints, not a mask: a `pose` text
        # field (OpenPose JSON) plus `init_data`, nothing else.
        pose = form.get("pose")
        if not isinstance(pose, str) or not pose or init_data is None:
            raise HTTPException(status_code=400, detail="Both 'pose' and 'init_data' are required")
        if len(pose.encode()) > MAX_POSE_BYTES:
            raise HTTPException(status_code=413, detail="Pose data too large")
        job.pose = pose
        job.init_data = str(init_data)
        job.status = "submitted"
        return {"ok": True}
    mask_file = form.get("mask")
    if mask_file is None or isinstance(mask_file, str) or init_data is None:
        raise HTTPException(status_code=400, detail="Both 'mask' and 'init_data' are required")
    mask = await mask_file.read(MAX_MASK_BYTES + 1)
    if len(mask) > MAX_MASK_BYTES:
        raise HTTPException(status_code=413, detail="Mask too large")
    if not mask:
        # an empty mask would come back through `GET /jobs/{token}/result`
        # as a successful submission and the bot would run its detailer
        # over nothing — `POST /jobs` guards "Empty image" the same way
        raise HTTPException(status_code=400, detail="Empty mask")
    # Parsed before anything is written, so a rejected request leaves the
    # job untouched and the editor can retry.
    denoise = _parse_denoise(form.get("denoise")) if job.mode == "mask_prompt" else None
    job.mask = mask
    if job.detailer_disable_lora_available:
        job.detailer_disable_lora = (
            str(form.get("detailer_disable_lora", "")).strip().lower() == "true"
        )
    if job.mode == "mask_prompt":
        job.positive_prompt = _none_if_blank(form.get("positive"))
        job.negative_prompt = _none_if_blank(form.get("negative"))
        job.denoise = denoise
        job.tile_controlnet = str(form.get("tile_controlnet", "")).strip().lower() == "true"
    elif job.mode == "regions":
        job.positive_prompt = _none_if_blank(form.get("positive"))
        job.negative_prompt = _none_if_blank(form.get("negative"))
        job.region_prompts = [
            _none_if_blank(form.get("region_painted")),
            _none_if_blank(form.get("region_rest")),
        ]
    job.init_data = str(init_data)
    job.status = "submitted"
    return {"ok": True}


@app.get("/jobs/{token}/result", dependencies=[Depends(require_shared_secret)])
async def job_result(token: str) -> JSONResponse:
    """comfytelegram polls this to find out whether the editor has been
    submitted yet. Every job submits a mask, so the response shape is the
    same regardless of `mode` — `positive`/`negative`/`denoise` are simply
    `None` for a plain "mask" job, and `region_prompts` is `None` for
    anything but a "regions" one. The mask itself is base64-encoded so the
    whole response can stay a single JSON body alongside `init_data`,
    rather than needing a second endpoint or a multipart response just for
    the bytes."""
    _prune_expired_jobs()
    job = _get_job_or_404(token)
    if job.status != "submitted":
        return JSONResponse({"status": "pending"})
    return JSONResponse(
        {
            "status": "submitted",
            "mask_base64": (
                base64.b64encode(job.mask).decode("ascii") if job.mask is not None else None
            ),
            "pose": job.pose if job.mode == "pose" else None,
            "positive": job.positive_prompt,
            "negative": job.negative_prompt,
            "denoise": job.denoise,
            "tile_controlnet": job.tile_controlnet,
            "detailer_disable_lora": job.detailer_disable_lora,
            "region_prompts": job.region_prompts,
            "init_data": job.init_data,
        }
    )


@app.delete("/jobs/{token}", dependencies=[Depends(require_shared_secret)])
async def delete_job(token: str) -> dict[str, bool]:
    """comfytelegram calls this once it's pulled a job's result (or given
    up on it) — best-effort from its side, so a missing token here is fine,
    not an error."""
    _jobs.pop(token, None)
    return {"ok": True}
