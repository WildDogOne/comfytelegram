"""Plain-dict (de)serialization for `GenerationParams`.

Lives in its own module rather than in `handlers.py` (where it used to)
because it now has two consumers on opposite sides of the import graph:
`handlers.py` writes these dicts into `storage.py`'s `pending_result`/
`generation_snapshot` rows, and `generation.py` writes the same dict into
every generated PNG's metadata chunk (`png_metadata.py`) — and
`handlers` imports `generation`, never the reverse.

One dict shape serves both on purpose: an image imported from its own
embedded metadata can hand `params` straight to `store_pending_result`
with no translation step, so every post-processing button works on an
image the database has never seen. See `png_metadata` for why the
metadata is written by us rather than read back out of ComfyUI's graph.
"""

from __future__ import annotations

import base64
from dataclasses import asdict
from dataclasses import fields as dataclass_fields
from typing import Any

from comfytelegram.workflows import GenerationParams, LoraSpec, RegionSpec

#: Field names of the two nested dataclasses, for filtering stored dicts
#: before constructing them (see `_lora_spec`/`_region_spec`).
_LORA_FIELDS = frozenset(f.name for f in dataclass_fields(LoraSpec))
_REGION_FIELDS = frozenset(f.name for f in dataclass_fields(RegionSpec))


def serialize_generation_params(params: GenerationParams) -> dict[str, Any]:
    """Flatten a `GenerationParams` into a plain JSON-able dict for
    `Storage` (deliberately drops `seed` and `filename_prefix` — see
    `test_serialization_omits_seed_so_regenerate_gets_a_fresh_roll`).
    Inverse of `deserialize_generation_params`."""
    return {
        "checkpoint": params.checkpoint,
        "positive_prompt": params.positive_prompt,
        "negative_prompt": params.negative_prompt,
        "steps": params.steps,
        "cfg": params.cfg,
        "sampler_name": params.sampler_name,
        "scheduler": params.scheduler,
        "width": params.width,
        "height": params.height,
        "batch_size": params.batch_size,
        "clip_skip": params.clip_skip,
        "loras": [
            {
                "name": lora.name,
                "strength_model": lora.strength_model,
                "strength_clip": lora.strength_clip,
            }
            for lora in params.loras
        ],
        "loader": params.loader,
        "clip_name": params.clip_name,
        "clip_type": params.clip_type,
        "vae_name": params.vae_name,
        "model_sampling_shift": params.model_sampling_shift,
        "tile_controlnet": params.tile_controlnet,
        "tile_controlnet_strength": params.tile_controlnet_strength,
        "detail_prompt_tile_controlnet": params.detail_prompt_tile_controlnet,
        "anima_lllite_inpaint_patch": params.anima_lllite_inpaint_patch,
        "anima_lllite_inpaint_patch_strength": params.anima_lllite_inpaint_patch_strength,
        "upscale_denoise": params.upscale_denoise,
        "detailer_denoise": params.detailer_denoise,
        "detailer_cfg": params.detailer_cfg,
        "detailer_steps": params.detailer_steps,
        "detailer_disable_lora": params.detailer_disable_lora,
        "raw_positive_prompt": params.raw_positive_prompt,
        "raw_negative_prompt": params.raw_negative_prompt,
        "random_artists": list(params.random_artists),
        "regions": [_serialize_region(region) for region in params.regions],
        "regional_base_weight": params.regional_base_weight,
        "regional_region_weight": params.regional_region_weight,
        "regional_lora_denoise": params.regional_lora_denoise,
        "pose_png": (
            base64.b64encode(params.pose_png).decode("ascii")
            if params.pose_png is not None
            else None
        ),
        "pose_controlnet": params.pose_controlnet,
        "pose_controlnet_strength": params.pose_controlnet_strength,
        "pose_controlnet_end": params.pose_controlnet_end,
    }


def deserialize_generation_params(data: dict[str, Any]) -> GenerationParams:
    """`.get(..., <field default>)` on everything but checkpoint/prompts lets
    this still read pending_result rows written before the "🔁 Regenerate"
    button existed (when only the post-processing subset of fields was
    stored) — those rows just fall back to GenerationParams' own generic
    defaults for steps/cfg/etc. instead of the exact original values.
    Those defaults are read off a sentinel `GenerationParams` rather than
    repeated as literals here (same trick as `loader.apply_checkpoint_switch`),
    so changing one in `builder.py` can't leave re-imported archives
    resolving a stale value."""
    sentinel = GenerationParams(checkpoint="", positive_prompt="", negative_prompt="")

    def default(key: str) -> Any:
        return getattr(sentinel, key)

    return GenerationParams(
        checkpoint=data["checkpoint"],
        positive_prompt=data["positive_prompt"],
        negative_prompt=data["negative_prompt"],
        steps=data.get("steps", default("steps")),
        cfg=data.get("cfg", default("cfg")),
        sampler_name=data.get("sampler_name", default("sampler_name")),
        scheduler=data.get("scheduler", default("scheduler")),
        width=data.get("width", default("width")),
        height=data.get("height", default("height")),
        batch_size=data.get("batch_size", default("batch_size")),
        clip_skip=data.get("clip_skip", default("clip_skip")),
        loras=[_lora_spec(lora) for lora in data.get("loras", [])],
        loader=data.get("loader", default("loader")),
        clip_name=data.get("clip_name", default("clip_name")),
        clip_type=data.get("clip_type", default("clip_type")),
        vae_name=data.get("vae_name", default("vae_name")),
        model_sampling_shift=data.get("model_sampling_shift", default("model_sampling_shift")),
        tile_controlnet=data.get("tile_controlnet", default("tile_controlnet")),
        tile_controlnet_strength=data.get(
            "tile_controlnet_strength", default("tile_controlnet_strength")
        ),
        detail_prompt_tile_controlnet=data.get(
            "detail_prompt_tile_controlnet", default("detail_prompt_tile_controlnet")
        ),
        anima_lllite_inpaint_patch=data.get(
            "anima_lllite_inpaint_patch", default("anima_lllite_inpaint_patch")
        ),
        anima_lllite_inpaint_patch_strength=data.get(
            "anima_lllite_inpaint_patch_strength", default("anima_lllite_inpaint_patch_strength")
        ),
        upscale_denoise=data.get("upscale_denoise", default("upscale_denoise")),
        detailer_denoise=data.get("detailer_denoise", default("detailer_denoise")),
        detailer_cfg=data.get("detailer_cfg", default("detailer_cfg")),
        detailer_steps=data.get("detailer_steps", default("detailer_steps")),
        detailer_disable_lora=data.get("detailer_disable_lora", default("detailer_disable_lora")),
        raw_positive_prompt=data.get("raw_positive_prompt", default("raw_positive_prompt")),
        raw_negative_prompt=data.get("raw_negative_prompt", default("raw_negative_prompt")),
        random_artists=[name for name in data.get("random_artists", []) if isinstance(name, str)],
        regions=[_deserialize_region(region) for region in data.get("regions", [])],
        regional_base_weight=data.get("regional_base_weight", default("regional_base_weight")),
        regional_region_weight=data.get(
            "regional_region_weight", default("regional_region_weight")
        ),
        regional_lora_denoise=data.get("regional_lora_denoise", default("regional_lora_denoise")),
        pose_png=base64.b64decode(data["pose_png"]) if data.get("pose_png") else None,
        pose_controlnet=data.get("pose_controlnet", default("pose_controlnet")),
        pose_controlnet_strength=data.get(
            "pose_controlnet_strength", default("pose_controlnet_strength")
        ),
        pose_controlnet_end=data.get("pose_controlnet_end", default("pose_controlnet_end")),
    )


def _lora_spec(data: dict[str, Any]) -> LoraSpec:
    """Build a `LoraSpec` from a stored dict, keeping only its real fields
    — `LoraSpec(**data)` raises `TypeError` on any extra key, and these
    dicts come from untrusted bytes (an archive PNG re-uploaded from a
    newer bot build, or a hand-edited one). A missing `name` gets a clear
    error instead of the bare `TypeError` from a missing positional arg."""
    known = {key: value for key, value in data.items() if key in _LORA_FIELDS}
    if "name" not in known:
        raise ValueError(f"LoRA entry without a name: {data!r}")
    return LoraSpec(**known)


def _serialize_region(region: RegionSpec) -> dict[str, Any]:
    """`asdict`, with a painted mask's PNG bytes as base64 — the dict has to
    survive `json.dumps` on its way into SQLite and the PNG metadata."""
    data = asdict(region)
    if region.mask_png is not None:
        data["mask_png"] = base64.b64encode(region.mask_png).decode("ascii")
    return data


def _deserialize_region(data: dict[str, Any]) -> RegionSpec:
    """Inverse of `_serialize_region`; a box region from before painted
    masks existed has neither mask field and gets the defaults. Unknown
    keys are dropped rather than crashing the whole import (see
    `_lora_spec`)."""
    mask_png = data.get("mask_png")
    known = {key: value for key, value in data.items() if key in _REGION_FIELDS}
    return RegionSpec(
        **{
            **known,
            "loras": [_lora_spec(lora) for lora in data.get("loras", [])],
            "mask_png": base64.b64decode(mask_png) if mask_png is not None else None,
        }
    )
