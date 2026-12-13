"""Glue between a bot-level request, the model-profile system, and ComfyUI.

Turns (checkpoint, user prompt, profile) into a submitted-and-collected
result, independent of Telegram. `handlers.py` calls into this;
`scripts/smoke_test*.py` do the equivalent inline for quick manual checks
against a live server.
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageFilter

from comfytelegram.comfy_client import ComfyClient, ComfyUIError, JobProgress, job_failed_message
from comfytelegram.lora_refs import resolve_detail_loras
from comfytelegram.params_serde import serialize_generation_params
from comfytelegram.png_metadata import build_metadata, embed_metadata, extract_seed
from comfytelegram.pose import size_for_pose
from comfytelegram.profiles import (
    ModelProfile,
    join_nonempty,
    resolve_generation_params,
    resolve_profile,
)
from comfytelegram.workflows import (
    DrawnMaskFixParams,
    DrawnMaskHandDetailerParams,
    FaceDetailerParams,
    GenerationParams,
    HandDetailerParams,
    KontextModelFiles,
    KontextParams,
    LoraSpec,
    ManualHandDetailerParams,
    PostProcessBaseParams,
    RegionSpec,
    TiledRefineParams,
    UpscaleParams,
    build_bg_removal,
    build_face_detailer,
    build_fix_drawn_mask,
    build_hand_detailer,
    build_hand_detailer_drawn_mask,
    build_hand_detailer_manual,
    build_kontext_edit,
    build_person_masks,
    build_sticker_outline,
    build_tiled_refine,
    build_txt2img,
    build_upscale,
    kontext_resolution,
    pose_image_filename,
    region_mask_filename,
    sticker_outline_opening,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[JobProgress], Awaitable[None]]
#: Told the name of each extra stage a run goes through after its main graph
#: (a regional LoRA pass), for a status line — see `generate`.
StageCallback = Callable[[str], Awaitable[None]]
#: Told about something the run changed on its own before starting — the
#: VRAM batch clamp's "batch clamped 100→78" note (see
#: `_clamp_batch_for_vram`) — so the user learns why fewer images came
#: back than they asked for.
NoteCallback = Callable[[str], Awaitable[None]]


@dataclass
class GeneratedImage:
    """One image out of ComfyUI, plus the resolved settings that made it."""

    data: bytes
    filename: str
    #: The fully-resolved settings this image (or the base generation it was
    #: post-processed from) was made with. Carried forward through
    #: post-processing so the checkpoint/filename it came from is known to
    #: "🔁 Generate Again" (see handlers.py).
    full_params: GenerationParams
    #: True if this came from `post_process(kind="face"/"hand")` and Impact
    #: Pack's bbox detector found nothing to refine, so the node silently
    #: passed the source image through unchanged instead of erroring — see
    #: `_detailer_found_nothing`. Always False for a fresh txt2img/
    #: `repeat()` image or an upscale (which always changes pixel
    #: dimensions), since there's either no source to compare against or a
    #: no-op isn't possible. `postprocess_callback` surfaces this as a
    #: warning instead of silently handing back what looks like a
    #: successful refinement.
    unchanged: bool = False
    #: This image's position in its txt2img/`repeat()` batch (`/history`
    #: lists a batch's outputs in order); None for anything post-processed.
    #: The seed alone doesn't pin an image down: ComfyUI draws all of a
    #: batch's noise at once — the starting noise *and*, for ancestral/SDE
    #: samplers, every step's — so image k is "slice k of a batch of
    #: `batch_size` from this seed". Re-running that whole batch is the only
    #: thing that reproduces it; a lone image at draw k differs (measured
    #: live: as far off as an unrelated image with `euler_ancestral`, and
    #: visibly off even with deterministic `dpmpp_2m`, since GPU numerics
    #: depend on batch size too). See `handlers._run_paint_regions_job`.
    noise_index: int | None = None


#: Max grayscale pixel value `_detailer_found_nothing` still treats as "no
#: mask at all" — an all-zero mask stays exactly 0 through PNG encoding (no
#: floating-point rounding is possible at that boundary), so this is just a
#: hair of slack, not a real tolerance band.
_ZERO_MASK_TOLERANCE = 1


async def _detailer_found_nothing(
    client: ComfyClient, history: dict[str, Any], detection_node_id: str
) -> bool:
    """True only if we can positively confirm the detailer's detection mask
    (see `_build_detailer`'s docstring — `detection_node_id` is the
    `PreviewImage` fed by its `mask` output) came back completely black,
    meaning Impact Pack's bbox detector found nothing and the detailer's
    main `image` output is an unmodified pass-through of the source. This
    is what `post_process()` actually wants to know — diffing the final
    output image's pixels against the source doesn't work reliably, since
    ComfyUI's own float32 round-trip (uint8 -> tensor -> uint8) can shift
    pixel values by a level or two even on a true no-op pass-through.
    Returns False (i.e. "assume it did something") whenever that can't be
    confirmed — no image at that node, or a download/decode failure —
    since wrongly suppressing a real result is worse than an occasional
    missed "nothing detected" notice."""
    images = history.get("outputs", {}).get(detection_node_id, {}).get("images", [])
    if not images:
        return False
    img = images[0]
    try:
        data = await client.get_image_bytes(img["filename"], img["subfolder"], img["type"])
        pixels = np.asarray(Image.open(io.BytesIO(data)).convert("L"))
    except Exception:
        logger.warning("Couldn't inspect detailer detection mask", exc_info=True)
        return False
    return bool(pixels.max() <= _ZERO_MASK_TOLERANCE)


def _to_post_process_base(params: GenerationParams) -> PostProcessBaseParams:
    """Narrow a full `GenerationParams` down to the checkpoint/prompt/LoRA/
    clip-skip/loader subset `build_upscale`/`build_face_detailer`/
    `build_hand_detailer` need. Carrying the loader fields through matters
    for split-architecture checkpoints (e.g. Anima) — without them a
    post-processing pass would default back to `loader="checkpoint"` and
    try to load the UNET filename through `CheckpointLoaderSimple`."""
    return PostProcessBaseParams(
        checkpoint=params.checkpoint,
        positive_prompt=params.positive_prompt,
        negative_prompt=params.negative_prompt,
        loras=params.loras,
        clip_skip=params.clip_skip,
        loader=params.loader,
        clip_name=params.clip_name,
        clip_type=params.clip_type,
        vae_name=params.vae_name,
        model_sampling_shift=params.model_sampling_shift,
        tile_controlnet=params.tile_controlnet,
        tile_controlnet_strength=params.tile_controlnet_strength,
        detail_prompt_tile_controlnet=params.detail_prompt_tile_controlnet,
        anima_lllite_inpaint_patch=params.anima_lllite_inpaint_patch,
        anima_lllite_inpaint_patch_strength=params.anima_lllite_inpaint_patch_strength,
        upscale_denoise=params.upscale_denoise,
        detailer_denoise=params.detailer_denoise,
        detailer_cfg=params.detailer_cfg,
        detailer_steps=params.detailer_steps,
        detailer_disable_lora=params.detailer_disable_lora,
    )


#: `post_process` kinds whose whole-image tiled pass reads
#: `PostProcessBaseParams.tile_controlnet`/`tile_controlnet_strength`/
#: `upscale_denoise` — see `_refresh_tunable_defaults`.
_TILED_UPSCALE_KINDS = ("upscale", "homogenize")

#: `post_process` kinds whose detailer pass reads
#: `PostProcessBaseParams.detailer_denoise`/`detailer_cfg`/`detailer_steps`/
#: `detailer_disable_lora` — see `_refresh_detailer_tunables`. `"fix_drawn"` is deliberately
#: excluded: it always runs against `DrawnMaskFixParams`' own fixed
#: removal-oriented denoise/cfg/steps (and, when `fix_artifact_checkpoint`
#: is set, a different checkpoint's profile entirely — see
#: `_fix_artifact_override_base`), so this checkpoint's own detailer
#: tunables have no business reaching it.
_DETAILER_TUNABLE_KINDS = ("face", "hand", "hand_manual", "hand_drawn")


def _refresh_tunable_defaults(
    base: PostProcessBaseParams, profiles: list[ModelProfile] | None
) -> PostProcessBaseParams:
    """`tile_controlnet(_strength)`/`upscale_denoise` are tuning knobs meant
    to be edited in a profile's JSON file over time — unlike checkpoint/
    LoRAs/prompt, nothing requires them to match what a given image was
    originally generated with for post-processing to make sense. But `base`
    was narrowed off `full_params` (`_to_post_process_base`), which froze
    whatever the profile said *at generation time* — so editing the profile
    afterward had no effect on that image's own post-processing passes
    until it was regenerated from scratch (confirmed live: a same-day
    profile edit to `upscale_denoise`/`tile_controlnet_strength` didn't
    change the very next "🔍 Upscale 4x" tap on an image generated earlier
    that day). Re-resolving against the checkpoint's *current* profile here
    instead means an edited profile takes effect on the next tap, no
    regeneration needed. Falls back to `base` unchanged if the checkpoint no
    longer matches any shipped profile (a foreign/imported image, or one
    whose profile was since removed) or `profiles` wasn't supplied at all."""
    live_profile = resolve_profile(base.checkpoint, profiles or [])
    if live_profile is None:
        return base
    return replace(
        base,
        tile_controlnet=live_profile.tile_controlnet,
        tile_controlnet_strength=live_profile.tile_controlnet_strength,
        upscale_denoise=live_profile.defaults.upscale_denoise,
    )


def _refresh_detailer_tunables(
    base: PostProcessBaseParams, profiles: list[ModelProfile] | None
) -> PostProcessBaseParams:
    """Same "edit the profile, see it on the very next tap" reasoning as
    `_refresh_tunable_defaults`, scoped to `ModelProfile.defaults.
    detailer_denoise`/`detailer_cfg`/`detailer_steps`/`detailer_disable_lora`
    — applied for every kind in `_DETAILER_TUNABLE_KINDS` regardless of
    `is_detail_prompt`, unlike `_refresh_detail_prompt_tile_controlnet`,
    since a checkpoint that needs a different detailer denoise/cfg/steps (or
    needs its LoRAs left out of the detailer pass entirely — surfaced by
    Banana Splitz XXL, whose detailer pass got visibly worse with any LoRA
    attached) needs it whether the tap was "🎯 Face Detail", "🖐️ Hand
    Detail", "✋ Tap to mark", "🖌️ Draw Mask", or "✏️ Detail Prompt" —
    there's no reason one of those should get the tuned values and another
    shouldn't. Falls back to `base` unchanged if the checkpoint no longer
    matches any shipped profile or `profiles` wasn't supplied."""
    live_profile = resolve_profile(base.checkpoint, profiles or [])
    if live_profile is None:
        return base
    return replace(
        base,
        detailer_denoise=live_profile.defaults.detailer_denoise,
        detailer_cfg=live_profile.defaults.detailer_cfg,
        detailer_steps=live_profile.defaults.detailer_steps,
        detailer_disable_lora=live_profile.defaults.detailer_disable_lora,
    )


def _detailer_cfg_steps_overrides(
    base: PostProcessBaseParams, denoise: float | None = None
) -> dict[str, Any]:
    """The `replace()` kwargs a detailer-family dataclass (`FaceDetailerParams`/
    `HandDetailerParams`/`ManualHandDetailerParams`/`DrawnMaskHandDetailerParams`,
    all sharing the same `cfg`/`steps`/`denoise` field names) should apply from
    `base`'s live-refreshed `detailer_cfg`/`detailer_steps` — empty (a no-op
    `replace()`) for any left `None`. `denoise` rides along here (also skipped
    when `None`, leaving the dataclass' own default) so each kind passes its
    already-resolved effective value in rather than repeating the merge block."""
    overrides: dict[str, Any] = {}
    if base.detailer_cfg is not None:
        overrides["cfg"] = base.detailer_cfg
    if base.detailer_steps is not None:
        overrides["steps"] = base.detailer_steps
    if denoise is not None:
        overrides["denoise"] = denoise
    return overrides


def _refresh_detail_prompt_tile_controlnet(
    base: PostProcessBaseParams, profiles: list[ModelProfile] | None
) -> PostProcessBaseParams:
    """Same "edit the profile, see it on the very next tap" reasoning as
    `_refresh_tunable_defaults`, scoped to "✏️ Detail Prompt"'s own
    tile-ControlNet experiment (`ModelProfile.detail_prompt_tile_controlnet`)
    — plus `tile_controlnet`/`tile_controlnet_strength` themselves, since
    that's what the experiment actually conditions on. Only ever called for
    `kind == "hand_drawn"` when `is_detail_prompt` is also True (see
    `post_process`) — a plain "🖌️ Draw Mask" call never re-resolves any of
    this, so a profile edit meant only to be tried via "✏️ Detail Prompt"
    can't accidentally change what "🖌️ Draw Mask" does too. Falls back to
    `base` unchanged if the checkpoint no longer matches any shipped profile
    or `profiles` wasn't supplied."""
    live_profile = resolve_profile(base.checkpoint, profiles or [])
    if live_profile is None:
        return base
    return replace(
        base,
        tile_controlnet=live_profile.tile_controlnet,
        tile_controlnet_strength=live_profile.tile_controlnet_strength,
        detail_prompt_tile_controlnet=live_profile.detail_prompt_tile_controlnet,
    )


def resolve_live_upscale_defaults(
    checkpoint: str, profiles: list[ModelProfile]
) -> tuple[float, float]:
    """The `(tile_controlnet_strength, upscale_denoise)` pair a "🔍 Upscale
    4x" tap on `checkpoint` would use right now with no override — the same
    live-profile resolution `_refresh_tunable_defaults` applies, with
    `UpscaleParams`'s own 0.2 denoise default filled in when the matched
    profile (or lack of one) leaves `defaults.upscale_denoise` unset. Used by
    handlers.py to show the actual numbers in the "use defaults or
    customize?" prompt that precedes an upscale, instead of a blind "use
    defaults" button telling the user nothing about what they'd get."""
    profile = resolve_profile(checkpoint, profiles)
    # `0.4` mirrors `ModelProfile.tile_controlnet_strength`'s own field
    # default — read straight off `profile` when one matched rather than
    # constructing a placeholder `ModelProfile` just to get it back.
    tile_strength = profile.tile_controlnet_strength if profile is not None else 0.4
    denoise = (
        profile.defaults.upscale_denoise
        if profile is not None and profile.defaults.upscale_denoise is not None
        else UpscaleParams().denoise
    )
    return tile_strength, denoise


#: The `post_process` kinds a caller-supplied detail prompt/denoise
#: override applies to — just `"hand_drawn"`, which is what
#: `DETAIL_PROMPT_CALLBACK_KIND` ("✏️ Detail Prompt") actually submits: a
#: freehand-drawn mask plus a one-shot prompt/denoise describing that one
#: region, run immediately rather than saved anywhere. Every other kind
#: never receives an override at all — `"face"`/`"hand"`/`"hand_manual"`
#: (auto-detect/tap) always condition on the image's own whole-scene
#: prompt, and `"upscale"`/`"homogenize"` condition the *whole* image (each
#: already has its own whole-image denoise —
#: `PostProcessBaseParams.upscale_denoise` for the former; the latter is a
#: fixed low-denoise seam-blend pass by design).
DETAIL_PROMPT_KINDS = ("hand_drawn",)


def _apply_detail_prompt(
    base: PostProcessBaseParams, positive: str | None, negative: str | None
) -> PostProcessBaseParams:
    """`base` with the user's detailer prompt override applied. Each side is
    independent — `None` means "keep what the image was generated with", so
    overriding only the positive leaves the original negative in place."""
    if positive is None and negative is None:
        return base
    return replace(
        base,
        positive_prompt=base.positive_prompt if positive is None else positive,
        negative_prompt=base.negative_prompt if negative is None else negative,
    )


def _apply_detail_loras(
    base: PostProcessBaseParams,
    profiles: list[ModelProfile] | None,
    extra_loras: list[LoraSpec] | None = None,
) -> PostProcessBaseParams:
    """ "✏️ Detail Prompt"'s `<lora:…>` tags (see `lora_refs`), taken out of
    `base`'s prompts — already the submitted detail prompt, after
    `_apply_detail_prompt` — and resolved against the checkpoint's *live*
    profile, like the editor's autocomplete. They add to the LoRAs the image
    was generated with (a tag for one of those changes its strength, `:0`
    removes it), unless `detailer_disable_lora` is set — by the editor's
    checkbox or the profile — in which case they replace them: the inherited
    LoRAs go, the typed ones still apply. A newly added LoRA's
    `trigger_words` go in front of the prompt, unless already in it (a
    regional image's editor pre-fills the built prompt, which carries them). A name the profile doesn't list is dropped — the
    handler already warned about it when the editor submitted, and stored
    the prompt without it for redo.

    `extra_loras` are already-resolved LoRAs treated exactly like typed
    ones — a regional LoRA pass (`apply_region_lora`), whose region prompt
    already carries their trigger words."""
    profile = resolve_profile(base.checkpoint, profiles or [])
    positive, positive_loras, unknown = resolve_detail_loras(base.positive_prompt, profile)
    negative, negative_loras, unknown_negative = resolve_detail_loras(base.negative_prompt, profile)
    if unknown or unknown_negative:
        logger.warning("Dropping unknown detail-prompt LoRA tags: %s", unknown + unknown_negative)
    typed = {lora.name: lora for lora in positive_loras + negative_loras}
    if not typed and not extra_loras:
        return replace(base, positive_prompt=positive or "", negative_prompt=negative or "")

    # name -> spec to apply, or None to drop an inherited one (strength 0).
    wanted: dict[str, LoraSpec | None] = {
        name: lora.to_spec() if lora.default_enabled else None for name, lora in typed.items()
    }
    for spec in extra_loras or []:
        wanted[spec.name] = spec
    inherited = [] if base.detailer_disable_lora else base.loras
    remaining = dict(wanted)
    loras = []
    for lora in inherited:
        if lora.name not in remaining:
            loras.append(lora)
            continue
        override = remaining.pop(lora.name)
        if override is not None:
            loras.append(override)
    loras += [spec for spec in remaining.values() if spec is not None]

    folded = (positive or "").casefold()
    trigger_words = join_nonempty(
        [
            lora.trigger_words
            for lora in typed.values()
            if lora.default_enabled
            and lora.trigger_words
            and lora.trigger_words.casefold() not in folded
        ]
    )
    return replace(
        base,
        positive_prompt=join_nonempty([trigger_words, positive or ""]),
        negative_prompt=negative or "",
        loras=loras,
        detailer_disable_lora=False,
    )


def _fix_artifact_override_base(profiles: list[ModelProfile]) -> PostProcessBaseParams | None:
    """`kind="fix_drawn"` support: if a profile sets `fix_artifact_checkpoint`
    (currently only Anima Aesthetic), "🩹 Fix Artifact" always runs against
    *that* profile's checkpoint/loader/clip/vae/LoRAs/anima_lllite_inpaint_patch
    instead of the image's own original checkpoint — see
    `ModelProfile.fix_artifact_checkpoint`'s docstring for why (most
    checkpoints have no inpainting-aware path wired at all yet, so their
    removal results are unreliable regardless of tuning). `None` if no
    profile has it set, in which case the caller falls back to the image's
    own checkpoint as before. First match wins if more than one profile sets
    it, same "first match wins" convention `profiles.loader.resolve_profile`
    uses for `match` globs.

    The positive prompt is the profile's own `positive_prompt_prefix` plus
    "background scenery" — not blank. Matched against a real
    krita-ai-diffusion "remove object" job pulled from this server's own
    `/history`: its positive prompt was `"<style's quality prefix>,
    background scenery"`, exactly `prepare_prompts()`'s documented fallback
    (`if cond.positive == "" and inpaint is InpaintMode.remove_object:
    cond.positive = "background scenery"`) merged with the style prompt — a
    genuinely blank prompt was this bot's own choice, not krita's."""
    profile = next((p for p in profiles if p.fix_artifact_checkpoint), None)
    if profile is None:
        return None
    return PostProcessBaseParams(
        checkpoint=profile.fix_artifact_checkpoint,
        positive_prompt=join_nonempty(
            [
                profile.fix_artifact_positive_prefix
                if profile.fix_artifact_positive_prefix is not None
                else profile.positive_prompt_prefix,
                "background scenery",
            ]
        ),
        negative_prompt=(
            profile.fix_artifact_negative_prefix
            if profile.fix_artifact_negative_prefix is not None
            else profile.negative_prompt_prefix
        ),
        loras=[lora.to_spec() for lora in profile.loras if lora.default_enabled],
        clip_skip=profile.defaults.clip_skip if profile.defaults.clip_skip is not None else -1,
        loader=profile.loader,
        clip_name=profile.clip_name,
        clip_type=profile.clip_type,
        vae_name=profile.vae_name,
        model_sampling_shift=profile.model_sampling_shift,
        tile_controlnet=profile.tile_controlnet,
        tile_controlnet_strength=profile.tile_controlnet_strength,
        anima_lllite_inpaint_patch=profile.anima_lllite_inpaint_patch,
        anima_lllite_inpaint_patch_strength=profile.anima_lllite_inpaint_patch_strength,
        upscale_denoise=None,
        detailer_denoise=None,
        detailer_cfg=None,
        detailer_steps=None,
    )


#: krita-ai-diffusion's own defaults for the settings `calc_selection_pre_process`
#: (`ai_diffusion/model/model.py`) reads — confirmed against this server's own
#: `/history` for a real krita job: a drawn mask with bounding-box diagonal
#: ~750px produced feather=75/grow=41/blend=25 there, which is exactly what
#: this formula reproduces for these constants at `strength=1.0` (a "remove
#: object" job is always full-strength, hence no `strength` parameter here).
_SELECTION_FEATHER_PCT = 10
_SELECTION_MIN_TRANSITION_PX = 32
_SELECTION_GROW_OFFSET_PX = 4
_SELECTION_BLEND_CAP_PX = 25


def _mask_bbox(mask_bytes: bytes) -> tuple[int, int, int, int] | None:
    """The drawn mask's own marked-pixel bounding box, or None if nothing is
    marked at all."""
    return Image.open(io.BytesIO(mask_bytes)).convert("L").getbbox()


def _bbox_diagonal(bbox: tuple[int, int, int, int] | None) -> float:
    if bbox is None:
        return 0.0
    return ((bbox[2] - bbox[0]) ** 2 + (bbox[3] - bbox[1]) ** 2) ** 0.5


def _native_fix_mask_params(diagonal: float) -> tuple[int, int, int]:
    """krita's `calc_selection_pre_process` formula, in the source image's own
    (un-downscaled) pixel units."""
    feather = max(int(_SELECTION_FEATHER_PCT / 100 * diagonal), _SELECTION_MIN_TRANSITION_PX)
    grow = _SELECTION_GROW_OFFSET_PX + feather // 2
    blend = min(_SELECTION_BLEND_CAP_PX, grow + feather // 2)
    return grow, feather, blend


#: Diffusion resolutions should be a multiple of this — same constant, and
#: the same reason ("required latent compression factor, or to avoid border
#: artifacts with UNET models"), as krita's own `resolution.diffusion_multiple`.
_DIFFUSION_MULTIPLE = 16
#: Extra padding around the drawn mask's bounding box for the hi-res refine
#: crop, on top of the mask's own grow+feather: krita's `selection_padding`
#: default (6%) of the bbox's longest side, never less than 16px.
_REFINE_PAD_FRAC = 0.06
_REFINE_MIN_PAD = 16
#: Smallest refine crop worth cropping to — krita's own checkpoint-resolution
#: floor for a diffusion pass is 256 too.
_REFINE_MIN_SIZE = 256
#: How much more resolution the second pass has to actually gain over what
#: the first pass already had for that region before it's worth running.
_REFINE_MIN_GAIN = 1.25


def _snap_down(value: int, multiple: int = _DIFFUSION_MULTIPLE) -> int:
    return max(multiple, (value // multiple) * multiple)


def _expand_axis(lo: int, hi: int, minimum: int, limit: int) -> tuple[int, int]:
    """Grow `(lo, hi)` to at least `minimum` long, staying inside `[0, limit]`."""
    minimum = min(minimum, limit)
    if hi - lo >= minimum:
        return lo, hi
    lo = max(0, lo - (minimum - (hi - lo)) // 2)
    hi = min(limit, lo + minimum)
    return max(0, hi - minimum), hi


def _snap_span(
    lo: int, hi: int, limit: int, multiple: int = _DIFFUSION_MULTIPLE
) -> tuple[int, int]:
    """`(lo, hi)` shrunk so its length is a multiple of `multiple`, anchored
    to whichever side already sits flush against the true image boundary
    (`lo == 0` or `hi == limit`) instead of always keeping `lo` fixed.

    `target`'s span used to be built as `(x0, _snap_down(x1 - x0))` —
    `_snap_down` floors the *length*, but `x0` never moved to compensate,
    so a crop that `_expand_axis` had deliberately pushed flush against the
    canvas edge (`x1 == full_w`, the drawn mask itself touching it) lost up
    to `multiple - 1` (15) pixels off that same edge the moment its length
    wasn't already a multiple of 16 — pulling the crop's own far edge back
    *inside* the true boundary. Confirmed live on a real "🩹 Fix Artifact"
    job (Anima pipeline — the only caller of this): the compositing mask
    built from `target`/`refine_region` (see `_build_anima_fix_drawn_mask`'s
    `full_crop`) came out a few pixels short of the source's own edge, so
    `ImageCompositeMasked` left that outermost strip as the *original,
    unfixed* source pixels instead of the refined patch — a mask painted
    solid to the true edge still showed old content there. Anchoring to
    `lo` (as before) is still correct whenever `lo == 0` and `hi < limit`
    (flush against the left/top edge); this only changes behavior when
    `hi == limit` and `lo` isn't already 0, which is exactly the
    right/bottom-edge case that lost pixels."""
    size = _snap_down(hi - lo, multiple)
    if lo <= 0:
        return 0, size
    if hi >= limit:
        return limit - size, limit
    return lo, lo + size


def _expand_about_centre(
    bounds: tuple[int, int, int, int], scale: float, limits: tuple[int, int]
) -> tuple[int, int, int, int]:
    """`bounds` grown by `scale` around its own centre, clamped inside
    `limits` and kept a multiple of `_DIFFUSION_MULTIPLE`."""
    x, y, w, h = bounds
    lim_w, lim_h = limits
    new_w = min(_snap_down(lim_w), _snap_down(round(w * scale)))
    new_h = min(_snap_down(lim_h), _snap_down(round(h * scale)))
    new_x = max(0, min(lim_w - new_w, x + w // 2 - new_w // 2))
    new_y = max(0, min(lim_h - new_h, y + h // 2 - new_h // 2))
    return (new_x, new_y, new_w, new_h)


def _scale_to_max(size: tuple[int, int], max_size: int) -> tuple[int, int]:
    """`size` fitted inside `max_size` on its longest side, preserving aspect
    ratio and snapped to `_DIFFUSION_MULTIPLE`. Never upscales."""
    w, h = size
    scale = min(1.0, max_size / max(w, h))
    return (_snap_down(round(w * scale)), _snap_down(round(h * scale)))


@dataclass
class FixDrawnGeometry:
    """Every resolution/region decision `build_fix_drawn_mask` needs for the
    Anima path, derived from the drawn mask itself.

    The load-bearing one is `context_crop`. Pass 1 used to downscale the
    *whole* source to `work_max_size`, which on a 4096x4096 image left the
    region actually being repaired occupying only ~200px of the pass — far
    too few to resolve what it was supposed to continue, so it produced
    something vague and no amount of second-pass refinement could recover
    detail that had never been decided. Measured against a real krita
    "remove object" job for the same edit: krita's first pass gave the
    region 504x536 of its 1024 pass (49% of the frame), this bot's gave it
    205x215 of 1280 (16%) — a 2.5x difference in the linear resolution of
    the only part that matters. krita gets that ratio because its canvas is
    only about twice the size of the region; this reproduces it directly by
    cropping a `DrawnMaskFixParams.context_scale` multiple of the region out
    of the source and running pass 1 on *that* instead of the whole frame.

    This is deliberately a partial reversal of an earlier finding that
    cropping "starves the model of scene context". That still holds for a
    *tight* crop around the mask — the version that painted a window through
    a garment cropped to barely more than the mask itself. A crop at twice
    the region's size is a different thing, and is the proportion krita
    itself works at."""

    #: Region of the source image pass 1 actually sees, as (x, y, w, h).
    context_crop: tuple[int, int, int, int]
    #: Resolution pass 1 samples `context_crop` at.
    work_size: tuple[int, int]
    #: Mask grow/blur/blend, in `work_size`'s pixel space.
    mask_grow: int
    mask_blur: int
    blend: int
    #: The hi-res second pass, as ((x, y, w, h) in the *source image's* own
    #: space, (width, height) to sample it at), or None to skip it — which
    #: is what happens when pass 1 already resolved the region well enough
    #: that a second pass couldn't beat it, the same condition krita's
    #: `ScaledExtent.refinement_scaling` reports as `none`.
    refine_region: tuple[tuple[int, int, int, int], tuple[int, int]] | None


def _fix_drawn_geometry(
    mask_bytes: bytes, image_size: tuple[int, int], params: DrawnMaskFixParams
) -> FixDrawnGeometry:
    """Work out `FixDrawnGeometry` for one "🩹 Fix Artifact" job."""
    full_w, full_h = image_size
    bbox = _mask_bbox(mask_bytes)
    grow_n, feather_n, blend_n = _native_fix_mask_params(_bbox_diagonal(bbox))

    if bbox is None:
        # Nothing marked — nothing to centre a crop on, so fall back to the
        # whole frame and skip the second pass.
        work_size = _scale_to_max(image_size, params.work_max_size)
        scale = work_size[0] / full_w if full_w else 1.0
        return FixDrawnGeometry(
            context_crop=(0, 0, full_w, full_h),
            work_size=work_size,
            mask_grow=max(0, round(grow_n * scale)),
            mask_blur=max(1, round(feather_n * scale)),
            blend=max(2, round(blend_n * scale)),
            refine_region=None,
        )

    # The region to repair: the mark plus its own grow/feather falloff plus
    # krita's selection padding. This is krita's `target_bounds`.
    x0, y0, x1, y1 = bbox
    pad = grow_n + feather_n + max(_REFINE_MIN_PAD, round(_REFINE_PAD_FRAC * max(x1 - x0, y1 - y0)))
    x0, x1 = _expand_axis(max(0, x0 - pad), min(full_w, x1 + pad), _REFINE_MIN_SIZE, full_w)
    y0, y1 = _expand_axis(max(0, y0 - pad), min(full_h, y1 + pad), _REFINE_MIN_SIZE, full_h)
    x0, x1 = _snap_span(x0, x1, full_w)
    y0, y1 = _snap_span(y0, y1, full_h)
    target = (x0, y0, x1 - x0, y1 - y0)

    context_crop = _expand_about_centre(target, params.context_scale, image_size)
    work_size = _scale_to_max((context_crop[2], context_crop[3]), params.work_max_size)
    scale = work_size[0] / context_crop[2]

    # What pass 1 gives the region, in its own pixel space. The second pass
    # is only worth running if it can beat that by a real margin.
    target_longest = max(target[2], target[3])
    pass1_longest = target_longest * scale
    refine_scale = min(
        1.0,
        params.refine_max_size / target_longest,
        pass1_longest * params.refine_max_upscale / target_longest,
    )
    refine_w = _snap_down(round(target[2] * refine_scale))
    refine_h = _snap_down(round(target[3] * refine_scale))
    refine_region = None
    if max(refine_w, refine_h) > pass1_longest * _REFINE_MIN_GAIN:
        refine_region = (target, (refine_w, refine_h))

    return FixDrawnGeometry(
        context_crop=context_crop,
        work_size=work_size,
        mask_grow=max(0, round(grow_n * scale)),
        mask_blur=max(1, round(feather_n * scale)),
        blend=max(2, round(blend_n * scale)),
        refine_region=refine_region,
    )


#: How long `_run_graph` waits for a websocket event before checking
#: `/history` directly instead. Connecting before queueing (see
#: `ComfyClient.connect_events`) closes the *usual* window for ComfyUI to
#: drop a job's terminal event into the void, but not every one — verified
#: against a live server: a fast job (steps small enough, or the checkpoint/
#: prompt nodes execution-cached from a prior run, per its own
#: `execution_cached` history message) can still finish and fire its
#: terminal `executing{node: null}` before this process's websocket
#: handshake has been fully registered server-side, with nothing left to
#: ever arrive after that — no buffering, no replay. `/history` is
#: authoritative regardless of the socket's state, so silence past this
#: many seconds falls back to polling it directly rather than waiting on an
#: event that may already have been lost. Short enough to catch a lost-event
#: hang quickly, long enough that a real in-progress step (checked every
#: tick this fires during) doesn't trigger more than the occasional spare
#: /history call.
_WS_EVENT_FALLBACK_SECONDS = 5.0


async def _run_graph(
    client: ComfyClient,
    prompt_graph: dict,
    save_node_id: str,
    *,
    on_progress: ProgressCallback | None,
) -> tuple[list[tuple[bytes, str]], dict[str, Any]]:
    """Submit a graph, wait for it to finish, and download every image the
    given save node produced. Returns ((bytes, filename) pairs, the raw
    history dict) — the history is handed back too so a caller that needs
    to inspect another node's output (`post_process()`'s detection-check
    node, see `_detailer_found_nothing`) doesn't need a second /history
    round-trip."""
    client_id = uuid.uuid4().hex
    # Connect before queueing, never after: ComfyUI drops execution events
    # aimed at a client that isn't connected yet, so submitting first can
    # lose the terminal event of a fast job and hang here forever. See
    # `ComfyClient.connect_events`.
    history: dict[str, Any] | None = None
    async with client.connect_events(client_id=client_id) as events:
        prompt_id = await client.queue_prompt(prompt_graph, client_id=client_id)

        # The watcher runs as its own feeder task pumping into a queue.
        # Awaiting `watcher.__anext__()` under `wait_for` directly (the old
        # shape) cancels that await on every timeout, which throws a
        # `CancelledError` into `JobEvents.watch` and kills the generator:
        # after the first fallback-timeout's worth of socket silence
        # (routine during a cold model load, big VAE encode or SDUpscale
        # tile setup) the watcher was dead for the rest of the run, and a
        # job that then failed with `completed: False` in `/history` hung
        # here forever. `queue.get()` is cancellation-safe — timing out
        # leaves the feeder (and the watcher) alive, so late progress and
        # error events still arrive.
        watcher_ended = object()
        event_queue: asyncio.Queue[Any] = asyncio.Queue()

        async def pump_events() -> None:
            """Forward every `watch()` event (and its exceptions) to the
            queue; `watcher_ended` marks the watcher's own return."""
            try:
                async for progress in events.watch(prompt_id):
                    event_queue.put_nowait(progress)
            except Exception as exc:  # noqa: BLE001 - re-raised in the loop
                event_queue.put_nowait(exc)
            event_queue.put_nowait(watcher_ended)

        feeder = asyncio.create_task(pump_events())
        watcher_active = True
        completed = False
        try:
            while not completed:
                progress = None
                if watcher_active:
                    try:
                        item = await asyncio.wait_for(
                            event_queue.get(), timeout=_WS_EVENT_FALLBACK_SECONDS
                        )
                    except TimeoutError:
                        item = None
                    if isinstance(item, Exception):
                        # `watch()` raised (execution_error/execution_interrupted
                        # → `ComfyUIError`, or a dead socket) — surface it like
                        # the direct-await shape used to
                        raise item
                    if item is watcher_ended:
                        watcher_active = False
                    elif item is not None:
                        progress = item
                        if on_progress is not None:
                            await on_progress(progress)
                        if not progress.done:
                            continue
                else:
                    # Once the watcher stops being trustworthy (below), keep
                    # checking on the same cadence a lost event would use
                    # rather than hammering /history in a tight loop.
                    await asyncio.sleep(_WS_EVENT_FALLBACK_SECONDS)

                # /history is the sole source of truth for completion — a lost
                # terminal event (watcher ran dry or timed out with nothing,
                # the original reason for this fallback) and a *premature* one
                # both need corroborating, not trusting outright. Verified
                # against a live server: a job whose leading nodes were all
                # `execution_cached` fired `executing{node: null}` on the
                # websocket within milliseconds of being queued, roughly 90
                # seconds before its actual (non-cached) work finished and
                # `/history` agreed the job was complete — trusting that event
                # alone reported a job that went on to succeed as failed.
                history = await client.get_history(prompt_id)
                status = history.get("status", {}) if history is not None else {}
                if status.get("status_str") == "error":
                    # A failed job doesn't have to carry `completed: True` —
                    # waiting for completion before believing the error hangs
                    # forever on a server that writes `completed: False` for
                    # failures, so the error status is terminal on its own.
                    raise ComfyUIError(job_failed_message(prompt_id, status))
                completed = bool(status.get("completed"))
                if progress is not None and progress.done and not completed:
                    # Confirmed premature: `JobEvents.watch` already returned
                    # after yielding this (the feeder sends `watcher_ended`
                    # right behind it), so there's nothing left to await on
                    # it — fall back to polling /history like a lost event.
                    watcher_active = False
        finally:
            # The loop only exits with `completed` True (or raising); either
            # way the feeder isn't needed anymore.
            feeder.cancel()

    # The loop above only ever exits with `completed` True, which requires
    # `history` to be a real dict (see its assignment above) — there's no
    # "give up" path left; a job ComfyUI hasn't finished is worth waiting
    # for indefinitely rather than reporting a false failure (see the
    # comment above on the premature-terminal-event case this replaced).
    # A failed job can't get here: the `status_str == "error"` check is
    # terminal inside the loop, with or without `completed`.
    assert history is not None

    images = history.get("outputs", {}).get(save_node_id, {}).get("images", [])
    if not images:
        raise ComfyUIError(f"Job {prompt_id} produced no images at save node {save_node_id}")

    # Independent /view downloads — run them concurrently instead of one
    # round-trip at a time (matters most for a multi-image batch_size).
    data_list = await asyncio.gather(
        *(client.get_image_bytes(img["filename"], img["subfolder"], img["type"]) for img in images)
    )
    return list(zip(data_list, (img["filename"] for img in images))), history


def _tag_images(
    raw: list[tuple[bytes, str]],
    params: GenerationParams,
    *,
    kind: str,
    graph: dict[str, Any],
    batch: bool = False,
) -> list[tuple[bytes, str]]:
    """Stamp each just-collected image with its own generation metadata.

    Done here, at the single point every image passes through on its way
    out of ComfyUI, rather than at send time in `handlers.py` — that way
    the >10MB document fallback, the inpaint poller's background sends and
    `scripts/smoke_test*.py` all get it without each remembering to. It has
    to happen per run rather than once per image file, too: a
    post-processing pass loads a previous image back into ComfyUI and
    `SaveImage` writes an entirely fresh PNG, so whatever chunk the source
    carried is already gone by the time the bytes come back here.

    `graph` is the API-format graph that was actually submitted, read only
    for the seed — `params.seed` is normally None, since the builders roll
    the real value at build time (see `png_metadata.extract_seed`).
    `batch` marks a txt2img batch, whose images record their position in it
    (`GeneratedImage.noise_index`); a post-processing result records none.
    Embedding never raises; see `embed_metadata`.
    """
    seed = extract_seed(graph)
    serialized = serialize_generation_params(params)
    return [
        (
            embed_metadata(
                data,
                build_metadata(
                    params=serialized,
                    kind=kind,
                    filename=name,
                    seed=seed,
                    noise_index=i if batch else None,
                ),
            ),
            name,
        )
        for i, (data, name) in enumerate(raw)
    ]


# --- VRAM-aware batch clamp -----------------------------------------------------
#
# The KSampler samples a latent batch all at once — unlike VAE decode (which
# ComfyUI auto-chunks by free VRAM and retries tiled), it can't split the
# batch, so an over-large `batch_size` OOMs the *sampling* pass: a caught
# `execution_error` that fails the job and unloads every model. `settings_menu`
# keeps `batch_size` unbounded on purpose (upper bounds are the user's call),
# so `_run_txt2img` pre-flight-checks it instead: estimate the largest batch
# the GPU can take right now, clamp the graph to it, and tell the user.
#
# The estimate only needs the *marginal* cost of one extra latent — live
# `vram_free` from `/system_stats` (bytes) already nets out loaded weights
# and activations — and activation memory scales with pixel count, so
# `marginal_MB ≈ batch_vram_mb_per_mp × (W·H)/1MP` (profile-set; the default
# is calibrated on this install). Attention's quadratic term is ignored: it
# only matters past ~1.5MP, which is tiling territory anyway.

#: One extra batch image's sampling cost at 1 megapixel, in MB, for a profile
#: that doesn't set `batch_vram_mb_per_mp`. Measured live on this install
#: (Nov 2026, 24GB 4090, ComfyUI 0.43 / cudaMallocAsync): the KSampler OOMs
#: between 96 and 112 images at 1024² and passes 48 at 1536² — a ~115MP
#: total-pixels ceiling either way, i.e. a marginal cost of only ~120MB/MP.
#: 250 is ~2x that, so the clamp fires well before the real OOM. Community
#: rules of thumb (~2000 SDXL) are off by an order of magnitude on current
#: builds (fp16 + memory-efficient attention).
DEFAULT_BATCH_VRAM_MB_PER_MP = 250

#: Headroom kept free on top of the estimate — `/system_stats` is a snapshot
#: another queued job may already have eaten into, and the per-MP constant is
#: itself an estimate.
_VRAM_CLAMP_RESERVE_MB = 1024


def _max_safe_batch(stats: dict[str, Any], width: int, height: int, mb_per_mp: int) -> int | None:
    """Largest batch size the report's roomiest device can sample at
    `width`×`height`, or None when the report has no usable VRAM numbers
    (CPU-only ComfyUI, an unexpected shape) and clamping would be guesswork."""
    if width <= 0 or height <= 0:
        # a nonsensical size (hand-edited profile default, future unvalidated
        # override path) makes the marginal cost 0 and the estimate absurd
        return None
    best_free: float | None = None
    for device in stats.get("devices") or []:
        if not isinstance(device, dict):
            continue
        # `vram_free` is the device's actual free VRAM (what ComfyUI's own
        # memory bar reads); `torch_vram_free` only tracks torch's allocator
        # pool, which the `cudaMallocAsync` backend keeps tiny (hundreds of
        # MB on a 24GB card) — usable only as a fallback on builds without
        # `vram_free`. Both are BYTES.
        free = device.get("vram_free")
        if free is None:
            free = device.get("torch_vram_free")
        # `bool` is an `int` subclass — a JSON `true` is not a VRAM number
        if (
            isinstance(free, (int, float))
            and not isinstance(free, bool)
            and (best_free is None or free > best_free)
        ):
            best_free = free
    if best_free is None:
        return None
    usable = best_free / 1_000_000 - _VRAM_CLAMP_RESERVE_MB
    if usable <= 0:
        return 1
    marginal = mb_per_mp * (width * height) / 1_000_000
    return 1 + int(usable // marginal)


async def _clamp_batch_for_vram(
    client: ComfyClient,
    params: GenerationParams,
    profiles: list[ModelProfile] | None,
) -> int | None:
    """Batch size to actually queue for `params`, or less when
    `/system_stats` says the GPU can't sample that many latents at this
    resolution. None (never clamp) when the stats call fails, the report has
    an unexpected shape, or it carries no VRAM numbers — a broken estimate
    must not silently override what the user asked for, much less raise and
    kill the generation it was only meant to protect."""
    profile = resolve_profile(params.checkpoint, profiles or [])
    mb_per_mp = (
        profile.batch_vram_mb_per_mp
        if profile and profile.batch_vram_mb_per_mp
        else DEFAULT_BATCH_VRAM_MB_PER_MP
    )
    try:
        stats = await client.get_system_stats()
        max_batch = _max_safe_batch(stats, params.width, params.height, mb_per_mp)
    except Exception as exc:  # noqa: BLE001 - any transport/parse failure: no clamp
        logger.warning("batch clamp skipped, /system_stats failed: %s", exc)
        return None
    if max_batch is None:
        logger.info("batch clamp skipped, /system_stats reported no VRAM numbers")
    return max_batch


async def _run_txt2img(
    client: ComfyClient,
    params: GenerationParams,
    *,
    kind: str,
    on_progress: ProgressCallback | None = None,
    auto_region_loras: bool = False,
    on_stage: StageCallback | None = None,
    on_note: NoteCallback | None = None,
    clamp_batch: bool = True,
    profiles: list[ModelProfile] | None = None,
) -> list[GeneratedImage]:
    """The shared txt2img pipeline behind `generate` and `repeat`: build
    the graph, upload its image inputs (pose/region masks), run it, tag
    every output with the params it came from, split a batch into one
    `GeneratedImage` per picture, and optionally run each region's own
    LoRA pass over the results. `kind` only labels the log line and the
    images' stored metadata (`"txt2img"` vs `"repeat"`).
    `on_note` hears about the VRAM batch clamp when it kicks in (see
    `_clamp_batch_for_vram`) — the graph runs with the clamped batch, but
    `params` keeps the user's own `batch_size`, so "🔁 Generate Again"
    re-runs their request (re-clamped against *that* moment's free VRAM)
    instead of permanently shrinking it.
    `clamp_batch=False` skips the clamp entirely — required for frozen-seed
    redos ("🎨 Paint Regions", "🦴 Pose strength…"), which reproduce image
    k of a batch by re-running the *whole batch* on the same seed and
    keeping slice k: ComfyUI draws a batch's noise all at once, so any
    smaller batch draws different noise and silently reproduces a *wrong*
    image (worse than an honest OOM, which `_run_reporting_errors` already
    reports)."""
    queued_batch = params.batch_size
    if clamp_batch and params.batch_size > 1:
        max_batch = await _clamp_batch_for_vram(client, params, profiles)
        if max_batch is not None and max_batch < params.batch_size:
            queued_batch = max_batch
            logger.info(
                "batch clamped %d→%d for %dx%d on %s",
                params.batch_size,
                queued_batch,
                params.width,
                params.height,
                params.checkpoint,
            )
            if on_note is not None:
                await on_note(
                    f"⚠️ Batch size clamped {params.batch_size}→{queued_batch} — "
                    f"the GPU's free VRAM is only estimated to fit {queued_batch} "
                    f"image(s) at {params.width}×{params.height}. Lower the batch "
                    f"size or the resolution to get more."
                )
    prompt_graph, save_node_id = build_txt2img(replace(params, batch_size=queued_batch))
    logger.info(
        "Submitting %s: checkpoint=%s cfg=%s steps=%s regions=%s pose=%s",
        kind,
        params.checkpoint,
        params.cfg,
        params.steps,
        len(params.regions),
        params.pose_png is not None,
    )

    await _upload_graph_inputs(client, params)
    raw, _history = await _run_graph(client, prompt_graph, save_node_id, on_progress=on_progress)
    raw = _tag_images(raw, params, kind=kind, graph=prompt_graph, batch=True)
    images = _batch_images(raw, params)
    if auto_region_loras:
        images = await _apply_region_loras_to_all(
            client, images, profiles=profiles, on_stage=on_stage
        )
    return images


async def generate(
    client: ComfyClient,
    checkpoint: str,
    user_prompt: str,
    profile: ModelProfile | None,
    *,
    extra_negative_prompt: str = "",
    raw_positive_prompt: str = "",
    raw_negative_prompt: str = "",
    random_artists: list[str] | None = None,
    regions: list[RegionSpec] | None = None,
    overrides: dict[str, Any] | None = None,
    on_progress: ProgressCallback | None = None,
    auto_region_loras: bool = False,
    on_stage: StageCallback | None = None,
    on_note: NoteCallback | None = None,
    clamp_batch: bool = True,
    pose_png: bytes | None = None,
    pose_strength: float | None = None,
) -> list[GeneratedImage]:
    """Resolve profile defaults, build the base txt2img graph, run it.

    `user_prompt` should already have any active character's positive
    prompt folded in by the caller (see `handlers.py`'s `generate_message`)
    since it's just free text; `extra_negative_prompt` carries that same
    character's negative prompt through separately, since profile
    resolution owns the negative prompt entirely otherwise.
    `raw_positive_prompt`/`raw_negative_prompt` are the caller's record of
    what the user actually typed, before any profile/character prompt got
    folded in — see `GenerationParams.raw_positive_prompt` — and ride along
    unmodified onto the returned images' `full_params` for "🐛 Show Prompt"
    to display. `overrides` wins over both the profile and its own
    defaults (see `resolve_generation_params`) — used by "/stream" to force
    `batch_size=1` per request without touching the chat's persisted
    `/settings` override. `random_artists` is what this call's `<ra>` tags
    resolved to (see `artist_refs`): those artists are already named in
    `user_prompt`/`extra_negative_prompt` — or in a region's prompt, for a `/rp`
    run — spelled as `artist_refs.artist_prompt_name` writes them for this
    checkpoint, which is the stored name without its underscores unless the
    profile opts back into them. What gets recorded on the returned images'
    `full_params` is always the stored name, so a `/stream`, which re-rolls per
    image, reports a different artist for each one.
    `regions` turns this into an `/rp` regional
    generation, with `user_prompt` as the global prompt (see
    `GenerationParams.regions`). `auto_region_loras` then runs every
    region's own `<lora:…>` pass on each image straight away
    (`apply_region_loras`) — the "🎭 Region LoRAs: Automatic" chat setting;
    otherwise they wait for the image's "🎭 Region LoRAs" button.
    `on_stage` hears about each of those passes as it starts.
    `pose_png` is the chat's `/pose` skeleton; unless `overrides` pins the
    size, the image takes the pose's aspect ratio (`pose.size_for_pose`).
    `pose_strength` overrides the profile's `pose_controlnet_strength` for
    it (the chat's own pick — `storage.get_pose_strength`). `on_note` and
    `clamp_batch` are as in `_run_txt2img` — frozen-seed callers (a
    "🎨 Paint Regions" re-run with a recovered seed) must pass
    `clamp_batch=False`.
    """
    params = resolve_generation_params(
        checkpoint,
        user_prompt,
        profile,
        overrides=overrides,
        extra_negative_prompt=extra_negative_prompt,
        raw_positive_prompt=raw_positive_prompt,
        raw_negative_prompt=raw_negative_prompt,
        random_artists=random_artists,
        regions=regions,
    )
    if pose_png is not None:
        params = _with_pose(params, pose_png, overrides or {})
        if pose_strength is not None:
            params = replace(params, pose_controlnet_strength=pose_strength)
    return await _run_txt2img(
        client,
        params,
        kind="txt2img",
        on_progress=on_progress,
        auto_region_loras=auto_region_loras,
        on_stage=on_stage,
        on_note=on_note,
        clamp_batch=clamp_batch,
        # `generate` resolved *this* checkpoint's profile and resolved the
        # params against it; the region-LoRA pass re-reads that one profile
        # (with its LoRA defaults), not the chat's whole profile list
        profiles=[profile] if profile else None,
    )


def _with_pose(
    params: GenerationParams, pose_png: bytes, overrides: dict[str, Any]
) -> GenerationParams:
    """`params` with the `/pose` skeleton attached and, unless the caller
    pinned a size (e.g. "🎨 Paint Regions" re-running an existing image),
    the pose's aspect ratio at the resolved size's pixel count."""
    if "width" in overrides or "height" in overrides:
        return replace(params, pose_png=pose_png)
    width, height = size_for_pose(pose_png, params.width, params.height)
    return replace(params, pose_png=pose_png, width=width, height=height)


def _batch_images(raw: list[tuple[bytes, str]], params: GenerationParams) -> list[GeneratedImage]:
    """A txt2img batch's images, each with its `noise_index`."""
    return [
        GeneratedImage(data=data, filename=name, full_params=params, noise_index=i)
        for i, (data, name) in enumerate(raw)
    ]


async def _upload_graph_inputs(client: ComfyClient, params: GenerationParams) -> None:
    """Put every painted region mask and the `/pose` skeleton where
    `build_txt2img`'s loaders look for them (`region_mask_filename`,
    `pose_image_filename`). Done on every submission rather than once when
    the mask was painted or the pose sent: the bytes travel with the params
    (see `RegionSpec.mask_png`, `GenerationParams.pose_png`), ComfyUI's
    input folder doesn't have to keep anything, and a content-named
    overwrite is idempotent."""
    if params.pose_png is not None and params.pose_controlnet:
        await client.upload_image(
            params.pose_png, filename=pose_image_filename(params.pose_png), overwrite=True
        )
    uploaded: set[str] = set()
    for region in params.regions:
        if region.mask_png is None:
            continue
        name = region_mask_filename(region.mask_png)
        if name not in uploaded:
            await client.upload_image(region.mask_png, filename=name, overwrite=True)
            uploaded.add(name)


def _fix_base_params(
    base_params: PostProcessBaseParams, profiles: list[ModelProfile] | None
) -> PostProcessBaseParams:
    """The checkpoint/loader half of `_build_fix_drawn_post_process`'s base
    choice — `_fix_artifact_override_base`'s profile if one matches, else
    the image's own — without the prompt rewrite, for callers that only
    need to know which pipeline "🩹 Fix Artifact" will route to."""
    override_base = _fix_artifact_override_base(profiles) if profiles else None
    return override_base if override_base is not None else base_params


def _fix_drawn_denoise_field(fix_base_params: PostProcessBaseParams) -> str:
    """Which `DrawnMaskFixParams` field a "🩹 Fix Artifact" denoise override
    lands on. The generic detailer path has one plain `denoise`; the Anima
    pipeline (`_build_anima_fix_drawn_mask`) runs its first pass at a fixed
    1.0 and has no such knob at all, so the closest equivalent there is the
    second pass's own `refine_denoise` strength."""
    return "refine_denoise" if fix_base_params.uses_anima_inpaint_pipeline else "denoise"


def resolve_drawn_mask_denoise(
    kind: Literal["hand_drawn", "fix_drawn"],
    full_params: GenerationParams,
    profiles: list[ModelProfile] | None,
    override: float | None = None,
) -> float:
    """The denoise a drawn-mask `post_process(kind=...)` call will actually
    run at given `override` (a "🎚️ Redo…" pick, or a "✏️ Detail Prompt"
    submission's own value) — `post_process`'s hand_drawn branch calls this
    same resolver, so handlers.py's picker shows the real current value
    rather than "default", and display and run can't drift apart.
    `"hand_drawn"`: override, else the live profile's
    `detailer_denoise`, else `DrawnMaskHandDetailerParams`' own default.
    `"fix_drawn"`: override, else `DrawnMaskFixParams`' default for
    whichever field `_fix_drawn_denoise_field` picks."""
    if override is not None:
        return override
    base_params = _to_post_process_base(full_params)
    if kind == "hand_drawn":
        detailer_denoise = _refresh_detailer_tunables(base_params, profiles).detailer_denoise
        if detailer_denoise is not None:
            return detailer_denoise
        return DrawnMaskHandDetailerParams().denoise
    field = _fix_drawn_denoise_field(_fix_base_params(base_params, profiles))
    return getattr(DrawnMaskFixParams(), field)


def _build_fix_drawn_post_process(
    base_params: PostProcessBaseParams,
    uploaded_name: str,
    mask_upload_name: str,
    source_image: bytes,
    mask_bytes: bytes,
    profiles: list[ModelProfile] | None,
    denoise_override: float | None = None,
) -> tuple[dict, str]:
    """`post_process`'s `kind="fix_drawn"` graph-building branch, pulled out
    on its own since — unlike every other `kind`, which just delegates
    straight to a `build_*` function — this one has real work to do first:
    pick an override checkpoint (or fall back to the image's own), work out
    the positive-prompt fallback, and compute the Anima mask-grow/blur/blend
    geometry. Keeps `post_process` itself down to the same one-branch-per-kind
    shape every other `kind` uses. `denoise_override` is the "🎚️ Redo…"
    picker's value (see `_fix_drawn_denoise_field`). Returns
    `(prompt_graph, save_node_id)`."""
    # Removal, not refinement: the original positive prompt describes the
    # whole scene, including whatever the user just marked for deletion,
    # so conditioning the inpaint on it steers the model toward a nicer
    # version of the exact thing being removed instead of erasing it.
    # When there's no fix_artifact_checkpoint override, drop it entirely
    # and let the fill be driven by `build_fix_drawn_mask`'s
    # content-aware fill pass and the surrounding image context instead.
    # The override path composes its own prompt in
    # `_fix_artifact_override_base` instead — "<profile prefix>,
    # background scenery", matched against a real krita-ai-diffusion job
    # (a genuinely blank prompt was this bot's own choice, not krita's).
    # Which base to build on is `_fix_base_params`' answer — this function
    # only adds the prompt rewrite on top of it.
    override_base = _fix_artifact_override_base(profiles) if profiles else None
    fix_base_params = _fix_base_params(base_params, profiles)
    if override_base is None:
        if base_params.uses_anima_inpaint_pipeline:
            # No fix_artifact_checkpoint override matched, but this image's
            # own checkpoint already has the Anima lllite patch configured
            # — build_fix_drawn_mask's own routing check (loader=="split"
            # and anima_lllite_inpaint_patch set) will still send this to
            # _build_anima_fix_drawn_mask, which documents that it expects a
            # non-blank positive prompt. A blank one here would silently
            # reproduce the "masked region came back almost untouched"
            # regression that whole prompt exists to avoid.
            fix_base_params = replace(fix_base_params, positive_prompt="background scenery")
        else:
            fix_base_params = replace(fix_base_params, positive_prompt="")
        checkpoint_source = "image's own checkpoint"
    else:
        checkpoint_source = "fix_artifact_checkpoint override"
    fix_params = DrawnMaskFixParams()
    if denoise_override is not None:
        fix_params = replace(
            fix_params, **{_fix_drawn_denoise_field(fix_base_params): denoise_override}
        )
    if fix_base_params.uses_anima_inpaint_pipeline:
        engaged_reason = (
            f"patch={fix_base_params.anima_lllite_inpaint_patch!r} "
            f"strength={fix_base_params.anima_lllite_inpaint_patch_strength}"
        )
    elif fix_base_params.loader != "split":
        engaged_reason = f"skipped (loader={fix_base_params.loader!r}, not 'split')"
    else:
        engaged_reason = "skipped (anima_lllite_inpaint_patch not set on this profile)"
    image_size = Image.open(io.BytesIO(source_image)).size
    geometry = _fix_drawn_geometry(mask_bytes, image_size, fix_params)
    if fix_base_params.uses_anima_inpaint_pipeline:
        fix_params = replace(
            fix_params,
            mask_grow=geometry.mask_grow,
            mask_blur=geometry.mask_blur,
            blend=geometry.blend,
        )
    region_longest = max(geometry.context_crop[2], geometry.context_crop[3])
    logger.info(
        "Fix Artifact: checkpoint=%s (%s) loader=%s fill_model=%s anima_lllite_patch: %s "
        "positive_prompt=%r context=%s -> work_size=%s (image_size=%s) "
        "mask_grow=%s mask_blur=%s blend=%s refine=%s",
        fix_base_params.checkpoint,
        checkpoint_source,
        fix_base_params.loader,
        fix_params.fill_model,
        engaged_reason,
        fix_base_params.positive_prompt,
        geometry.context_crop,
        geometry.work_size,
        image_size,
        fix_params.mask_grow,
        fix_params.mask_blur,
        fix_params.blend,
        (
            f"crop={geometry.refine_region[0]} at {geometry.refine_region[1]} "
            f"strength={fix_params.refine_denoise}"
            if geometry.refine_region
            else f"skipped (pass 1 already resolves it at ~{region_longest}px)"
        ),
    )
    return build_fix_drawn_mask(
        uploaded_name,
        mask_upload_name,
        fix_base_params,
        fix_params,
        image_size=image_size,
        work_size=geometry.work_size,
        context_crop=geometry.context_crop,
        refine_region=geometry.refine_region,
    )


async def post_process(
    client: ComfyClient,
    kind: Literal[
        "upscale", "homogenize", "face", "hand", "hand_manual", "hand_drawn", "fix_drawn"
    ],
    source_image: bytes,
    source_filename: str,
    full_params: GenerationParams,
    *,
    point_frac: tuple[float, float] | None = None,
    box_size_frac: float | None = None,
    mask_bytes: bytes | None = None,
    detail_prompt: str | None = None,
    detail_negative_prompt: str | None = None,
    denoise: float | None = None,
    is_detail_prompt: bool = False,
    tile_controlnet_override: bool | None = None,
    detailer_disable_lora_override: bool | None = None,
    extra_loras: list[LoraSpec] | None = None,
    upscale_denoise_override: float | None = None,
    tile_controlnet_strength_override: float | None = None,
    upscale_prompt_override: str | None = None,
    upscale_negative_prompt_override: str | None = None,
    on_progress: ProgressCallback | None = None,
    profiles: list[ModelProfile] | None = None,
) -> GeneratedImage:
    """Upload a previously-generated image and run one post-processing stage
    on it. `kind="homogenize"` is the same UltimateSDUpscale tiled img2img
    pass as `"upscale"`, but at `TiledRefineParams.upscale_by=1.0` — no
    resolution change, just a lower-denoise pass over the whole image to
    blend seams left behind by independent Face/Hand Detail patches (each
    of those only ever sees its own crop, at its own denoise/seed).
    `unchanged` is always False for it too, the same as `"upscale"` — there's
    no detection step to have found nothing. For `kind="face"`/`"hand"`, the
    returned `GeneratedImage.unchanged`
    is True if Impact Pack's bbox detector found nothing to refine — the
    node just passes the source through as-is in that case rather than
    erroring, which otherwise looks like a successful (but pointless)
    refinement (see `_detailer_found_nothing`). `kind="hand_manual"` skips
    detection entirely and inpaints a small mask centered on `point_frac`
    (required for this kind — see `build_hand_detailer_manual`, backing
    handlers.py's "✋ Tap to mark" flow); `unchanged` is always False for it,
    since a manually placed mask can't come back empty. `box_size_frac`
    overrides `ManualHandDetailerParams`' default mask size for `"hand_manual"`
    — handlers.py's `hand_point_callback` shrinks it for a denser tap grid
    (see `HAND_POINT_BOX_SIZE_FRAC_BASE`) so the marked region stays roughly
    cell-sized instead of a fixed fraction of the image regardless of
    density; ignored for every other `kind`. `kind="hand_drawn"` also skips
    detection, inpainting a freehand mask instead (required for this kind —
    see `build_hand_detailer_drawn_mask`, backing the Telegram WebApp mask
    editor); `unchanged` is always False for it too, for the same reason.
    `kind="fix_drawn"` is the general-purpose "🩹 Fix Artifact" counterpart to
    `"hand_drawn"` — same freehand-drawn-mask requirement (`mask_bytes`) and
    the same `unchanged=False` reasoning, just built via
    `build_fix_drawn_mask`/`DrawnMaskFixParams` (higher denoise/crop_factor,
    since removing an arbitrary artifact needs more creative latitude than
    a hand touch-up) instead of the hand-tuned graph — for painting over any
    unwanted region (a stray object, a background glitch, a watermark)
    rather than just a hand. `profiles`, if given, is consulted for four
    unrelated things depending on `kind`: `"fix_drawn"` — see
    `_fix_artifact_override_base` — runs that pass against a fixed,
    known-inpainting-aware checkpoint regardless of which one the image was
    originally generated with; `"upscale"`/`"homogenize"` instead re-resolve
    `tile_controlnet`/`tile_controlnet_strength`/`upscale_denoise` off the
    checkpoint's *current* profile (see `_refresh_tunable_defaults`) rather
    than the values frozen into the image at generation time, so editing a
    profile's JSON file is reflected on the very next tap instead of only
    on the next fresh generation; `"face"`/`"hand"`/`"hand_manual"`/
    `"hand_drawn"` (every `kind` in `_DETAILER_TUNABLE_KINDS`, regardless of
    `is_detail_prompt`) similarly re-resolve `ModelProfile.defaults.
    detailer_denoise`/`detailer_cfg`/`detailer_steps`/`detailer_disable_lora`
    (see `_refresh_detailer_tunables`) — a checkpoint whose detailer pass
    needs a much lower denoise, a cfg/steps that actually matches its own
    tuned generation values, or its LoRAs left out of the detailer pass
    entirely (`detailer_disable_lora`, since attaching any LoRA at all
    visibly degraded the detailer pass for it), than `FaceDetailerParams`/
    `HandDetailerParams`/`ManualHandDetailerParams`/
    `DrawnMaskHandDetailerParams`' own hard-coded
    defaults (surfaced by Banana Splitz XXL); `"hand_drawn"`
    *only when `is_detail_prompt` is also True* additionally re-resolves
    `tile_controlnet`/`tile_controlnet_strength`/`detail_prompt_tile_controlnet`
    (see `_refresh_detail_prompt_tile_controlnet`) for the same "edit the
    profile, see it on the next tap" reason. Every refresh above is a no-op
    whenever `profiles` is `None`/empty or the checkpoint no longer matches
    any shipped profile, falling back to the image's own checkpoint/values
    as recorded in `full_params`. `upscale_denoise_override`/`tile_controlnet_strength_override`
    are `kind="upscale"`'s own one-shot override, applied on top of whatever
    `profiles` already resolved — handlers.py's "⚙️ Customize" step on the
    "🔍 Upscale 4x" prompt (see `resolve_live_upscale_defaults`), for a
    single image where the live profile defaults aren't what's wanted
    without editing the profile's JSON file for every future image too.
    `None` (the default for each, independently) keeps whichever value
    `profiles` resolved for that one. `upscale_prompt_override`/
    `upscale_negative_prompt_override` are the same one-shot idea for that
    pass's *conditioning*: they replace the positive/negative prompt
    `UltimateSDUpscale` is driven by, which otherwise reuses whatever the
    image was generated with, so an upscale can push detail toward
    something the original prompt never mentioned, or drop conditioning
    that only fights the pass. Unlike the detailer kinds' `detail_prompt`
    these *replace* rather than describe a region — a tiled whole-frame
    pass has no region to describe — and each is independent, `None`
    keeping the image's own prompt for that side. Also `kind="upscale"`-only,
    and also never recorded in the result's `full_params`/PNG metadata,
    which keeps describing the generation the image came from — ComfyUI's own
    embedded graph chunk in that same PNG does carry the override text, which
    is how its `/history` record works. Ignored for
    every other `kind`,
    including `"homogenize"` — its `TiledRefineParams` denoise is a fixed
    low-denoise seam-blend pass by design, with no customize step of its
    own, though `tile_controlnet_strength_override` would need extending to
    reach it if that ever changes.
    `detail_prompt`/`detail_negative_prompt`/`denoise` are a one-shot
    override for `kind="hand_drawn"` only (`DETAIL_PROMPT_KINDS` —
    handlers.py's "✏️ Detail Prompt" flow: a freehand mask plus a prompt
    describing that region, collected together in one webapp visit and run
    immediately, never saved for a later tap) — each independent, `None`
    keeping the image's own prompt / falling through to
    `base_params.detailer_denoise` (the checkpoint's own tuned default, if
    any — see `_refresh_detailer_tunables` above) and only then
    `DrawnMaskHandDetailerParams`' own hard-coded default denoise (0.5).
    `detailer_cfg`/`detailer_steps` have no equivalent one-shot field on
    "✏️ Detail Prompt" at all — they apply straight from the checkpoint's
    profile whenever set, for every `_DETAILER_TUNABLE_KINDS` kind alike.
    Every other kind ignores all three (save `denoise` for `"fix_drawn"`, below); in
    particular `kind="fix_drawn"` always uses its own fixed prompt choice
    (blank, or the `fix_artifact_checkpoint` profile's "background
    scenery") — "🩹 Fix Artifact" has no prompt field of its own to pass
    one from. `denoise` alone *does* reach `"fix_drawn"` too, for the
    "🎚️ Redo…" picker (see `_fix_drawn_denoise_field` for which field it
    lands on); `None` keeps `DrawnMaskFixParams`' own defaults.
    `is_detail_prompt` is a separate signal from all three of those — it's
    perfectly possible for "✏️ Detail Prompt" to be submitted with both
    fields left blank (falling back to the image's own prompt, same
    outcome as a plain "🖌️ Draw Mask" tap that never had prompt fields to
    begin with), so `detail_prompt`/`detail_negative_prompt` being None
    doesn't mean "this is a Draw Mask call". `handlers.py`'s
    `_DRAWN_MASK_KINDS` is what actually knows which of the three
    `storage.py` `inpaint_job.kind`s ("hand"/"fix"/"detail") a given call
    came from, and passes `is_detail_prompt=True` only for "detail" — the
    one and only thing it gates is whether `kind="hand_drawn"` even
    considers conditioning on `tile_controlnet` at all (see `ModelProfile.
    detail_prompt_tile_controlnet`, `build_hand_detailer_drawn_mask`'s
    `enable_tile_controlnet`). Ignored entirely for every other `kind`.
    `tile_controlnet_override` is the WebApp's own checkbox on "✏️ Detail
    Prompt" (unlike `detail_prompt`/`detail_negative_prompt`/`denoise`,
    which are free text/blank-means-unset, a checkbox is always
    definitely checked or unchecked, so this is `True`/`False` for every
    real submission and `None` only when there was never a checkbox to
    submit in the first place — a plain "🖌️ Draw Mask"/"🩹 Fix Artifact"
    job, or a `"detail"` job's stored `inpaint_redo` row from before this
    existed). When not `None` it wins outright over
    `base_params.detail_prompt_tile_controlnet`, whatever the checkpoint's
    *current* profile says — the whole point of a per-submission checkbox
    is letting one tap try it without needing to flip the profile's JSON
    field first. `None` falls back to `is_detail_prompt and
    base_params.detail_prompt_tile_controlnet` exactly as before this
    parameter existed. Ignored entirely for every `kind` other than
    `"hand_drawn"`.
    `detailer_disable_lora_override` is the WebApp's own "Disable LoRAs for
    this detailer pass" checkbox — same always-`True`/`False`-or-`None`
    shape as `tile_controlnet_override`, but *not* scoped to
    `is_detail_prompt`: the editor shows it for a plain "🖌️ Draw Mask" job
    too (see `handlers.py`'s `postprocess_callback`), since
    `detailer_disable_lora` matters for any detailer pass, not just the
    tile-ControlNet experiment "✏️ Detail Prompt" owns. When not `None` it
    wins outright over `base_params.detailer_disable_lora` — whatever the
    checkpoint's current profile says (`_refresh_detailer_tunables`) or
    whatever was frozen into the image at generation time — the same
    "one tap tries it without touching the profile's JSON file" reasoning
    as the tile-ControlNet checkbox. Reaches `_build_drawn_mask_detailer`/
    `_build_anima_fix_drawn_mask` via `_detailer_base` regardless of `kind`,
    but today only `"hand_drawn"` callers (`handlers.py`) ever supply a
    non-`None` value — "🩹 Fix Artifact" (`"fix_drawn"`) has no WebApp
    checkbox for it (see `handlers.py`'s `postprocess_callback`, which never
    builds one for that job kind).

    `<lora:…>` tags in `detail_prompt`/`detail_negative_prompt` add LoRAs
    to this one pass, or replace the inherited ones when
    `detailer_disable_lora` ends up set — see `_apply_detail_loras`.
    `extra_loras` (`"hand_drawn"` only) does the same with LoRAs that are
    already resolved — a regional LoRA pass (`apply_region_lora`)."""
    base_params = _to_post_process_base(full_params)
    if kind in DETAIL_PROMPT_KINDS:
        base_params = _apply_detail_prompt(base_params, detail_prompt, detail_negative_prompt)
    if kind in _TILED_UPSCALE_KINDS:
        base_params = _refresh_tunable_defaults(base_params, profiles)
    if kind in _DETAILER_TUNABLE_KINDS:
        base_params = _refresh_detailer_tunables(base_params, profiles)
    if kind == "hand_drawn" and is_detail_prompt:
        base_params = _refresh_detail_prompt_tile_controlnet(base_params, profiles)
    if detailer_disable_lora_override is not None:
        base_params = replace(base_params, detailer_disable_lora=detailer_disable_lora_override)
    if kind in DETAIL_PROMPT_KINDS:
        base_params = _apply_detail_loras(base_params, profiles, extra_loras)
    if kind == "upscale" and (
        upscale_denoise_override is not None
        or tile_controlnet_strength_override is not None
        or upscale_prompt_override is not None
        or upscale_negative_prompt_override is not None
    ):
        base_params = replace(
            base_params,
            upscale_denoise=(
                upscale_denoise_override
                if upscale_denoise_override is not None
                else base_params.upscale_denoise
            ),
            tile_controlnet_strength=(
                tile_controlnet_strength_override
                if tile_controlnet_strength_override is not None
                else base_params.tile_controlnet_strength
            ),
            positive_prompt=(
                upscale_prompt_override
                if upscale_prompt_override is not None
                else base_params.positive_prompt
            ),
            negative_prompt=(
                upscale_negative_prompt_override
                if upscale_negative_prompt_override is not None
                else base_params.negative_prompt
            ),
        )
    upload = await client.upload_image(source_image, filename=source_filename)
    uploaded_name = upload["name"]

    # the two drawn-mask kinds upload their mask the same way — hoisted so
    # the (byte-identical) upload + its required-arg check live in one place
    mask_uploaded_name: str | None = None
    if kind in ("hand_drawn", "fix_drawn"):
        if mask_bytes is None:
            raise ValueError(f"{kind} requires mask_bytes")
        mask_upload = await client.upload_image(mask_bytes, filename=f"mask_{source_filename}")
        mask_uploaded_name = mask_upload["name"]

    detection_node_id: str | None = None
    if kind == "upscale":
        upscale_params = UpscaleParams()
        if base_params.upscale_denoise is not None:
            upscale_params = replace(upscale_params, denoise=base_params.upscale_denoise)
        prompt_graph, save_node_id = build_upscale(uploaded_name, base_params, upscale_params)
    elif kind == "homogenize":
        prompt_graph, save_node_id = build_tiled_refine(
            uploaded_name, base_params, TiledRefineParams()
        )
    elif kind == "face":
        face_params = replace(
            FaceDetailerParams(),
            **_detailer_cfg_steps_overrides(base_params, base_params.detailer_denoise),
        )
        prompt_graph, save_node_id, detection_node_id = build_face_detailer(
            uploaded_name, base_params, face_params
        )
    elif kind == "hand":
        hand_params = replace(
            HandDetailerParams(),
            **_detailer_cfg_steps_overrides(base_params, base_params.detailer_denoise),
        )
        prompt_graph, save_node_id, detection_node_id = build_hand_detailer(
            uploaded_name, base_params, hand_params
        )
    elif kind == "hand_manual":
        if point_frac is None:
            raise ValueError("hand_manual requires point_frac")
        image_size = Image.open(io.BytesIO(source_image)).size
        manual_params = (
            ManualHandDetailerParams()
            if box_size_frac is None
            else ManualHandDetailerParams(box_size_frac=box_size_frac)
        )
        manual_params = replace(
            manual_params,
            **_detailer_cfg_steps_overrides(base_params, base_params.detailer_denoise),
        )
        prompt_graph, save_node_id = build_hand_detailer_manual(
            uploaded_name, base_params, manual_params, point_frac, image_size
        )
    elif kind == "hand_drawn":
        # the same resolver the "🎚️ Redo…" picker shows, so the denoise it
        # displays and the one that runs can't drift apart (D-3)
        effective_denoise = resolve_drawn_mask_denoise("hand_drawn", full_params, profiles, denoise)
        drawn_hand_params = replace(
            DrawnMaskHandDetailerParams(),
            **_detailer_cfg_steps_overrides(base_params, effective_denoise),
        )
        if not is_detail_prompt:
            enable_tile_controlnet = False
        elif tile_controlnet_override is not None:
            enable_tile_controlnet = tile_controlnet_override
        else:
            enable_tile_controlnet = base_params.detail_prompt_tile_controlnet
        prompt_graph, save_node_id = build_hand_detailer_drawn_mask(
            uploaded_name,
            mask_uploaded_name or "",
            base_params,
            drawn_hand_params,
            enable_tile_controlnet=enable_tile_controlnet,
        )
    elif kind == "fix_drawn":
        # Off the event loop: this decodes the source image and the mask
        # (both up to the original's full resolution) to work out the
        # inpaint geometry, real CPU work that would otherwise block every
        # other concurrently-scheduled update (see `concurrent_updates(True)`
        # in main.py) for its duration.
        prompt_graph, save_node_id = await asyncio.to_thread(
            _build_fix_drawn_post_process,
            base_params,
            uploaded_name,
            mask_uploaded_name or "",
            source_image,
            mask_bytes,
            profiles,
            denoise,
        )
    else:
        raise ValueError(f"Unknown post-processing kind: {kind}")

    logger.info("Submitting post-process (%s) on %s", kind, uploaded_name)
    raw, history = await _run_graph(client, prompt_graph, save_node_id, on_progress=on_progress)
    data, filename = _tag_images(raw, full_params, kind=kind, graph=prompt_graph)[0]
    unchanged = detection_node_id is not None and await _detailer_found_nothing(
        client, history, detection_node_id
    )
    return GeneratedImage(
        data=data, filename=filename, full_params=full_params, unchanged=unchanged
    )


def _scale_for_kontext(source_image: bytes) -> tuple[bytes, tuple[int, int]]:
    """Resize `source_image` to its nearest `KONTEXT_RESOLUTIONS` entry
    (Lanczos, then a centre crop of whatever sliver the aspect-ratio snap
    leaves over — the same thing `FluxKontextImageScale` does), returned as
    PNG bytes plus the resulting size.

    Done here rather than with that node in-graph for two reasons: the
    graph's empty latent needs the dimensions up front, and a 4x-upscaled
    source is ~16MP — shipping all of it to ComfyUI just to throw 15/16ths
    away on arrival is pointless upload time."""
    image = Image.open(io.BytesIO(source_image)).convert("RGB")
    target_w, target_h = kontext_resolution(image.size)
    scale = max(target_w / image.width, target_h / image.height)
    resized = image.resize(
        (max(target_w, round(image.width * scale)), max(target_h, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - target_w) // 2
    top = (resized.height - target_h) // 2
    cropped = resized.crop((left, top, left + target_w, top + target_h))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue(), (target_w, target_h)


#: How much context around the painted region's bounding box the Kontext
#: crop adds, as a share of the bbox's longer side. Kontext only "sees" what
#: is inside its `ReferenceLatent`, and a crop barely bigger than the mark
#: itself gives it nothing to blend the change into — the live failure that
#: set this was a painted jacket patch whose edit stopped at a hard rectangle
#: because the model never saw the rest of the jacket.
_KONTEXT_CROP_PADDING = 0.35

#: How far the painted mask is grown, and how wide its edge feathered, when
#: stitching the edited crop back in — as shares of the source's shorter
#: side, so the falloff scales with the image the way the detailers'
#: grow/blur params do (`_fix_drawn_geometry`), capped because
#: `ImageFilter.MaxFilter` is a square-kernel filter whose cost grows with
#: the kernel area — an uncapped 20px grow on a 4096px source means a
#: 41px-wide kernel over the whole crop, seconds for what is a rounding
#: error in the falloff. Growing past the painted edge matters because
#: Kontext regenerates the *whole* crop: a stroke drawn just inside a hard
#: outline would leave an unedited sliver of the old content between
#: outline and stitch edge.
_KONTEXT_MASK_GROW_RATIO = 0.005
_KONTEXT_MASK_GROW_MAX = 10
_KONTEXT_MASK_FEATHER_RATIO = 0.012
_KONTEXT_MASK_FEATHER_MAX = 24


def _kontext_mask_at_source_size(source_image: bytes, mask_png: bytes) -> bytes:
    """The painted mask resized to the source's pixel dimensions if it
    isn't already — normally it is (the relay canvas sizes itself to the
    full-dimension reference copy, see `_to_display_jpeg`), but when
    `_fetch_source_image` falls back to Telegram's copy of a big image the
    two can disagree, and both the crop-box bbox and the stitch composite
    need mask and source in one coordinate space. Done once up front so
    neither has to re-derive it."""
    size = Image.open(io.BytesIO(source_image)).size
    mask = Image.open(io.BytesIO(mask_png))
    if mask.size == size:
        return mask_png
    logger.info(
        "Kontext paint mask is %s against a %s source; resampling it to match",
        mask.size,
        size,
    )
    buf = io.BytesIO()
    # BILINEAR, not LANCZOS: masks are binary-ish, and Lanczos' undershoot
    # rings faint nonzero halos a few px past the mark — enough to shift
    # the bbox that `_kontext_crop_box` keys off.
    mask.convert("L").resize(size, Image.Resampling.BILINEAR).save(buf, format="PNG")
    return buf.getvalue()


#: The smallest crop side Kontext gets, in *source* pixels. Kontext
#: regenerates its whole canvas from the reference tokens alone, so
#: everything the edit should match — the rest of the painted object, the
#: lighting, the line style — has to be inside the crop. A padded crop
#: smaller than this would be upscaled to the bucket instead, which costs
#: twice: the model edits a Lanczos-blurred reference (and re-synthesizes
#: its own grain, which then fights the source's native detail at the
#: stitch edge), and a 300px window on a 4096px image can't even show the
#: object being edited. Growing the box to ~1024 source pixels costs no
#: compute at all — the bucket is always ~1MP — it just spends the fixed
#: budget on context instead of zoom, which is the right trade for a
#: semantic instruction edit (pixel-level detailing is the detailers' job).
_KONTEXT_MIN_CROP_SIDE = 1024


def _kontext_crop_box(
    mask_bbox: tuple[int, int, int, int], image_size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """The crop Kontext gets for a painted-region edit: the mask's bounding
    box plus `_KONTEXT_CROP_PADDING` of its longer side on every edge, then
    grown to a `_KONTEXT_MIN_CROP_SIDE` square around that box's center (via
    the detailer path's `_expand_axis`) — both clamped to the image."""
    width, height = image_size
    left, top, right, bottom = mask_bbox
    pad = round(_KONTEXT_CROP_PADDING * max(right - left, bottom - top))
    left, top = max(0, left - pad), max(0, top - pad)
    right, bottom = min(width, right + pad), min(height, bottom + pad)
    left, right = _expand_axis(left, right, _KONTEXT_MIN_CROP_SIDE, width)
    top, bottom = _expand_axis(top, bottom, _KONTEXT_MIN_CROP_SIDE, height)
    return (left, top, right, bottom)


def _crop_for_kontext(
    source_image: bytes, mask_png: bytes
) -> tuple[bytes, tuple[int, int, int, int], tuple[int, int]]:
    """The painted region's padded crop, scaled to a `KONTEXT_RESOLUTIONS`
    entry for its own aspect ratio, plus the crop box (in source pixels) and
    that size. Unlike `_scale_for_kontext` this is a plain resize, not a
    scale+centre-crop: the crop box already carries the geometry, and any
    aspect mismatch against the bucket cancels in `_kontext_stitch`'s resize
    back to the crop box.

    This is the whole point of the crop: a 300px mark on a 4MP source gets
    ~1MP of model compute instead of being downscaled to a thumbnail of
    itself alongside the rest of the frame."""
    image = Image.open(io.BytesIO(source_image)).convert("RGB")
    crop_box = _kontext_crop_box(_mask_bbox(mask_png), image.size)
    crop = image.crop(crop_box)
    size = kontext_resolution(crop.size)
    buf = io.BytesIO()
    crop.resize(size, Image.Resampling.LANCZOS).save(buf, format="PNG")
    return buf.getvalue(), crop_box, size


def _kontext_stitch(
    source_image: bytes,
    edited_crop: bytes,
    mask_png: bytes,
    crop_box: tuple[int, int, int, int],
) -> bytes:
    """Composite the ~1MP crop Kontext returned back into the full-size
    source: resize the crop back onto its box and blend it in through the
    painted mask (grown by `_KONTEXT_MASK_GROW_RATIO`, feathered by
    `_KONTEXT_MASK_FEATHER_RATIO`), so everything outside the painted region
    stays pixel-identical to the source and the result keeps the source's
    full resolution. No `SetLatentNoiseMask` in the graph is needed for
    that preservation — the composite does it, which is why
    `build_kontext_edit` stays untouched."""
    image = Image.open(io.BytesIO(source_image)).convert("RGB")
    left, top, right, bottom = crop_box
    crop_w, crop_h = right - left, bottom - top
    edited = (
        Image.open(io.BytesIO(edited_crop))
        .convert("RGB")
        .resize((crop_w, crop_h), Image.Resampling.LANCZOS)
    )
    mask = Image.open(io.BytesIO(mask_png)).convert("L")
    mask = mask.crop(crop_box)
    short_side = min(image.size)
    grow = min(_KONTEXT_MASK_GROW_MAX, max(1, round(_KONTEXT_MASK_GROW_RATIO * short_side)))
    feather = min(
        _KONTEXT_MASK_FEATHER_MAX, max(4, round(_KONTEXT_MASK_FEATHER_RATIO * short_side))
    )
    mask = mask.filter(ImageFilter.MaxFilter(2 * grow + 1)).filter(
        ImageFilter.GaussianBlur(feather)
    )
    image.paste(edited, (left, top), mask)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


async def kontext_edit(
    client: ComfyClient,
    source_image: bytes,
    source_filename: str,
    full_params: GenerationParams,
    instruction: str,
    *,
    files: KontextModelFiles,
    params: KontextParams,
    mask_png: bytes | None = None,
    on_progress: ProgressCallback | None = None,
) -> GeneratedImage:
    """Edit a previously generated image with FLUX.1 Kontext, following a
    natural-language `instruction` ("change the jacket to red leather, keep
    everything else the same").

    Deliberately not a `post_process` kind: every one of those rebuilds the
    image's *own* checkpoint/LoRA/prompt graph, and none of that applies
    here — Kontext is a separate model (`files`) conditioned only on the
    instruction and the source pixels. The result still carries the
    source's `full_params` though, so its own post-processing buttons
    (upscale, detailers) keep working against the original checkpoint.

    `mask_png` (a painted mask at the source's pixel dimensions, from the
    inpaint relay's "🎨 Paint a region" flow) switches to the crop-and-stitch
    path: Kontext only ever runs on the mask's padded crop scaled to a
    ~1MP bucket, and the result is blended back into the full-size source
    through the feathered mask — so only the painted area changes, the
    region gets the model's full ~1MP budget instead of a share of it, and
    the output comes back at the source's own resolution. An empty mask
    (nothing painted) silently falls back to the whole-image path.

    Without a mask the output is always ~1MP (see `KONTEXT_RESOLUTIONS`),
    however large the source was — a 4x upscale comes back at roughly a
    quarter of its side length, to be upscaled again afterwards if
    wanted."""
    if mask_png is not None:
        mask_png = await asyncio.to_thread(_kontext_mask_at_source_size, source_image, mask_png)
    if mask_png is not None and _mask_bbox(mask_png) is None:
        logger.info("Kontext paint job has an empty mask; editing the whole image")
        mask_png = None

    if mask_png is not None:
        crop, crop_box, size = await asyncio.to_thread(_crop_for_kontext, source_image, mask_png)
        raw, prompt_graph = await _kontext_submit(
            client,
            crop,
            source_filename,
            instruction,
            size,
            files,
            params,
            on_progress=on_progress,
            crop_box=crop_box,
        )
        edited_crop, raw_filename = raw[0]
        stitched = await asyncio.to_thread(
            _kontext_stitch, source_image, edited_crop, mask_png, crop_box
        )
        raw = [(stitched, raw_filename)]

    else:
        scaled, size = await asyncio.to_thread(_scale_for_kontext, source_image)
        raw, prompt_graph = await _kontext_submit(
            client,
            scaled,
            source_filename,
            instruction,
            size,
            files,
            params,
            on_progress=on_progress,
        )

    data, filename = _tag_images(raw, full_params, kind="kontext", graph=prompt_graph)[0]
    return GeneratedImage(data=data, filename=filename, full_params=full_params)


async def _kontext_submit(
    client: ComfyClient,
    image: bytes,
    source_filename: str,
    instruction: str,
    size: tuple[int, int],
    files: KontextModelFiles,
    params: KontextParams,
    *,
    on_progress: ProgressCallback | None = None,
    crop_box: tuple[int, int, int, int] | None = None,
) -> tuple[list[tuple[bytes, str]], dict[str, Any]]:
    """The shared upload→build→log→run half of both `kontext_edit` paths:
    `image` is the picture to upload (already scaled to the whole-image
    bucket, or the mask's padded crop) and `size` its target dimensions;
    `crop_box` only labels the log line on the painted path. Returns the
    raw outputs plus the graph they came from, for the caller's
    stitch/tag/wrap step."""
    upload = await client.upload_image(image, filename=f"kontext_{source_filename}")
    prompt_graph, save_node_id = build_kontext_edit(
        upload["name"], instruction, size, files, params
    )
    if crop_box is not None:
        logger.info(
            "Submitting painted Kontext edit on %s at %dx%d (crop box %s)",
            upload["name"],
            *size,
            crop_box,
        )
    else:
        logger.info("Submitting Kontext edit on %s at %dx%d", upload["name"], *size)
    raw, _history = await _run_graph(client, prompt_graph, save_node_id, on_progress=on_progress)
    return raw, prompt_graph


async def remove_background(
    client: ComfyClient,
    source_image: bytes,
    source_filename: str,
    full_params: GenerationParams,
    *,
    on_progress: ProgressCallback | None = None,
) -> GeneratedImage:
    """BiRefNet background removal over a previously generated image: the
    subject, on a transparent RGBA PNG (see `build_bg_removal`). Backs the
    "✂️ Remove BG" button — and its output is the input for
    `add_sticker_outline`.

    Like `kontext_edit`, deliberately not a `post_process` kind — none of
    the image's own checkpoint/LoRA/prompt graph is involved, only its
    pixels — but the result still carries the source's `full_params` so
    its own post-processing keyboard (upscale, "📥 Download file", the
    outline pass) keeps working. The PNG keeps its alpha through
    `SaveImage`/`/view`; what Telegram does with it is the handlers'
    problem (sendPhoto would flatten it — see
    `handlers._send_cutout_pair`)."""
    upload = await client.upload_image(source_image, filename=f"cutout_{source_filename}")
    prompt_graph, save_node_id = build_bg_removal(upload["name"])
    logger.info("Submitting background removal on %s", upload["name"])
    raw, _history = await _run_graph(client, prompt_graph, save_node_id, on_progress=on_progress)
    data, filename = _tag_images(raw, full_params, kind="cutout", graph=prompt_graph)[0]
    return GeneratedImage(data=data, filename=filename, full_params=full_params)


#: Alpha level `_outline_padding` boxes the subject at: core `ThresholdMask`
#: compares `mask > value`, so the 0.5 `build_sticker_outline` puts on the
#: subject before growing keeps exactly alpha >= 128 — and the soft cutout
#: fringe below that level never grows, so it never asks for canvas.
#: `_subject_bbox` calls the same level the cutout's *solid core*, so changing
#: it retunes the sticker outline's padding and the crop's subject box together.
_OUTLINE_GROWTH_ALPHA = 128


def _nearest_ratio_fit(min_w: int, min_h: int, width: int, height: int) -> tuple[int, int]:
    """The smaller `min_w x min_h` canvas whose ratio is the source's to within
    rounding — one axis derived off the other's minimum by integer
    round-half-up, both orders tried. Only reached when the exact same-ratio
    enlargement is absurd (see `_outline_padding`): it buys a ratio a fraction
    of a percent off instead of several times the pixels. One of the two orders
    always fits, since whichever axis grew proportionally more derives the
    other past its own minimum."""
    h_first = ((min_h * width + height // 2) // height, min_h)
    w_first = (min_w, (min_w * height + width // 2) // width)
    return min(
        (fit for fit in (h_first, w_first) if fit[0] >= min_w and fit[1] >= min_h),
        key=lambda fit: fit[0] * fit[1],
    )


def _alpha_bbox(alpha: Image.Image, threshold: int) -> tuple[int, int, int, int] | None:
    """`getbbox` of an alpha band thresholded at `threshold` — lookup-table
    `point` rather than a lambda: everything below the threshold becomes 0 and
    `getbbox` then boxes the non-zero part."""
    return alpha.point([0] * threshold + [255] * (256 - threshold)).getbbox()


def _outline_padding(source: Image.Image, outline_px: int) -> tuple[int, int, int, int]:
    """The transparent margin the outline pass needs, per edge (left, top,
    right, bottom) — always growing the canvas at the source's exact aspect
    ratio. `source` is the decoded RGBA image.

    `GrowMask` cannot grow past the canvas, so an edge needs room only when the
    subject comes within `outline_px` of it, and then exactly that shortfall —
    a portrait cropped at the bottom needs the full width there, a subject
    floating in the middle needs nothing anywhere. Padding all four sides
    unconditionally (what this did first) grows the canvas by dead transparent
    border on edges that were fine, which "🔲 Crop" then has to undo.

    On top of the geometric shortfall goes `sticker_outline_opening`'s
    `kernel_size // 2`, i.e. 1.5σ of the graph's disk opening — a safety band
    rather than a hard necessity. The opening can only remove area, so the
    finished border never reaches past the grown edge, and the blur does not
    read zeros past the canvas edge; but the graph's own calibration
    puts its level sets ~1σ off the edge it works on (erode at 0.84, regrow at
    0.16), so with the bare shortfall the finished border ends flush with the
    canvas boundary, where one rounding in `GrowMask`'s diamond growth or in
    that 0.16 threshold loses the outer row of the border — the defect the
    padding exists to prevent. 1.5σ over-estimates that ~1σ reach by at most
    3px.

    The aspect ratio then drags the rest along, and deliberately so: a canvas
    grown on one axis only hands every later pass — the sticker square, and
    `crop_transparent_margins` locking onto the ratio it is given most of all —
    a framing that was never asked for. So the growth is the smallest
    enlargement of the source's own ratio (its reduced pair `unit_w × unit_h`,
    scaled by one common factor) that still covers both axes' shortfalls, and
    the room that drags along is split across that axis' two edges. A 4096²
    frame whose subject is 70px short at the bottom becomes 4166², with 35px
    gained left and right — never 4096×4166.

    The one exception is a source whose two sides share no divisor (an
    arbitrary uploaded PNG, not a ComfyUI bucket): there the exact-ratio step
    is the whole image, so a 1px shortfall would double both axes and
    quadruple what `GrowMask` has to dilate, and `_nearest_ratio_fit` takes a
    canvas a fraction of a percent off the ratio instead.

    A source with no pixel at the growth alpha gets no padding at all: nothing
    grows there, so there is nothing to make room for."""
    bbox = _alpha_bbox(source.getchannel("A"), _OUTLINE_GROWTH_ALPHA)
    if bbox is None:
        return 0, 0, 0, 0
    _, kernel = sticker_outline_opening(outline_px)
    need = outline_px + kernel // 2
    width, height = source.size
    left, top, right, bottom = bbox
    short = (
        max(0, need - left),
        max(0, need - top),
        max(0, need - (width - right)),
        max(0, need - (height - bottom)),
    )
    if not any(short):
        return 0, 0, 0, 0
    min_w, min_h = width + short[0] + short[2], height + short[1] + short[3]
    unit = math.gcd(width, height)
    unit_w, unit_h = width // unit, height // unit
    # ceiling division, integer rather than float: a pixel count this large
    # must not round through a float
    units = max(-(-min_w // unit_w), -(-min_h // unit_h))
    target_w, target_h = units * unit_w, units * unit_h
    if 2 * target_w * target_h > 3 * width * height:
        # `unit` is 1 whenever the source's two sides are coprime — an
        # arbitrary uploaded RGBA edit rather than a ComfyUI bucket — and then
        # the exact-ratio step is the whole image: a 1px shortfall would double
        # both axes and quadruple the canvas, which this pass pays for in
        # `GrowMask` dilation over every pixel. Trade a fraction of a percent
        # of ratio for not doing that; the exact lock still applies to every
        # normal (multiples-of-8) source.
        target_w, target_h = _nearest_ratio_fit(min_w, min_h, width, height)
    extra_x = target_w - width - short[0] - short[2]
    extra_y = target_h - height - short[1] - short[3]
    return (
        short[0] + extra_x // 2,
        short[1] + extra_y // 2,
        short[2] + extra_x - extra_x // 2,
        short[3] + extra_y - extra_y // 2,
    )


def _pad_for_outline(png: bytes, outline_px: int) -> tuple[bytes, tuple[int, int, int, int]]:
    """`_outline_padding` applied through `_pad_transparent`, over one decode
    (a 4096px RGBA PNG is a third of a second of zlib each way) and kept
    together so the margin the caller logs is the margin that was applied."""
    with Image.open(io.BytesIO(png)) as im:
        source = im.convert("RGBA")
        padding = _outline_padding(source, outline_px)
        return _pad_transparent(source, padding), padding


def _pad_transparent(source: Image.Image, padding: tuple[int, int, int, int]) -> bytes:
    """Grow a transparent RGBA image's canvas by `padding` — (left, top, right,
    bottom), each edge its own amount (the new margin is transparent). The
    outline pass needs it: `GrowMask`
    cannot grow past the canvas edge, so a subject that touches an edge (a
    portrait cropped at the bottom) would come back with no border along that
    edge and a flat-cut border next to it. The padding is done here rather
    than in the graph because there is no mask-padding node — and, at whatever
    width `_outline_padding` sizes it to, it keeps the finished border off the
    canvas boundary entirely.
    Mask-less `paste` deliberately: pasting with the image as its own mask
    blends *through* the alpha for RGB and alpha alike, which premultiplies
    the colour and squares the alpha (the sticker halo bug, see
    `handlers._to_telegram_sticker`)."""
    left, top, right, bottom = padding
    canvas = Image.new(
        "RGBA",
        (source.width + left + right, source.height + top + bottom),
        (0, 0, 0, 0),
    )
    canvas.paste(source, (left, top))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


async def add_sticker_outline(
    client: ComfyClient,
    source_image: bytes,
    source_filename: str,
    full_params: GenerationParams,
    outline_px: int,
    *,
    on_progress: ProgressCallback | None = None,
) -> GeneratedImage:
    """White die-cut outline around an already-transparent subject
    (see `build_sticker_outline`) — the "⭕ Outline" button. Runs on the
    source's own alpha, no segmentation model, so `source_image` needs one:
    the handlers check before offering the button (`_has_alpha`). Same
    carry-forward rules as `remove_background`.
    The source is uploaded with transparent margin only where the border would
    otherwise be clipped, and always at the source's own aspect ratio (see
    `_outline_padding`): an edge with slack keeps it, and an edge that needs
    room drags its own axis — and, to hold the ratio, the other axis with it —
    by the smallest amount that fits."""
    padded, padding = await asyncio.to_thread(
        # PNG decode + re-encode of a 4x upscale is a second of zlib, and
        # every handler shares one event-loop thread — same reason
        # `_to_telegram_sticker` goes through `to_thread`
        _pad_for_outline,
        source_image,
        outline_px,
    )
    upload = await client.upload_image(padded, filename=f"sticker_{source_filename}")
    prompt_graph, save_node_id = build_sticker_outline(upload["name"], outline_px)
    logger.info(
        "Submitting sticker outline on %s (outline %dpx, canvas padding %s)",
        upload["name"],
        outline_px,
        padding,
    )
    raw, _history = await _run_graph(client, prompt_graph, save_node_id, on_progress=on_progress)
    data, filename = _tag_images(raw, full_params, kind="outline", graph=prompt_graph)[0]
    return GeneratedImage(data=data, filename=filename, full_params=full_params)


#: Alpha below this counts as empty when `crop_transparent_margins` looks for
#: the subject. A cutout's antialiased edge trails off through low alpha
#: values, and counting those as subject keeps a halo of dead canvas inside
#: the crop — the one thing the button is supposed to remove. What counts as
#: *subject* is `_subject_bbox`: this level, but only within `_CROP_FRINGE_MIN`
#: /`_CROP_FRINGE_FRAC` of the solid core.
CROP_ALPHA_THRESHOLD = 8
#: Alpha that counts as *solid* subject, and the anchor the subject box is
#: measured from. `build_bg_removal` hands BiRefNet's soft matte straight to
#: `JoinImageWithAlpha`, with no threshold or cleanup, and that matte is never
#: cleanly zero: an invisible haze of alpha ~10-60 sits over the whole frame
#: and stray specks do too. Measured frame-wide at `CROP_ALPHA_THRESHOLD` that
#: boxes in the haze rather than the subject — the crop keeps most of the
#: frame, and once the aspect lock has to fit that inflated box it finds
#: nothing to cut at all. The solid level is `_OUTLINE_GROWTH_ALPHA`, the same
#: one the outline pass grows from, and well above what the haze usually
#: reaches — a denser wash is inseparable from the subject and the ladder then
#: falls back to the core.
#: How far outside that solid core the low-alpha search reaches: soft edge
#: fringe only ever sits next to the subject, haze and specks do not. A tail
#: that stays inside it is kept whole at any alpha above the threshold; one
#: that reaches past it is dropped entirely, not trimmed at the allowance —
#: the box is anchored on a core *box*, so there is nothing to trim against.
#: That cliff is the reason for the connected-component entry in TODO.
_CROP_FRINGE_FRAC = 0.15
_CROP_FRINGE_MIN = 32
#: Alpha levels `_subject_bbox` re-measures at *inside* that window, loosest
#: first, stopping at the first whose box does not press a window edge the
#: canvas left room behind. Best-effort separation: it works while the residue
#: is fainter than the subject's own edge, which is the usual case (haze at
#: 10-60, edge at 40-120). Where the two alphas overlap — haze at 40 over an
#: edge at 40 — no threshold separates them and the edge is lost with the haze;
#: `_CROP_FRINGE_FRAC` then keeps the loss to one fringe-width.
_CROP_ALPHA_LEVELS = (CROP_ALPHA_THRESHOLD, 32, 64)


def _subject_bbox(rgba: Image.Image) -> tuple[int, int, int, int] | None:
    """The subject's bounding box for `crop_transparent_margins`: the pixels at
    `CROP_ALPHA_THRESHOLD` around the solid core (`_alpha_bbox` at
    `_OUTLINE_GROWTH_ALPHA`), ignoring anything further from that core than the
    fringe allowance.

    The frame-wide low-alpha box alone is not usable: BiRefNet's matte is never
    cleanly zero, so an invisible haze of alpha ~10-60 covers the whole frame
    and stray specks sit in it too. Boxed in, that haze *is* the subject — the
    crop keeps most of the frame, and once the aspect lock has to fit that
    inflated box it finds nothing to cut at all. So the core anchors a window
    (`_CROP_FRINGE_FRAC` of its longer side, never less than `_CROP_FRINGE_MIN`):
    a low-alpha box that stays inside it is the subject, and one that sticks out
    is re-measured inside it.

    Re-measuring tightens the alpha level only as far as the contamination
    forces, judged by whether the box *presses* an edge the window still had
    room behind (an edge the canvas itself clamps is the subject legitimately
    reaching it): haze at alpha 10 next to a fringe at 40 falls to 32 and keeps
    the fringe, while a clean cutout never leaves the first level. What it does
    *not* do is trim a long soft tail at the allowance — a tail reaching past
    the window presses it at every level and the core is all that is left, so
    the whole tail goes. Anchoring on a box gives nothing to trim against; the
    connected-component entry in TODO is the way to fix that properly.

    One further limit, from the same box anchor: a *solid* speck, at or above
    the core level, widens the core and the window with it, so only specks
    below that level get filtered.

    A subject with no solid pixel at all keeps the plain low-alpha box: there is
    no core to anchor a window on."""
    alpha = rgba.getchannel("A")
    loose = _alpha_bbox(alpha, CROP_ALPHA_THRESHOLD)
    if loose is None:
        return None
    solid = _alpha_bbox(alpha, _OUTLINE_GROWTH_ALPHA)
    if solid is None:
        return loose
    allowance = max(
        _CROP_FRINGE_MIN,
        round(_CROP_FRINGE_FRAC * max(solid[2] - solid[0], solid[3] - solid[1])),
    )
    window = (
        max(0, solid[0] - allowance),
        max(0, solid[1] - allowance),
        min(rgba.width, solid[2] + allowance),
        min(rgba.height, solid[3] + allowance),
    )
    if (
        window[0] <= loose[0]
        and window[1] <= loose[1]
        and window[2] >= loose[2]
        and window[3] >= loose[3]
    ):
        return loose
    clipped = alpha.crop(window)
    width, height = clipped.size

    def presses(box: tuple[int, int, int, int]) -> bool:
        """True when the box reaches a window edge that is not the canvas edge —
        i.e. something at this level sits in the allowance's spare room. Haze
        and specks do that from everywhere; a subject's own edge does it only
        by reaching *past* the allowance, which is the cliff above."""
        return (
            (window[0] > 0 and box[0] == 0)
            or (window[1] > 0 and box[1] == 0)
            or (window[2] < rgba.width and box[2] == width)
            or (window[3] < rgba.height and box[3] == height)
        )

    for level in _CROP_ALPHA_LEVELS:
        box = _alpha_bbox(clipped, level)
        if box is not None and not presses(box):
            return (
                box[0] + window[0],
                box[1] + window[1],
                box[2] + window[0],
                box[3] + window[1],
            )
    return solid  # haze at or above every ladder level: the core is all that
    # survives the ladder, and the only box still guaranteed to be subject


def _aspect_locked_crop_box(
    size: tuple[int, int], bbox: tuple[int, int, int, int] | None
) -> tuple[int, int, int, int] | None:
    """The crop box for `crop_transparent_margins`: `bbox` (the subject's
    bounding box) grown along its roomier axis until it has the *source
    image's* aspect ratio, kept centred on the subject and clamped inside the
    canvas. Returns None when there is nothing to cut: no subject at all, or an
    aspect-locked box that already is the whole canvas.

    Flush on purpose: the box ends on the subject's outermost pixel that counts
    at `CROP_ALPHA_THRESHOLD`, with no breathing room around it. Anything
    fainter than that threshold is empty canvas, so on the loose path nothing
    visible is cut; when `_subject_bbox` had to tighten its alpha level because
    of haze, the flush edge sits at that higher level and the faintest fringe
    there is cut with the haze (see `_CROP_ALPHA_LEVELS`). A percentage margin
    used to be added here — 2% of the bbox's longer side on every edge — and it
    was strictly harmful: it re-adds the dead border the button exists to
    remove, which then shrinks the subject again inside the 512px Telegram
    square (on a real 4096² sticker the flush box renders that subject at
    492px; the padded box would have rendered it at 482px — and its padding
    exceeded the canvas, so that crop never even happened), and it inflates
    the box past the canvas for a subject that
    already nearly spans it, which is the normal state after ⭕
    Outline, so the button answered "nothing to crop" on images with visible
    margin on all four sides.

    Growing rather than shrinking is what makes the box fit: the canvas has
    the target ratio, so a box with that ratio fits whenever its other side
    does — `bbox_h <= height` implies `bbox_h * width / height <= width`,
    which is why the rounding below can never overshoot the canvas (and can
    never cut into the bbox either: the grown axis only ever gets larger, and
    when neither branch runs the bbox already has the exact ratio).
    Round-half-up rather than floor: the grown axis is exact either way, but a
    floor leaves the *other* axis off by up to `width/height` px on an extreme
    bbox (a 1px-tall subject in a 16:9 canvas measures 1.44px of drift), and
    rounding halves that worst case."""
    width, height = size
    if bbox is None:
        return None
    left, top, right, bottom = bbox
    box_w, box_h = right - left, bottom - top
    if box_w * height < box_h * width:
        box_w = (box_h * width + height // 2) // height
    elif box_w * height > box_h * width:
        box_h = (box_w * height + width // 2) // width
    left = min(max(0, (left + right - box_w) // 2), width - box_w)
    top = min(max(0, (top + bottom - box_h) // 2), height - box_h)
    # Checked after the expansion, not before: a subject that spans the
    # canvas in the ratio's binding direction (full-height in a landscape
    # image) can't be trimmed at all without changing the ratio, and
    # re-sending the same image is worse than saying so.
    if (left, top, left + box_w, top + box_h) == (0, 0, width, height):
        return None
    return left, top, left + box_w, top + box_h


def crop_transparent_margins(
    source_image: bytes,
    source_filename: str,
    full_params: GenerationParams,
) -> GeneratedImage | None:
    """Cut the empty transparent border off a cutout while keeping the
    source's aspect ratio — the "🔲 Crop" button, the third step of the
    sticker workflow after ✂️ Remove BG and ⭕ Outline.

    Deliberately not a ComfyUI pass: trimming a known alpha channel is
    geometry, not inference, so this runs locally in Pillow — no upload, no
    queue, no model, and it works on any transparent result (a bare cutout,
    an outlined sticker, an uploaded PNG). The bounding box comes from
    `_subject_bbox` — the alpha channel at `CROP_ALPHA_THRESHOLD`, anchored on
    the solid core so BiRefNet's haze can't box in the whole frame; the box is
    then made aspect-locked to the source (see `_aspect_locked_crop_box`),
    which is the whole point: the free-form alpha bbox would change the ratio
    and give the next pass a different shape to work on. The box is flush with
    the subject — no margin around it — because that margin is exactly the dead
    canvas this button is tapped to remove, and it costs the subject size again
    in the 512px Telegram square.

    Returns None when there is nothing to cut — an image that is fully
    transparent, or a subject that already fills the frame. The second case
    includes a subject that merely *spans* the frame along one axis: the box
    has to keep the source's ratio, so 200px of visible slack on the other
    axis still leaves nothing cuttable. The caller says so instead of sending
    a copy of the same image back.
    `handlers._run_crop_and_send` renames the result to a
    `TELEGRAM_ONLY_FILENAME_PREFIX` name: unlike the other two passes nothing
    was ever written to ComfyUI's output folder, so Telegram's copy is the
    only one a follow-up tap can read."""
    with Image.open(io.BytesIO(source_image)) as im:
        rgba = im.convert("RGBA")
        box = _aspect_locked_crop_box(rgba.size, _subject_bbox(rgba))
        if box is None:
            return None
        cropped = rgba.crop(box)
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    data, filename = _tag_images(
        [(buf.getvalue(), f"cropped_{source_filename}")], full_params, kind="crop", graph={}
    )[0]
    return GeneratedImage(data=data, filename=filename, full_params=full_params)


def crop_block_reason(source_image: bytes) -> Literal["empty", "tight"]:
    """Which dead end `crop_transparent_margins` hit when it returned None —
    nothing in the image but residue, or content the aspect lock can no longer
    frame — so the button can say *why* rather than guess. Only for the reply
    text: the crop answers both with None, and telling them apart needs a
    decode the crop already threw away.

    A solid core (alpha >= `_OUTLINE_GROWTH_ALPHA`, the level `_subject_bbox`
    anchors on) means there is a subject, so the lock is what ran out of room.
    Without one the question is whether the low-alpha content is a subject at
    all, and the only signal available is shape: BiRefNet's residue — faint or
    dense, the ladder cannot tell those apart from here — washes over the whole
    frame, while a wholly soft subject usually has an edge somewhere inside it.
    So a box covering the frame is residue, and a box with canvas left outside
    it is a subject the lock cannot tighten. A soft subject that itself reaches
    all four edges is indistinguishable from residue and gets called residue:
    the shape signal runs out, and "nothing to frame" is the safer thing to say
    about a wash than "that fills the frame" about an empty frame."""
    with Image.open(io.BytesIO(source_image)) as im:
        rgba = im.convert("RGBA")
        box = _subject_bbox(rgba)
        if box is None:
            return "empty"
        if _alpha_bbox(rgba.getchannel("A"), _OUTLINE_GROWTH_ALPHA) is not None:
            return "tight"
        covers_frame = (
            box[0] == 0 and box[1] == 0 and box[2] >= rgba.width and box[3] >= rgba.height
        )
        return "empty" if covers_frame else "tight"


async def repeat(
    client: ComfyClient,
    full_params: GenerationParams,
    *,
    on_progress: ProgressCallback | None = None,
    auto_region_loras: bool = False,
    on_stage: StageCallback | None = None,
    on_note: NoteCallback | None = None,
    clamp_batch: bool = True,
    profiles: list[ModelProfile] | None = None,
    seed: int | None = None,
) -> list[GeneratedImage]:
    """Re-run an entire base txt2img request — all `batch_size` images — with
    the same resolved settings but a forced-fresh seed. Backs the chat-level
    "🔁 Generate Again" button, for quickly cranking out more variations of
    the same prompt without retyping it or picking a specific image.
    `auto_region_loras`/`on_stage` as in `generate`. `seed` pins the seed
    instead — "🦴 Pose strength…" re-running one image's batch to compare a
    setting on the same noise; such frozen-seed re-runs must pass
    `clamp_batch=False` (see `_run_txt2img`: a smaller batch draws different
    noise and would silently reproduce the wrong slice)."""
    fresh_params = replace(full_params, seed=seed)
    return await _run_txt2img(
        client,
        fresh_params,
        kind="repeat",
        on_progress=on_progress,
        auto_region_loras=auto_region_loras,
        on_stage=on_stage,
        on_note=on_note,
        clamp_batch=clamp_batch,
        # `repeat` has no single resolved profile — the caller's full list
        # is what `handlers.again_callback` keeps fresh in `bot_data`
        profiles=profiles,
    )


# --- regional LoRAs -------------------------------------------------------------
#
# A `/rp` region's own `<lora:…>` can't be applied while sampling — Attention
# Couple runs every region through one shared model — so it's applied after:
# a detailer pass (the same graph "✏️ Detail Prompt" runs) over that region's
# character, with the region's prompt and the LoRA loaded. The mask is the
# people in the image (`build_person_masks`) cut to the region's box: the
# person detector finds characters but merges ones that touch, so it can't
# tell them apart; the box can, as long as each character mostly stayed in
# its own region. Where they touch, the box's edge is the mask's edge — the
# likeliest place for a seam, which is why the default is to show this mask
# in the editor for a correction first (`handlers`' "🎭 Region LoRAs"), with
# running it unattended as a chat setting.

#: Denoise of a regional LoRA pass unless the profile sets
#: `regional_lora_denoise`.
REGION_LORA_DEFAULT_DENOISE = 0.6

#: Below this share of the region's box covered by people, the person mask
#: is taken to have missed the character and the whole box is used instead.
_REGION_MIN_PEOPLE_SHARE = 0.03

#: How far the mask is grown past the people's outline, as a share of the
#: image's shorter side, so hair/edge pixels the detector left out get
#: redrawn too.
_REGION_MASK_GROW = 0.01


def has_region_loras(params: GenerationParams) -> bool:
    return any(region.loras for region in params.regions)


def region_lora_mask(people: np.ndarray, region: RegionSpec) -> tuple[np.ndarray, bool]:
    """The mask a region's LoRA pass repaints: `people` (a boolean
    foreground mask, full image size) inside the region's area, grown by
    `_REGION_MASK_GROW`. The area is the region's box, or for a painted
    region its painted side — which, unlike a box edge, can follow the line
    between two touching characters. Returns `(mask, from_people)` —
    `from_people` is False when too little of the area was people and the
    area itself was used instead."""
    height, width = people.shape
    area = region_area(region, width, height)
    mask = people & area
    if mask.sum() < _REGION_MIN_PEOPLE_SHARE * max(1, area.sum()):
        return area, False
    radius = max(1, round(_REGION_MASK_GROW * min(width, height)))
    grown = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(grown) >= 16, True


def region_area(region: RegionSpec, width: int, height: int) -> np.ndarray:
    """Where `region` applies, as a boolean `height` x `width` mask: its
    painted side scaled to that size (the image may since have been
    upscaled), or its box."""
    if region.mask_png is not None:
        painted = Image.open(io.BytesIO(region.mask_png)).convert("L")
        painted = np.asarray(painted.resize((width, height), Image.Resampling.NEAREST)) >= 128
        return ~painted if region.invert_mask else painted
    x0, y0 = round(region.x * width), round(region.y * height)
    x1, y1 = round((region.x + region.w) * width), round((region.y + region.h) * height)
    area = np.zeros((height, width), dtype=bool)
    area[y0:y1, x0:x1] = True
    return area


def mask_to_png(mask: np.ndarray) -> bytes:
    """A boolean mask as the white-on-black grayscale PNG `LoadImageMask`
    (and the mask editor) read."""
    buffer = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


async def detect_people(client: ComfyClient, image: bytes, filename: str) -> np.ndarray:
    """Everyone `build_person_masks` finds in `image`, merged into one
    boolean foreground mask the size of the image."""
    upload = await client.upload_image(image, filename=f"people_{filename}")
    prompt_graph, preview_node_id = build_person_masks(upload["name"])
    raw, _history = await _run_graph(client, prompt_graph, preview_node_id, on_progress=None)
    size = Image.open(io.BytesIO(image)).size
    people = np.zeros((size[1], size[0]), dtype=bool)
    for data, _name in raw:
        mask = Image.open(io.BytesIO(data)).convert("L")
        if mask.size != size:
            mask = mask.resize(size, Image.NEAREST)
        people |= np.asarray(mask) > 127
    return people


async def apply_region_lora(
    client: ComfyClient,
    image: bytes,
    filename: str,
    full_params: GenerationParams,
    region: RegionSpec,
    mask_png: bytes,
    *,
    profiles: list[ModelProfile] | None = None,
    on_progress: ProgressCallback | None = None,
) -> GeneratedImage:
    """One region's LoRA pass on `image`: "✏️ Detail Prompt"'s detailer
    over `mask_png`, with the region's own prompt (already resolved — the
    global prompt, then the region's, trigger words included) and its LoRAs
    added to the image's. The result keeps `full_params`, regions and all,
    so its own "🎭 Region LoRAs" button still offers every region."""
    return await post_process(
        client,
        "hand_drawn",
        image,
        filename,
        full_params,
        mask_bytes=mask_png,
        detail_prompt=region.prompt,
        denoise=full_params.regional_lora_denoise or REGION_LORA_DEFAULT_DENOISE,
        is_detail_prompt=True,
        extra_loras=region.loras,
        profiles=profiles,
        on_progress=on_progress,
    )


async def apply_region_loras(
    client: ComfyClient,
    image: GeneratedImage,
    *,
    profiles: list[ModelProfile] | None = None,
    on_stage: StageCallback | None = None,
) -> GeneratedImage:
    """Every LoRA region's pass on `image`, one after another, unattended.
    People are detected once, on the image as generated — each pass only
    redraws inside its own region, so the next region's character is still
    where it was."""
    regions = [region for region in image.full_params.regions if region.loras]
    if not regions:
        return image
    people = await detect_people(client, image.data, image.filename)
    current = image
    for index, region in enumerate(regions, start=1):
        if on_stage is not None:
            await on_stage(f"Region LoRAs {index}/{len(regions)} ({region.label})")
        mask, _from_people = region_lora_mask(people, region)
        current = await apply_region_lora(
            client,
            current.data,
            current.filename,
            current.full_params,
            region,
            mask_to_png(mask),
            profiles=profiles,
        )
    return current


async def _apply_region_loras_to_all(
    client: ComfyClient,
    images: list[GeneratedImage],
    *,
    profiles: list[ModelProfile] | None,
    on_stage: StageCallback | None,
) -> list[GeneratedImage]:
    if not images or not has_region_loras(images[0].full_params):
        return images
    return [
        await apply_region_loras(client, image, profiles=profiles, on_stage=on_stage)
        for image in images
    ]
