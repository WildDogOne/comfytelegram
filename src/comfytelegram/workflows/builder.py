"""Builds ComfyUI API-format prompt graphs in Python.

We don't use the `comfy` CLI's fragment/blueprint system at runtime — the
bot assembles a graph per user request (variable number of LoRAs, optional
post-processing stage) which is a natural fit for a small Python graph
builder rather than static template JSON with placeholders.

Node wiring and default parameter values here mirror the hand-built
`sample.json` workflow at the project root (see the main README's
"Background: the reference workflow" section for the node-by-node summary),
so a request built here should behave like a manual run of that workflow
once a checkpoint/LoRA/model-file name is substituted in.
One deliberate deviation: `sample.json` saves via WAS Suite's "Image Save"
node; these graphs use the core `SaveImage` node instead, so the bot only
depends on custom node packs that actually add capability (LoRA/upscale/
face-detail packs), not ones that just add convenience widgets.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field, replace
from typing import Any, Literal

NodeRef = tuple[str, int]


def _resolve_seed(seed: int | None) -> int:
    """`seed` unchanged if given, otherwise a fresh random one — shared by
    `GenerationParams.resolved_seed()` and the upscale/face-detail builders'
    own seed handling below."""
    return seed if seed is not None else random.randint(0, 2**32 - 1)


class PromptGraph:
    """A mutable ComfyUI API-format prompt being assembled node by node."""

    def __init__(self) -> None:
        """Start empty; node ids are assigned sequentially from `add()`."""
        self._nodes: dict[str, dict[str, Any]] = {}
        self._next_id = 1

    def add(self, class_type: str, inputs: dict[str, Any], *, title: str | None = None) -> str:
        """Append one node and return its freshly-assigned id, for wiring
        into later nodes' `inputs` as `[node_id, output_index]`."""
        node_id = str(self._next_id)
        self._next_id += 1
        node: dict[str, Any] = {"class_type": class_type, "inputs": inputs}
        if title:
            node["_meta"] = {"title": title}
        self._nodes[node_id] = node
        return node_id

    def as_prompt(self) -> dict[str, Any]:
        """The assembled graph in ComfyUI's API format, ready for
        `ComfyClient.queue_prompt()`."""
        return self._nodes


@dataclass
class LoraSpec:
    """One LoRA to chain into the model/clip pipeline, and at what
    strength."""

    name: str
    strength_model: float = 1.0
    strength_clip: float = 1.0


@dataclass
class RegionSpec:
    """One `/rp` region: a prompt that only applies inside a box of the
    image, wired through ComfyUI-ppm's `AttentionCouplePPM` (see
    `build_txt2img`). The box is fractional (0-1) relative to the image —
    `LatentToMaskBB`'s own coordinate system — so it survives a later
    `/settings` width/height change unchanged. `label` is the user-facing
    position name ("left", "top", ...) it was parsed from, kept for "🐛 Show
    Prompt" and for rebuilding the `/rp` syntax; the graph only reads the
    rest.

    `loras` are this region's own `<lora:…>` tags. `build_txt2img` ignores
    them — every region shares one model under Attention Couple, so a LoRA
    can't be applied to just one of them during sampling. They're applied
    afterwards instead, by a detailer pass over the region's character
    (`generation.apply_region_lora`).

    `mask_png`, when set, replaces the box: a painted black/white PNG
    (white = this region) at the generation's own size, see
    `regional.normalize_region_mask`. It's the bytes themselves, not a
    ComfyUI filename, so it rides `params_serde` into `pending_result` and
    the PNG metadata like every other field — "🔁 Generate Again" and a
    re-imported image still have it, whatever happened to ComfyUI's input
    folder since. A two-region mask is a few KB as a 1-bit PNG. The graph
    loads it as `region_mask_filename(mask_png)`, which
    `generation._upload_graph_inputs` puts there before submitting.
    `invert_mask` takes the unpainted part instead, so a two-region
    painting needs only one mask — the second region is the first one's
    inverse."""

    label: str
    prompt: str
    x: float
    y: float
    w: float
    h: float
    loras: list[LoraSpec] = field(default_factory=list)
    mask_png: bytes | None = None
    invert_mask: bool = False


def pose_image_filename(pose_png: bytes) -> str:
    """ComfyUI input filename for a `/pose` skeleton, named after its content
    like `region_mask_filename`, so re-uploading it per submission is an
    idempotent overwrite."""
    return f"pose-{hashlib.sha256(pose_png).hexdigest()[:16]}.png"


def region_mask_filename(mask_png: bytes) -> str:
    """ComfyUI input filename for a painted region mask, named after its
    content: both regions of a painting share one upload, and re-uploading
    the same mask for "🔁 Generate Again" just overwrites it with itself."""
    return f"region-mask-{hashlib.sha256(mask_png).hexdigest()[:16]}.png"


@dataclass
class GenerationParams:
    """Everything needed to build the base txt2img graph for one request.

    Defaults (steps/cfg/sampler/clip_skip/...) are meant to be overridden by
    a resolved ModelProfile (see profiles.py) before building — these are
    just generic fallbacks for when no profile matches.
    """

    checkpoint: str
    positive_prompt: str
    negative_prompt: str
    seed: int | None = None
    steps: int = 30
    cfg: float = 7.0
    sampler_name: str = "euler"
    scheduler: str = "normal"
    width: int = 1024
    height: int = 1024
    batch_size: int = 1
    clip_skip: int = -1
    loras: list[LoraSpec] = field(default_factory=list)
    filename_prefix: str = "comfytelegram"
    #: "checkpoint" (default) loads `checkpoint` through a single
    #: `CheckpointLoaderSimple` node. "split" instead loads `checkpoint` as
    #: a `UNETLoader` filename plus `clip_name`/`vae_name` through their own
    #: loader nodes — the architecture models like Anima ship as (see
    #: `ModelProfile.loader` for where this gets set from a profile).
    loader: Literal["checkpoint", "split"] = "checkpoint"
    #: split-loader only: `CLIPLoader`'s filename and `type` value.
    clip_name: str = ""
    clip_type: str = "stable_diffusion"
    #: split-loader: `VAELoader`'s filename, required (no baked-in VAE to
    #: fall back to). checkpoint-loader (the default): optional — when set,
    #: swaps an external `VAELoader` in for that checkpoint's own baked-in
    #: VAE output; empty (the default) keeps the baked-in one. See
    #: `ModelProfile.vae_name` for why a profile would want this (testing a
    #: checkpoint whose baked VAE is suspected degraded).
    vae_name: str = ""
    #: split-loader only: shift for a `ModelSamplingAuraFlow` node inserted
    #: after the UNET load (Anima's AuraFlow-style sampling); `None` skips
    #: that node entirely for split architectures that don't need it.
    model_sampling_shift: float | None = None
    #: `build_upscale` only: a ControlNet Tile model filename (loaded via
    #: `ControlNetLoader`) to condition the UltimateSDUpscale pass on the
    #: pre-upscale source image. `UltimateSDUpscale` itself crops this hint
    #: per tile, so it adds detail across the whole image instead of just
    #: the face/hand-detailer regions, while staying structurally faithful
    #: to the source. `None` (the default) skips the branch entirely — an
    #: architecture fact like `loader`/`clip_name` above (a tile ControlNet
    #: trained for one base model won't work on another), so it rides the
    #: same profile-to-`GenerationParams`-to-`PostProcessBaseParams` path.
    tile_controlnet: str | None = None
    #: `ControlNetApplyAdvanced`'s `strength` for `tile_controlnet` above.
    tile_controlnet_strength: float = 0.4
    #: `build_hand_detailer_drawn_mask` only, and only when
    #: `generation.post_process`'s `is_detail_prompt` is also True (i.e. an
    #: actual "✏️ Detail Prompt" call, not "🖌️ Draw Mask" — see that
    #: parameter's own docstring for why `kind` alone can't tell the two
    #: apart): whether to condition the detailer's positive/negative on
    #: `tile_controlnet` above too, the same way the upscale pass already
    #: does. Not itself an architecture fact like `tile_controlnet` — it's a
    #: tunable experiment (`ModelProfile.detail_prompt_tile_controlnet`) —
    #: but it rides the same profile-to-`GenerationParams`-to-
    #: `PostProcessBaseParams` path since there's nowhere else for a
    #: per-checkpoint toggle like this to live. `False` (the default) skips
    #: the branch entirely, same as `tile_controlnet` being unset.
    detail_prompt_tile_controlnet: bool = False
    #: `build_fix_drawn_mask` only: split-loader (Anima) architecture fact,
    #: same reasoning as `tile_controlnet` above — a `weights` filename for
    #: `ETN_control_load`/`ETN_control_apply` (`comfyui-tooling-nodes`,
    #: Acly's own node pack — the same one `krita-ai-diffusion` itself uses
    #: for this exact weight format; ComfyUI core's superficially similar
    #: `ModelPatchLoader`+`AnimaLLLiteApply` is a *different*, unrelated
    #: mechanism that happens to also list this file in its dropdown
    #: without actually being able to interpret it — do not use those for
    #: this field), applied to the model before "🩹 Fix Artifact" samples
    #: so it actually knows how to reason about a masked hole instead of
    #: running plain noise-masked img2img on a text2img UNET. `None` (the
    #: default) skips the branch entirely.
    anima_lllite_inpaint_patch: str | None = None
    #: `ETN_control_apply`'s `strength` for `anima_lllite_inpaint_patch` above.
    anima_lllite_inpaint_patch_strength: float = 1.0
    #: `build_upscale` only: overrides `UpscaleParams.denoise` for this
    #: checkpoint's "🔍 Upscale 4x" pass. Unlike `tile_controlnet` above this
    #: is a tunable generation setting rather than an architecture fact, so
    #: it comes from a profile's `defaults` block (`ProfileDefaults.
    #: upscale_denoise`) instead of riding straight off the profile. `None`
    #: (the default) leaves `UpscaleParams.denoise`'s own default in place.
    upscale_denoise: float | None = None
    #: `build_face_detailer`/`build_hand_detailer`/`build_hand_detailer_manual`/
    #: `build_hand_detailer_drawn_mask` only: overrides `FaceDetailerParams.
    #: denoise`/`HandDetailerParams.denoise`/`ManualHandDetailerParams.denoise`/
    #: `DrawnMaskHandDetailerParams.denoise` for this checkpoint's detailer
    #: passes — the drawn-mask kind only when no explicit one-shot `denoise`
    #: was supplied for that call (see `generation.post_process`'s `denoise`
    #: parameter, "✏️ Detail Prompt"'s own override, which still wins). Like
    #: `upscale_denoise` above this is a tunable generation setting rather
    #: than an architecture fact, so it comes from a profile's `defaults`
    #: block (`ProfileDefaults.detailer_denoise`) — added after Banana Splitz
    #: XXL was observed straying off-structure/artifacting even at a denoise
    #: low enough that the hard-coded per-graph defaults (0.5-0.6) should
    #: have barely touched the image at all. `None` (the default) leaves each
    #: detailer graph's own hard-coded denoise in place. Never applied to
    #: "🩹 Fix Artifact" (`"fix_drawn"`), which always uses
    #: `DrawnMaskFixParams`' own fixed denoise by design.
    detailer_denoise: float | None = None
    #: Same reasoning/scope as `detailer_denoise` above, for `cfg`/`steps`
    #: instead: the detailer-family dataclasses' `cfg`/`steps` are fixed
    #: constants mirroring `sample.json`'s own detailer node
    #: (cfg=5.0/steps=25), entirely independent of whatever `cfg`/`steps`
    #: this checkpoint's own profile actually generates at — so a checkpoint
    #: whose optimal cfg differs meaningfully from 5 (e.g. Banana Splitz
    #: XXL's own cfg=4.0) had no way to carry that into its detailer passes
    #: at all. `None` (the default, independently for each) leaves that
    #: detailer graph's own hard-coded value in place. Same
    #: `_DETAILER_TUNABLE_KINDS`/exclusions as `detailer_denoise` — never
    #: applied to `"fix_drawn"`, and for `"hand_drawn"` unconditionally
    #: (there's no per-submission one-shot override for cfg/steps the way
    #: "✏️ Detail Prompt" has for denoise).
    detailer_cfg: float | None = None
    detailer_steps: int | None = None
    #: Skips `_apply_loras` entirely for the detailer-family builders
    #: (`_build_detailer`, `build_hand_detailer_manual`,
    #: `_build_drawn_mask_detailer`, `_build_anima_fix_drawn_mask` — see
    #: `_detailer_base`) regardless of `loras` — some checkpoints (surfaced
    #: by Banana Splitz XXL) produce visibly worse detailer-pass results
    #: with *any* LoRA attached, for reasons that don't reduce to a single
    #: incompatible LoRA. `build_txt2img`/`_build_tiled_upscale` never read
    #: this field, so the base generation and upscale/homogenize passes
    #: keep applying `loras` regardless. `None`/`False` (`None` is the
    #: default) both change nothing — `None` rather than a plain `bool`
    #: default so `ProfileDefaults.model_dump(exclude_none=True)`
    #: (`resolve_generation_params`/`apply_checkpoint_switch`) leaves it out
    #: entirely when a profile doesn't set it, same as `detailer_denoise`/
    #: `detailer_cfg`/`detailer_steps` above — a plain `False` default would
    #: instead always appear in that merge and unconditionally reset any
    #: other field's own per-field `/settings` override coercion
    #: (`settings_menu._coerce_field_value`, which dumps the whole
    #: `ProfileDefaults` model for every field, not just the one being set).
    detailer_disable_lora: bool | None = None
    #: The exact text the user typed, before `resolve_generation_params`
    #: folded in the profile's `positive_prompt_prefix`/
    #: `negative_prompt_prefix` or an active character's saved prompt.
    #: Not used to build the graph (`positive_prompt`/`negative_prompt` are)
    #: — it just rides along for `handlers.py`'s "🐛 Show Prompt" to show a
    #: second, unprefixed view. Empty for pending_result rows serialized
    #: before this field existed.
    raw_positive_prompt: str = ""
    raw_negative_prompt: str = ""
    #: The artist(s) a `<ra>` tag resolved to for this request (see
    #: `artist_refs`), in pick order and as bare tag names — the weight the tag
    #: asked for is in `positive_prompt`/`negative_prompt`, the tag itself is
    #: gone from both, so without this the only way to tell would be diffing
    #: the prompt against `raw_positive_prompt`. Nothing builds the graph from
    #: it: it rides along for the "🎨 Artist" line and "🐛 Show Prompt", and
    #: through `params_serde` into `pending_result` and the PNG chunk so an
    #: archived image keeps the credit. Empty for a prompt with no `<ra>` (and
    #: for rows serialized before the field existed).
    random_artists: list[str] = field(default_factory=list)
    #: Regional prompting: each region's prompt applies only inside its own
    #: box, on top of `positive_prompt` (the global prompt, which still
    #: covers the whole image — and is already prepended to each region's
    #: `prompt`, see `resolve_generation_params`). Empty (the default) builds the plain
    #: single-prompt graph. Only `build_txt2img` reads this — post-processing
    #: passes condition on `positive_prompt` alone.
    regions: list[RegionSpec] = field(default_factory=list)
    #: `/rp` only: the mask values `AttentionCouplePPM` blends the global
    #: prompt and each region with. The node normalizes them per pixel, so
    #: inside a region the global prompt gets `base / (base + region)` of the
    #: attention. Since every region's prompt already contains the global one
    #: (see `resolve_generation_params`), the global share mostly dilutes the
    #: region's own tags: at 0.6/0.4 held items (an umbrella, a fan) went
    #: missing on an Illustrious checkpoint, at 0.1/0.9 they showed up on it
    #: and on Anima alike, with no bleeding between regions. Still a
    #: per-profile `ProfileDefaults` setting for a model that turns out to
    #: want otherwise. Must stay above 0: the node rejects any pixel with no
    #: mask weight at all, and the global mask is the only full-canvas one.
    regional_base_weight: float = 0.1
    regional_region_weight: float = 0.9
    #: Denoise of a regional LoRA pass (`generation.apply_region_lora`), the
    #: detailer pass that applies a region's own `<lora:…>` after sampling.
    #: Higher than an ordinary detail pass, since a character LoRA has to
    #: redraw the character, not touch it up. `None` means
    #: `generation.REGION_LORA_DEFAULT_DENOISE`.
    regional_lora_denoise: float | None = None
    #: `/pose`: a rendered OpenPose skeleton PNG (see `pose.py`) that
    #: `build_txt2img` conditions on through `pose_controlnet`. The bytes
    #: themselves, like `RegionSpec.mask_png`, so storage, PNG metadata and
    #: "🔁 Generate Again" all carry it; uploaded as
    #: `pose_image_filename(pose_png)` by `generation._upload_graph_inputs`.
    #: Only `build_txt2img` reads it — post-processing works from the image
    #: itself, which already has the pose.
    pose_png: bytes | None = None
    #: A pose ControlNet trained for this checkpoint's architecture
    #: (`ModelProfile.pose_controlnet`). Unset skips the branch even with a
    #: `pose_png`, same as `tile_controlnet`.
    pose_controlnet: str | None = None
    pose_controlnet_strength: float = 0.8
    #: `ControlNetApplyAdvanced`'s `end_percent` — when sampling stops
    #: following the skeleton, leaving the rest of the steps to clean up
    #: anatomy the skeleton gets wrong.
    pose_controlnet_end: float = 0.8

    def resolved_seed(self) -> int:
        """This request's seed, or a freshly-rolled random one if unset."""
        return _resolve_seed(self.seed)


def _apply_loras(
    g: PromptGraph, model_ref: NodeRef, clip_ref: NodeRef, loras: list[LoraSpec]
) -> tuple[NodeRef, NodeRef]:
    """Chain zero or more `LoraLoader` nodes onto `model_ref`/`clip_ref`, in
    list order. Returns the refs unchanged if `loras` is empty."""
    for lora in loras:
        node_id = g.add(
            "LoraLoader",
            {
                "model": list(model_ref),
                "clip": list(clip_ref),
                "lora_name": lora.name,
                "strength_model": lora.strength_model,
                "strength_clip": lora.strength_clip,
            },
            title=f"LoRA: {lora.name}",
        )
        model_ref = (node_id, 0)
        clip_ref = (node_id, 1)
    return model_ref, clip_ref


def _detailer_base(base: PostProcessBaseParams) -> PostProcessBaseParams:
    """`base` with `loras` stripped when `detailer_disable_lora` is set —
    called by every detailer-family builder (`_build_detailer`,
    `build_hand_detailer_manual`, `_build_drawn_mask_detailer`,
    `_build_anima_fix_drawn_mask`) right before `_build_model_clip_vae`, so
    a checkpoint whose detailer pass dislikes LoRAs (see
    `PostProcessBaseParams.detailer_disable_lora`) gets a plain, LoRA-free
    model/clip pipeline for that pass alone — `build_txt2img`/
    `_build_tiled_upscale` never call this, so the base generation and
    upscale/homogenize passes are unaffected. A no-op (`base` unchanged,
    same object) whenever the flag is unset."""
    if base.detailer_disable_lora and base.loras:
        return replace(base, loras=[])
    return base


def build_txt2img(params: GenerationParams) -> tuple[dict[str, Any], str]:
    """Build the base generation graph. Returns (prompt_dict, save_image_node_id)."""
    g = PromptGraph()

    model_ref, clip_ref, vae_ref, positive, negative = _build_model_clip_vae(g, params)

    latent = g.add(
        "EmptyLatentImage",
        {"width": params.width, "height": params.height, "batch_size": params.batch_size},
        title="Empty Latent",
    )

    if params.regions:
        model_ref = _apply_attention_couple(g, params, model_ref, clip_ref, positive, latent)

    positive_ref: NodeRef = (positive, 0)
    negative_ref: NodeRef = (negative, 0)
    if params.pose_png is not None and params.pose_controlnet:
        positive_ref, negative_ref = _apply_pose_controlnet(g, params, positive_ref, negative_ref)

    sampler = g.add(
        "KSampler",
        {
            "model": list(model_ref),
            "positive": list(positive_ref),
            "negative": list(negative_ref),
            "latent_image": [latent, 0],
            "seed": params.resolved_seed(),
            "steps": params.steps,
            "cfg": params.cfg,
            "sampler_name": params.sampler_name,
            "scheduler": params.scheduler,
            "denoise": 1.0,
        },
        title="KSampler",
    )

    decode = g.add("VAEDecode", {"samples": [sampler, 0], "vae": list(vae_ref)}, title="VAE Decode")

    save = g.add(
        "SaveImage",
        {"images": [decode, 0], "filename_prefix": params.filename_prefix},
        title="Save Image",
    )

    return g.as_prompt(), save


def _apply_pose_controlnet(
    g: PromptGraph, params: GenerationParams, positive: NodeRef, negative: NodeRef
) -> tuple[NodeRef, NodeRef]:
    """Condition the sampler's positive/negative on the `/pose` skeleton.
    With `/rp` regions, `AttentionCouplePPM`'s `base_cond` keeps the plain
    global prompt — the node only reads its conditioning tensors — and the
    ControlNet sits on the sampler's own conditioning; verified live that
    each region's character then lands on its own skeleton."""
    assert params.pose_png is not None and params.pose_controlnet
    pose_image = g.add(
        "LoadImage", {"image": pose_image_filename(params.pose_png)}, title="Load Pose"
    )
    controlnet = g.add(
        "ControlNetLoader", {"control_net_name": params.pose_controlnet}, title="Pose ControlNet"
    )
    apply = g.add(
        "ControlNetApplyAdvanced",
        {
            "positive": list(positive),
            "negative": list(negative),
            "control_net": [controlnet, 0],
            "image": [pose_image, 0],
            "strength": params.pose_controlnet_strength,
            "start_percent": 0.0,
            "end_percent": params.pose_controlnet_end,
        },
        title="Apply Pose ControlNet",
    )
    return (apply, 0), (apply, 1)


def _apply_attention_couple(
    g: PromptGraph,
    params: GenerationParams,
    model_ref: NodeRef,
    clip_ref: NodeRef,
    positive: str,
    latent: str,
) -> NodeRef:
    """Patch `model_ref` with ComfyUI-ppm's `AttentionCouplePPM` so each of
    `params.regions` only steers its own box. The global prompt (`positive`)
    is the node's `base_cond`, masked over the whole image — the node raises
    if any pixel has no mask weight at all, so that full-canvas base mask is
    load-bearing, not just a style choice. The sampler's own positive input
    stays the global prompt. `cond_N`/`mask_N` are inputs the node's
    frontend JS adds on demand: `/object_info` doesn't list them, but the
    API accepts them and the node reads them out of its kwargs. Box masks
    come from ppm's own `LatentToMaskBB`, which reads the target size off
    the latent itself.

    The node `torch.stack`s every mask, so a painted one (`RegionSpec.mask_png`)
    has to come out at exactly that size too — the latent's, times 8. It's
    multiplied onto a `SolidMask` of that size holding the region weight,
    which both scales its 0/1 values to the weight and, since
    `MaskComposite` clips its source to the destination, makes a
    wrong-sized PNG come out cropped (or, where it falls short, left at the
    full weight) rather than crash the stack. Resizing it to fit is the
    caller's job."""

    def box_mask(x: float, y: float, w: float, h: float, value: float, title: str) -> str:
        return g.add(
            "LatentToMaskBB",
            {"latent": [latent, 0], "x": x, "y": y, "w": w, "h": h, "value": value},
            title=title,
        )

    def painted_mask(region: RegionSpec, value: float, title: str) -> str:
        mask_ref: NodeRef = (
            g.add(
                "LoadImageMask",
                {"image": region_mask_filename(region.mask_png), "channel": "red"},
                title=title,
            ),
            0,
        )
        if region.invert_mask:
            mask_ref = (
                g.add("InvertMask", {"mask": list(mask_ref)}, title=f"{title} (inverted)"),
                0,
            )
        weight = g.add(
            "SolidMask",
            {"value": value, "width": params.width // 8 * 8, "height": params.height // 8 * 8},
            title=f"{title}: weight",
        )
        return g.add(
            "MaskComposite",
            {
                "destination": [weight, 0],
                "source": list(mask_ref),
                "x": 0,
                "y": 0,
                "operation": "multiply",
            },
            title=f"{title}: weighted",
        )

    couple_inputs: dict[str, Any] = {
        "model": list(model_ref),
        "base_cond": [positive, 0],
        "base_mask": [box_mask(0.0, 0.0, 1.0, 1.0, params.regional_base_weight, "Mask: global"), 0],
    }
    for index, region in enumerate(params.regions, start=1):
        cond = g.add(
            "CLIPTextEncode",
            {"clip": list(clip_ref), "text": region.prompt},
            title=f"Prompt Region: {region.label}",
        )
        if region.mask_png:
            mask = painted_mask(region, params.regional_region_weight, f"Mask: {region.label}")
        else:
            mask = box_mask(
                region.x,
                region.y,
                region.w,
                region.h,
                params.regional_region_weight,
                f"Mask: {region.label}",
            )
        couple_inputs[f"cond_{index}"] = [cond, 0]
        couple_inputs[f"mask_{index}"] = [mask, 0]

    couple = g.add("AttentionCouplePPM", couple_inputs, title="Attention Couple")
    return (couple, 0)


@dataclass
class PostProcessBaseParams:
    """Model/prompt context carried over from the original generation.

    Post-processing stages (upscale, face-detail) run as their own,
    freshly-submitted graph seeded from the previously saved image (see
    `LoadImage` usage below) rather than being chained onto the original
    KSampler run — that keeps them decoupled from batch/seed reproduction
    details and lets the user pick any single image out of a batch.
    They still need the same checkpoint/LoRAs/prompt/clip-skip as the
    original request to refine consistently, so the caller should retain
    the originating `GenerationParams` and pass its relevant fields here.
    """

    checkpoint: str
    positive_prompt: str
    negative_prompt: str
    loras: list[LoraSpec] = field(default_factory=list)
    clip_skip: int = -1
    loader: Literal["checkpoint", "split"] = "checkpoint"
    clip_name: str = ""
    clip_type: str = "stable_diffusion"
    vae_name: str = ""
    model_sampling_shift: float | None = None
    tile_controlnet: str | None = None
    tile_controlnet_strength: float = 0.4
    detail_prompt_tile_controlnet: bool = False
    anima_lllite_inpaint_patch: str | None = None
    anima_lllite_inpaint_patch_strength: float = 1.0
    upscale_denoise: float | None = None
    detailer_denoise: float | None = None
    detailer_cfg: float | None = None
    detailer_steps: int | None = None
    detailer_disable_lora: bool | None = None

    @property
    def uses_anima_inpaint_pipeline(self) -> bool:
        """True when `build_fix_drawn_mask` routes to the hand-built
        `_build_anima_fix_drawn_mask` pipeline instead of the generic
        `_build_drawn_mask_detailer` fallback — the one condition that
        decides it, named here so `generation.py`'s `post_process` can
        branch on the same thing without re-deriving it inline."""
        return self.loader == "split" and bool(self.anima_lllite_inpaint_patch)


def _build_model_clip_vae(
    g: PromptGraph, base: GenerationParams | PostProcessBaseParams
) -> tuple[NodeRef, NodeRef, NodeRef, str, str]:
    """Shared checkpoint+LoRA+clip-skip+prompt wiring, used by `build_txt2img`
    and both post-processing graph builders below — `GenerationParams` and
    `PostProcessBaseParams` both carry the fields this needs.

    `base.loader == "checkpoint"` (the default) loads everything through one
    `CheckpointLoaderSimple` node — `base.vae_name`, if set, swaps in an
    external `VAELoader` in place of that checkpoint's own baked-in VAE
    output (model/clip still come from the checkpoint either way); empty
    (the default) keeps using the baked-in one exactly as before. `"split"`
    instead loads `base.checkpoint` as a `UNETLoader` filename plus
    `base.clip_name`/`base.vae_name` through their own loader nodes (here
    `vae_name` is load-bearing, not optional — a split architecture ships no
    baked-in VAE to fall back to), then wraps the model in a
    `ModelSamplingAuraFlow` node if `base.model_sampling_shift` is set — the
    shape Anima-family models need (see `ModelProfile.loader`'s docstring
    for why).

    Returns (model_ref, clip_ref, vae_ref, positive_node_id, negative_node_id).
    """
    if base.loader == "split":
        unet = g.add(
            "UNETLoader",
            {"unet_name": base.checkpoint, "weight_dtype": "default"},
            title="UNET",
        )
        model_ref: NodeRef = (unet, 0)
        clip = g.add(
            "CLIPLoader",
            {"clip_name": base.clip_name, "type": base.clip_type, "device": "default"},
            title="Text Encoder",
        )
        clip_ref: NodeRef = (clip, 0)
        vae = g.add("VAELoader", {"vae_name": base.vae_name}, title="VAE")
        vae_ref: NodeRef = (vae, 0)
    else:
        ckpt = g.add("CheckpointLoaderSimple", {"ckpt_name": base.checkpoint}, title="Checkpoint")
        model_ref = (ckpt, 0)
        clip_ref = (ckpt, 1)
        if base.vae_name:
            vae = g.add("VAELoader", {"vae_name": base.vae_name}, title="VAE Override")
            vae_ref = (vae, 0)
        else:
            vae_ref = (ckpt, 2)

    model_ref, clip_ref = _apply_loras(g, model_ref, clip_ref, base.loras)

    if base.clip_skip != -1:
        clip_skip_node = g.add(
            "CLIPSetLastLayer",
            {"clip": list(clip_ref), "stop_at_clip_layer": base.clip_skip},
            title="Clip Skip",
        )
        clip_ref = (clip_skip_node, 0)

    if base.loader == "split" and base.model_sampling_shift is not None:
        sampling_node = g.add(
            "ModelSamplingAuraFlow",
            {"model": list(model_ref), "shift": base.model_sampling_shift},
            title="Model Sampling (AuraFlow)",
        )
        model_ref = (sampling_node, 0)

    positive = g.add(
        "CLIPTextEncode",
        {"clip": list(clip_ref), "text": base.positive_prompt},
        title="Prompt Positive",
    )
    negative = g.add(
        "CLIPTextEncode",
        {"clip": list(clip_ref), "text": base.negative_prompt},
        title="Prompt Negative",
    )
    return model_ref, clip_ref, vae_ref, positive, negative


@dataclass
class UpscaleParams:
    """Defaults mirror sample.json node 585 (UltimateSDUpscale, enabled branch)."""

    upscale_model: str = "RealESRGAN_x4.pth"
    upscale_by: float = 4.0
    steps: int = 30
    cfg: float = 5.0
    sampler_name: str = "euler_ancestral"
    scheduler: str = "normal"
    denoise: float = 0.2
    seed: int | None = None
    tile_width: int = 2048
    tile_height: int = 2048
    mask_blur: int = 16
    tile_padding: int = 32
    tiled_decode: bool = True
    filename_prefix: str = "comfytelegram_upscaled"


@dataclass
class TiledRefineParams:
    """Same UltimateSDUpscale tiled-img2img shape as `UpscaleParams` (see
    `_build_tiled_upscale`), but `upscale_by` is fixed at 1.0: resolution
    stays unchanged. Backs "🧵 Homogenize" — for smoothing over the visibly
    different regions Face/Hand Detail passes leave behind (each patch has
    its own denoise/seed and only sees its own crop), by re-running the
    *whole* image through one consistent tiled pass instead of patching
    regions independently. Smaller default tile size than `UpscaleParams`
    too — at 1x, a 2048px tile would cover most or all of a typical
    1024-2048px generation, leaving nothing to actually tile across — and a
    lower default `denoise`, since the goal is blending existing content,
    not adding new detail the way the 4x upscale pass does."""

    upscale_model: str = "RealESRGAN_x4.pth"
    upscale_by: float = 1.0
    steps: int = 20
    cfg: float = 5.0
    sampler_name: str = "euler_ancestral"
    scheduler: str = "normal"
    denoise: float = 0.15
    seed: int | None = None
    tile_width: int = 768
    tile_height: int = 768
    mask_blur: int = 16
    tile_padding: int = 32
    tiled_decode: bool = True
    filename_prefix: str = "comfytelegram_homogenized"


def build_upscale(
    source_filename: str,
    base: PostProcessBaseParams,
    params: UpscaleParams,
) -> tuple[dict[str, Any], str]:
    """Build the 4x UltimateSDUpscale post-processing graph. Returns
    (prompt_dict, save_image_node_id). `source_filename` must already exist
    in ComfyUI's `input` directory (upload it first via
    `ComfyClient.upload_image`). See `_build_tiled_upscale` for the shared
    graph shape behind this and `build_tiled_refine`."""
    return _build_tiled_upscale(source_filename, base, params)


def build_tiled_refine(
    source_filename: str,
    base: PostProcessBaseParams,
    params: TiledRefineParams,
) -> tuple[dict[str, Any], str]:
    """Build the "🧵 Homogenize" post-processing graph — the same
    UltimateSDUpscale tiled-img2img pass as `build_upscale`, just run at
    `params.upscale_by=1.0` (see `TiledRefineParams`) so the output stays
    the same resolution as the source. See `_build_tiled_upscale`."""
    return _build_tiled_upscale(source_filename, base, params)


def _apply_tile_controlnet(
    g: PromptGraph,
    base: PostProcessBaseParams,
    source_image_ref: NodeRef,
    vae_ref: NodeRef,
    positive_ref: NodeRef,
    negative_ref: NodeRef,
) -> tuple[list[Any], list[Any]]:
    # link-shaped (`[node_id, output_index]`) rather than `NodeRef`
    # tuples: the result goes straight into later nodes' `inputs`, which
    # every other wiring site spells as a list
    """Apply the profile's tile ControlNet (see `PostProcessBaseParams
    .tile_controlnet`) to `positive_ref`/`negative_ref`, conditioned on
    `source_image_ref` — the upscale pass (`_build_tiled_upscale`) and the
    drawn-mask detailer (`_build_drawn_mask_detailer`) wire this up
    node-for-node identically, so it lives here once. A no-op returning
    the refs untouched when `base.tile_controlnet` isn't set; callers with
    an extra gate (the detailer's `enable_tile_controlnet`) check it
    themselves before calling."""
    if not base.tile_controlnet:
        return list(positive_ref), list(negative_ref)
    cn_loader = g.add(
        "ControlNetLoader", {"control_net_name": base.tile_controlnet}, title="ControlNet Tile"
    )
    cn_apply = g.add(
        "ControlNetApplyAdvanced",
        {
            "positive": list(positive_ref),
            "negative": list(negative_ref),
            "control_net": [cn_loader, 0],
            "image": [source_image_ref, 0],
            "vae": list(vae_ref),
            "strength": base.tile_controlnet_strength,
            "start_percent": 0.0,
            "end_percent": 1.0,
        },
        title="Apply ControlNet Tile",
    )
    return [cn_apply, 0], [cn_apply, 1]


def _build_tiled_upscale(
    source_filename: str,
    base: PostProcessBaseParams,
    params: UpscaleParams | TiledRefineParams,
) -> tuple[dict[str, Any], str]:
    """Shared graph shape behind `build_upscale` and `build_tiled_refine` —
    an UltimateSDUpscale tiled img2img pass over the whole image, differing
    only in `params.upscale_by` (4x vs. 1x) and the rest of `params`'s
    tunables (see `TiledRefineParams`). Returns (prompt_dict,
    save_image_node_id). `source_filename` must already exist in ComfyUI's
    `input` directory (upload it first via `ComfyClient.upload_image`)."""
    g = PromptGraph()

    load = g.add("LoadImage", {"image": source_filename}, title="Source Image")
    model_ref, _clip_ref, vae_ref, positive, negative = _build_model_clip_vae(g, base)
    upscale_model = g.add(
        "UpscaleModelLoader", {"model_name": params.upscale_model}, title="Upscale Model"
    )

    positive_ref, negative_ref = _apply_tile_controlnet(
        g, base, load, vae_ref, (positive, 0), (negative, 0)
    )

    upscale = g.add(
        "UltimateSDUpscale",
        {
            "image": [load, 0],
            "model": list(model_ref),
            "positive": positive_ref,
            "negative": negative_ref,
            "vae": list(vae_ref),
            "upscale_model": [upscale_model, 0],
            "upscale_by": params.upscale_by,
            "seed": _resolve_seed(params.seed),
            "steps": params.steps,
            "cfg": params.cfg,
            "sampler_name": params.sampler_name,
            "scheduler": params.scheduler,
            "denoise": params.denoise,
            "mode_type": "Linear",
            "tile_width": params.tile_width,
            "tile_height": params.tile_height,
            "mask_blur": params.mask_blur,
            "tile_padding": params.tile_padding,
            "seam_fix_mode": "None",
            "seam_fix_denoise": 1.0,
            "seam_fix_width": 64,
            "seam_fix_mask_blur": 8,
            "seam_fix_padding": 16,
            "force_uniform_tiles": True,
            "tiled_decode": params.tiled_decode,
            "batch_size": 1,
        },
        title="Ultimate SD Upscale",
    )

    save = g.add(
        "SaveImage",
        {"images": [upscale, 0], "filename_prefix": params.filename_prefix},
        title="Save Image",
    )
    return g.as_prompt(), save


@dataclass
class FaceDetailerParams:
    """Defaults mirror sample.json node 590 (FaceDetailer, enabled post-upscale pass)."""

    bbox_model: str = "bbox/FacesV1.pt"
    sam_model: str = "sam_vit_b_01ec64.pth"
    guide_size: int = 512
    max_size: int = 1024
    steps: int = 25
    cfg: float = 5.0
    sampler_name: str = "euler_ancestral"
    scheduler: str = "normal"
    denoise: float = 0.6
    feather: int = 10
    bbox_threshold: float = 0.5
    bbox_dilation: int = 20
    bbox_crop_factor: float = 3.0
    seed: int | None = None
    filename_prefix: str = "comfytelegram_face"


@dataclass
class HandDetailerParams:
    """Same shape as `FaceDetailerParams`; defaults tuned for hands instead
    of faces — a hand-trained bbox model, and a higher denoise since extra-
    or missing-finger deformities need more correction latitude than face
    blemishes do, plus a wider crop factor since a hand's bounding box is
    usually smaller relative to the frame than a face's."""

    bbox_model: str = "bbox/hand_yolov8s.pt"
    sam_model: str = "sam_vit_b_01ec64.pth"
    guide_size: int = 512
    max_size: int = 1024
    steps: int = 25
    cfg: float = 5.0
    sampler_name: str = "euler_ancestral"
    scheduler: str = "normal"
    denoise: float = 0.5
    feather: int = 10
    bbox_threshold: float = 0.5
    bbox_dilation: int = 20
    bbox_crop_factor: float = 3.5
    seed: int | None = None
    filename_prefix: str = "comfytelegram_hand"


def _build_detailer(
    source_filename: str,
    base: PostProcessBaseParams,
    params: FaceDetailerParams | HandDetailerParams,
    *,
    label: str,
) -> tuple[dict[str, Any], str, str]:
    """Shared graph shape behind `build_face_detailer` and
    `build_hand_detailer` — Impact Pack's `FaceDetailer` node is really a
    generic detect-crop-inpaint-composite node despite the name, so hand-
    detailing is the same graph with a hand-trained `bbox_detector` model
    swapped in (see `HandDetailerParams`). `label` ("Face"/"Hand") only
    affects node titles shown in the ComfyUI UI, not graph behavior.
    Returns (prompt_dict, save_image_node_id, detection_preview_node_id).
    `source_filename` must already exist in ComfyUI's `input` directory
    (upload it first via `ComfyClient.upload_image`).

    The detailer's `mask` output (index 3) is the accumulated detection
    mask over the whole image — separate from the main composited `image`
    output (index 0), which the node always emits regardless of whether it
    actually detected anything (a silent no-op pass-through of the source
    when it didn't). Converting that mask to an image (`MaskToImage`) and
    routing it to its own `PreviewImage` gives `post_process()` a direct,
    ComfyUI-native "did this detect anything at all" signal — completely
    black means nothing was detected — instead of trying to infer it by
    diffing the final output's pixels against the source, which doesn't
    work reliably since ComfyUI's own float32 image round-trip (uint8 ->
    tensor -> uint8) can shift pixel values by a level or two even on a
    true pass-through. `PreviewImage` rather than `SaveImage` here on
    purpose — `/history`+`/view` only expose a node's output at all for an
    "output node" like either of these, but `PreviewImage` writes to
    ComfyUI's ephemeral `temp` folder instead of the permanent `output`
    one, so this internal detection check doesn't leave a stray extra file
    behind per face/hand post-process the way a second `SaveImage` would."""
    g = PromptGraph()

    load = g.add("LoadImage", {"image": source_filename}, title="Source Image")
    model_ref, clip_ref, vae_ref, positive, negative = _build_model_clip_vae(
        g, _detailer_base(base)
    )
    bbox_detector = g.add(
        "UltralyticsDetectorProvider",
        {"model_name": params.bbox_model},
        title=f"{label} Detector",
    )
    sam_model = g.add(
        "SAMLoader", {"model_name": params.sam_model, "device_mode": "AUTO"}, title="SAM Model"
    )

    detailer = g.add(
        "FaceDetailer",
        {
            "image": [load, 0],
            "model": list(model_ref),
            "clip": list(clip_ref),
            "vae": list(vae_ref),
            "positive": [positive, 0],
            "negative": [negative, 0],
            "bbox_detector": [bbox_detector, 0],
            "sam_model_opt": [sam_model, 0],
            "guide_size": params.guide_size,
            "guide_size_for": True,
            "max_size": params.max_size,
            "seed": _resolve_seed(params.seed),
            "steps": params.steps,
            "cfg": params.cfg,
            "sampler_name": params.sampler_name,
            "scheduler": params.scheduler,
            "denoise": params.denoise,
            "feather": params.feather,
            "noise_mask": True,
            "force_inpaint": True,
            "bbox_threshold": params.bbox_threshold,
            "bbox_dilation": params.bbox_dilation,
            "bbox_crop_factor": params.bbox_crop_factor,
            "sam_detection_hint": "center-1",
            "sam_dilation": 0,
            "sam_threshold": 0.93,
            "sam_bbox_expansion": 0,
            "sam_mask_hint_threshold": 0.7,
            "sam_mask_hint_use_negative": "False",
            "drop_size": 10,
            "wildcard": "",
            "cycle": 1,
            "inpaint_model": False,
            "noise_mask_feather": 20,
            # Tiled from the start: with force_inpaint a crop bigger than
            # guide_size is sampled at native size, and on an upscaled
            # image a full VAE decode can run out of memory: ComfyUI then tries,
            # fails, frees memory and retries tiled anyway.
            "tiled_encode": True,
            "tiled_decode": True,
        },
        title=f"{label} Detailer",
    )

    save = g.add(
        "SaveImage",
        {"images": [detailer, 0], "filename_prefix": params.filename_prefix},
        title="Save Image",
    )
    mask_image = g.add("MaskToImage", {"mask": [detailer, 3]}, title=f"{label} Detection Mask")
    detection_preview = g.add(
        "PreviewImage",
        {"images": [mask_image, 0]},
        title=f"{label} Detection Check (internal — not a result image)",
    )
    return g.as_prompt(), save, detection_preview


def build_face_detailer(
    source_filename: str,
    base: PostProcessBaseParams,
    params: FaceDetailerParams,
) -> tuple[dict[str, Any], str, str]:
    """Build the Impact Pack FaceDetailer post-processing graph, targeting
    faces. See `_build_detailer` for the shared graph shape."""
    return _build_detailer(source_filename, base, params, label="Face")


def build_hand_detailer(
    source_filename: str,
    base: PostProcessBaseParams,
    params: HandDetailerParams,
) -> tuple[dict[str, Any], str, str]:
    """Build the same Impact Pack detailer graph as `build_face_detailer`,
    but with a hand-trained bbox model — see `_build_detailer` and
    `HandDetailerParams`."""
    return _build_detailer(source_filename, base, params, label="Hand")


@dataclass
class ManualHandDetailerParams:
    """Same tunables as `HandDetailerParams` minus everything specific to
    YOLO/SAM auto-detection — used when the user taps a point instead of
    relying on the bbox detector (see `build_hand_detailer_manual`, backing
    "✋ Tap to mark")."""

    guide_size: int = 512
    max_size: int = 1024
    steps: int = 25
    cfg: float = 5.0
    sampler_name: str = "euler_ancestral"
    scheduler: str = "normal"
    denoise: float = 0.5
    feather: int = 10
    seed: int | None = None
    filename_prefix: str = "comfytelegram_hand"
    #: Side length of the manually-marked mask, as a fraction of the
    #: image's shorter edge — centered on the tapped point.
    box_size_frac: float = 0.35
    #: How far around the marked box `MaskToSEGS` widens the crop for
    #: guide-size resizing — same role as `HandDetailerParams.bbox_crop_factor`.
    crop_factor: float = 3.0


def _add_segs_detailer(
    g: PromptGraph,
    *,
    image_ref: NodeRef,
    mask_ref: NodeRef,
    model_ref: NodeRef,
    clip_ref: NodeRef,
    vae_ref: NodeRef,
    positive: NodeRef,
    negative: NodeRef,
    params: Any,
    seed: int,
    crop_factor: float,
    denoise: float,
    segs_title: str,
    detailer_title: str,
) -> str:
    """`MaskToSEGS` -> `DetailerForEach` — the region-inpaint pair shared by
    `build_hand_detailer_manual` and `_build_drawn_mask_detailer`: turn a
    ready-made mask into a `SEGS` region (Impact Pack's `MaskToSEGS`) and
    hand it to `DetailerForEach`, the modular sibling of `FaceDetailer`/
    `_build_detailer` that inpaints a given `SEGS` directly instead of
    running its own bbox detection. No detection-check `PreviewImage` node
    is added here, unlike `_build_detailer` — a manually placed or
    hand-drawn mask is never empty. `seed`/`crop_factor`/`denoise` are taken
    explicitly rather than read off `params` since the drawn-mask
    content-aware-fill path needs that same seed on an earlier node too.
    `positive`/`negative` are full `NodeRef`s rather than bare node ids —
    ordinarily both are a `CLIPTextEncode` node's own output 0, but
    `_build_drawn_mask_detailer`'s tile-ControlNet branch needs to instead
    point these at a `ControlNetApplyAdvanced` node's two *different*
    conditioning outputs (0 for positive, 1 for negative), which a bare
    "always output 0" node id couldn't express. Returns the
    `DetailerForEach` node id."""
    segs = g.add(
        "MaskToSEGS",
        {
            "mask": list(mask_ref),
            "combined": False,
            "crop_factor": crop_factor,
            "bbox_fill": False,
            "drop_size": 10,
            "contour_fill": False,
        },
        title=segs_title,
    )
    return g.add(
        "DetailerForEach",
        {
            "image": list(image_ref),
            "segs": [segs, 0],
            "model": list(model_ref),
            "clip": list(clip_ref),
            "vae": list(vae_ref),
            "positive": list(positive),
            "negative": list(negative),
            "guide_size": params.guide_size,
            "guide_size_for": True,
            "max_size": params.max_size,
            "seed": seed,
            "steps": params.steps,
            "cfg": params.cfg,
            "sampler_name": params.sampler_name,
            "scheduler": params.scheduler,
            "denoise": denoise,
            "feather": params.feather,
            "noise_mask": True,
            "force_inpaint": True,
            "wildcard": "",
            "cycle": 1,
            "inpaint_model": False,
            "noise_mask_feather": 20,
            # See `_build_detailer`'s FaceDetailer for why tiled.
            "tiled_encode": True,
            "tiled_decode": True,
        },
        title=detailer_title,
    )


def build_hand_detailer_manual(
    source_filename: str,
    base: PostProcessBaseParams,
    params: ManualHandDetailerParams,
    point_frac: tuple[float, float],
    image_size: tuple[int, int],
) -> tuple[dict[str, Any], str]:
    """Build a hand-detail graph that skips YOLO/SAM detection entirely and
    instead inpaints a small rectangular mask centered on a user-tapped
    point — for when the auto-detector in `build_hand_detailer` can't find
    the hand at all (see `handlers.py`'s "✋ Tap to mark" flow).

    `point_frac` is the tap location as (x_fraction, y_fraction) of the
    image; `image_size` is that image's actual (width, height) in pixels —
    the caller resolves both since ComfyUI's `SolidMask` needs concrete
    pixel dimensions, not a dynamic size derived from the loaded image.

    The mask itself is built from core nodes only (`SolidMask` +
    `MaskComposite`, "add" a small filled square onto an all-zero canvas at
    the clamped tap offset), then handed to Impact Pack's `MaskToSEGS` to
    become a `SEGS` region and `DetailerForEach` — the modular sibling of
    `FaceDetailer`/`_build_detailer`'s node that inpaints a given `SEGS`
    directly instead of running its own bbox detection. No detection-mask
    preview node is needed here (unlike `_build_detailer`) since a manually
    placed mask is never empty, so this returns just
    (prompt_dict, save_image_node_id), matching `build_upscale`'s shape.
    `source_filename` must already exist in ComfyUI's `input` directory
    (upload it first via `ComfyClient.upload_image`)."""
    g = PromptGraph()

    load = g.add("LoadImage", {"image": source_filename}, title="Source Image")
    model_ref, clip_ref, vae_ref, positive, negative = _build_model_clip_vae(
        g, _detailer_base(base)
    )

    width, height = image_size
    box_size = max(1, int(min(width, height) * params.box_size_frac))
    x_center = point_frac[0] * width
    y_center = point_frac[1] * height
    box_x = int(min(max(x_center - box_size / 2, 0), width - box_size))
    box_y = int(min(max(y_center - box_size / 2, 0), height - box_size))

    base_mask = g.add(
        "SolidMask", {"value": 0.0, "width": width, "height": height}, title="Blank Mask"
    )
    patch_mask = g.add(
        "SolidMask", {"value": 1.0, "width": box_size, "height": box_size}, title="Marked Patch"
    )
    marked_mask = g.add(
        "MaskComposite",
        {
            "destination": [base_mask, 0],
            "source": [patch_mask, 0],
            "x": box_x,
            "y": box_y,
            "operation": "add",
        },
        title="Marked Region",
    )
    detailer = _add_segs_detailer(
        g,
        image_ref=(load, 0),
        mask_ref=(marked_mask, 0),
        model_ref=model_ref,
        clip_ref=clip_ref,
        vae_ref=vae_ref,
        positive=(positive, 0),
        negative=(negative, 0),
        params=params,
        seed=_resolve_seed(params.seed),
        crop_factor=params.crop_factor,
        denoise=params.denoise,
        segs_title="Marked Region SEGS",
        detailer_title="Hand Detailer (manual)",
    )

    save = g.add(
        "SaveImage",
        {"images": [detailer, 0], "filename_prefix": params.filename_prefix},
        title="Save Image",
    )
    return g.as_prompt(), save


@dataclass
class DrawnMaskHandDetailerParams:
    """Same tunables as `ManualHandDetailerParams` minus the tapped-point/box
    geometry — there's no box to size or center here, since the mask comes
    from a freehand drawing instead (see `build_hand_detailer_drawn_mask`,
    backing the Telegram WebApp mask editor)."""

    guide_size: int = 512
    max_size: int = 1024
    steps: int = 25
    cfg: float = 5.0
    sampler_name: str = "euler_ancestral"
    scheduler: str = "normal"
    denoise: float = 0.5
    feather: int = 10
    seed: int | None = None
    filename_prefix: str = "comfytelegram_hand"
    #: Same role as `ManualHandDetailerParams.crop_factor`.
    crop_factor: float = 3.0


@dataclass
class DrawnMaskFixParams:
    """Same shape as `DrawnMaskHandDetailerParams`, for the general-purpose
    "🩹 Fix Artifact" drawn-mask flow (`build_fix_drawn_mask`) instead of a
    hand specifically — see `_build_drawn_mask_detailer`. A higher default
    `denoise` than the hand variant: touching up a hand only needs to
    correct finger shape/count within content that's already roughly right,
    while removing an arbitrary unwanted artifact (a stray object, a
    watermark, a background glitch) needs the model free to replace the
    masked region's content much more substantially. A wider `crop_factor`
    too, so the detailer's guide crop pulls in more surrounding context to
    blend the replacement against — useful for a lot more than the small,
    already-hand-shaped region a hand crop needs. `steps`/`cfg`/`scheduler`
    match a real `krita-ai-diffusion` "remove object" job's own values,
    captured from this server's `/history` for an actual krita-submitted
    job — see `_build_anima_fix_drawn_mask`."""

    guide_size: int = 512
    max_size: int = 1024
    steps: int = 30
    cfg: float = 4.0
    sampler_name: str = "euler_ancestral"
    scheduler: str = "normal"
    denoise: float = 0.75
    feather: int = 10
    seed: int | None = None
    filename_prefix: str = "comfytelegram_fix"
    crop_factor: float = 4.0
    #: A dedicated (non-diffusion) content-aware fill model — MAT, trained on
    #: Places2 for exactly this "erase and continue the background" task —
    #: run over the masked region *before* the diffusion pass, the same
    #: `krita-ai-diffusion`'s "remove object" mode does via its
    #: `ComfyUI-Inpaint-Nodes` custom pack. Structurally replaces the masked
    #: pixels with plausible background texture up front, so the diffusion
    #: pass that follows has nothing left describing the old object's shape
    #: to preserve/embellish — without it, `DetailerForEach` was denoising
    #: from the *original* pixels under an (empty) text prompt alone, which
    #: often reconstructed a cleaner-looking version of the very thing being
    #: masked out instead of erasing it.
    fill_model: str = "MAT_Places512_G_fp16.safetensors"
    #: `_build_anima_fix_drawn_mask` only — defaults mirror a real krita
    #: job's own values exactly (captured from /history, not guessed), for a
    #: mask with a ~350px bounding-box diagonal. `generation.post_process`
    #: overrides `mask_grow`/`mask_blur`/`blend` per call instead of using
    #: these defaults directly — see `_native_fix_mask_params` — since
    #: krita computes them from each job's own drawn-mask size rather than
    #: using one fixed value for every mask; these three stay as the
    #: fallback for direct callers (tests, `scripts/smoke_test*.py`) that
    #: build a graph without going through that sizing step. The drawn mask
    #: is grown+blurred (`INPAINT_ExpandMask`) then stabilized
    #: (`INPAINT_StabilizeMask`) into the "main" mask used for the ControlNet
    #: condition, the sampler's noise mask, and the post-sample color-match
    #: exclusion — a raw, unprocessed mask left a visible seam at its edges.
    mask_grow: int = 25
    mask_blur: int = 42
    mask_stabilize_epsilon: float = 0.01
    #: A *separate*, much lighter grow (no blur) of the raw mask, used only
    #: for the content-aware fill step — krita keeps this one tight so MAT
    #: doesn't get asked to erase more than necessary.
    fill_mask_grow: int = 4
    #: `_build_anima_fix_drawn_mask` only — krita's `workflow.py` never
    #: reuses the grow+blur+stabilize "denoise" mask (this dataclass's
    #: `mask_grow`/`mask_blur`, feeding the ControlNet condition/noise mask/
    #: color-match exclusion) for its *final* compositing step. It builds a
    #: second, separate mask instead (`denoise_to_compositing_mask` in
    #: krita's `workflow.py`, confirmed against the same captured job as the
    #: rest of this dataclass): `ThresholdMask(grow_mask, 0.0)` re-binarizes
    #: away the wide diffusion-time blur, then `INPAINT_ShrinkMask(shrink=
    #: blend//2, blur=blend)` re-shrinks and re-blurs it with its own,
    #: narrower falloff — built from the grow+blur mask *before*
    #: `INPAINT_StabilizeMask`, not after. A first version of this pipeline
    #: skipped that and pasted the final result back through the stabilized
    #: denoise mask directly, which still carried the full `mask_blur`
    #: falloff into the composite — a soft, wide halo at the edit boundary
    #: instead of krita's tighter, purpose-built blend edge.
    blend: int = 25
    #: `_build_anima_fix_drawn_mask` only — the longest side (in px) the
    #: *entire* source image is downscaled to before sampling, matching
    #: krita's own `scale_to_initial`/`ScaledExtent` (its working resolution
    #: is decoupled from the canvas's native one; ours wasn't, and a first
    #: version of this pipeline sampled a raw, un-cropped 4096x4096 source
    #: directly, which was clocked running full 30-step diffusion over it).
    #: `generation._fix_drawn_geometry` computes the actual `(work_w,
    #: work_h)` from this and the *context crop* (not the whole image — see
    #: `context_scale`), preserving aspect ratio and never upscaling past
    #: the source's own resolution. 1024 rather than something larger
    #: because that's the pixel budget krita caps an inpaint pass at
    #: (`CheckpointResolution.compute(..., inpaint=True)` yields a
    #: 1024x1024 maximum), and because with `context_scale` deciding the
    #: field of view it's the *ratio* of region to frame that matters here,
    #: not the frame's absolute size. An *earlier* version of
    #: this fix cropped to a region around the mask instead of downscaling
    #: the whole image — cheaper, but wrong: it throws away the surrounding
    #: scene context the model otherwise uses to infer "this is fabric,
    #: keep it fabric" for the masked hole. Confirmed on a real removal
    #: case pulled from this server's `/history`: cropped to a small region
    #: around the mask, the diffusion pass painted a literal window showing
    #: background *through* the hoodie; sampling the whole (downscaled)
    #: image instead, same mask, same seed, it didn't.
    work_max_size: int = 1024
    #: How much larger than the region being repaired pass 1's field of view
    #: is. The whole point of `FixDrawnGeometry.context_crop` — see its
    #: docstring for the measurement that set this. krita's canvas in a
    #: captured "remove object" job was ~1560px around a 768px region, so
    #: 2.0 puts this bot's first pass at the same region-to-frame ratio
    #: krita's runs at (~49%) instead of the ~16% it had when it downscaled
    #: the whole 4096x4096 frame. Larger values give the model more
    #: surrounding scene to continue from but spend the pass's fixed
    #: resolution budget on pixels further from the repair.
    context_scale: float = 2.0
    #: `_build_anima_fix_drawn_mask` only — the model `ImageUpscaleWithModel`
    #: uses to bring the color-matched, working-resolution result back up
    #: toward the source's own resolution, before the final exact-size
    #: `ImageScale`. Same default as `UpscaleParams`/`TiledRefineParams`'s
    #: own 4x pass. Plugging a plain Lanczos `ImageScale` straight from
    #: `work_max_size` (e.g. 1280) up to a large source (e.g. 4096, a
    #: >3x stretch) produced visibly soft/blocky results wherever the
    #: composited patch met native-resolution surrounding pixels — Lanczos
    #: only interpolates existing pixels, it doesn't synthesize the texture
    #: detail a trained upscale model does, and 4096px sources (already
    #: 4x-upscaled once) make that gap between "diffused-then-interpolated"
    #: and "native" pixels obvious.
    result_upscale_model: str = "RealESRGAN_x4.pth"
    #: `_build_anima_fix_drawn_mask`'s hi-res second pass (see
    #: `generation._fix_drawn_geometry` for when it runs at all, and
    #: this module's `_build_anima_refine_pass`): the denoise that pass
    #: samples the upscaled crop at.
    #:
    #: This is krita's `strength`, and it is *not* a `BasicScheduler`
    #: denoise — the two are not interchangeable and conflating them is
    #: what made an earlier version of this pass hallucinate. krita builds
    #: a full `steps`-long schedule at denoise 1.0 and then throws away the
    #: front of it (`SplitSigmas(step=round(steps * (1 - strength)))`,
    #: taking `low_sigmas`), so strength 0.4 over 30 steps means "start at
    #: sigma 18 of 30 and run the remaining 12". Asking `BasicScheduler`
    #: for `denoise=0.65` instead builds a *longer* schedule and keeps more
    #: of its noisy end — verified against a real removal on this server,
    #: that started at sigma 10 of 30 rather than 18, and the pass stopped
    #: refining the storefront behind the erased subject and invented a
    #: flat red panel and a picture frame in its place. See
    #: `_build_anima_refine_pass` for the `SplitSigmas` wiring that
    #: reproduces krita's schedule exactly.
    refine_denoise: float = 0.4
    #: The upscale model this pass's starting image is built with. krita
    #: uses its *quality* upscaler here (`UpscalerName.default`) rather
    #: than the fast one, and on this install that resolved to this file —
    #: taken from the same captured job as the rest of this pass, not
    #: `result_upscale_model`'s RealESRGAN, which is tuned for photos.
    refine_upscale_model: str = "4x_NMKD-Superscale-SP_178000_G.pth"
    #: Longest side (px) the refine crop is sampled at. Unlike
    #: `work_max_size` this bounds a *crop* around the mask rather than the
    #: whole frame, so it can afford to be larger — the crop is typically a
    #: fraction of the source's own area. Caps cost on a mask drawn across
    #: most of a very large image, where the crop approaches the full frame.
    refine_max_size: int = 1536
    #: How much larger than pass 1's own crop this pass is allowed to
    #: sample. krita never asks its refine pass for a big jump: in a
    #: captured 4096x4096 removal it went from a 504x536 crop of the
    #: initial pass to 768x816, a 1.52x step, and left the rest of the way
    #: to canvas resolution to a plain resize (`scale_to_target`). Going
    #: straight to the crop's full native size instead is a ~3.2x jump on a
    #: 4096 source, which is more than a 12-step pass at
    #: `refine_denoise` can rebuild — it comes back soft, and turning the
    #: strength up to compensate makes it invent content instead. Capping
    #: the jump keeps the pass in the regime krita actually uses it in.
    refine_max_upscale: float = 2.0


#: Impact Subpack's COCO-trained person segmenter. Used only as a
#: *foreground* mask for regional LoRA passes (`build_person_masks`): it
#: merges characters who touch into one person, so it can't separate them —
#: the region's box does that (see `generation.region_lora_mask`).
PERSON_SEGM_MODEL = "segm/person_yolov8m-seg.pt"


def build_person_masks(source_filename: str) -> tuple[dict[str, Any], str]:
    """A detection-only graph: every person `PERSON_SEGM_MODEL` finds in the
    image, as one full-image-sized white-on-black mask image each, on the
    returned `PreviewImage` node (no `SaveImage` — nothing here is a
    result). An image with nobody in it yields a single all-black mask,
    since `ImpactSEGSToMaskList` substitutes an empty one for an empty
    list."""
    g = PromptGraph()
    load = g.add("LoadImage", {"image": source_filename}, title="Source Image")
    detector = g.add(
        "UltralyticsDetectorProvider", {"model_name": PERSON_SEGM_MODEL}, title="Person Detector"
    )
    segs = g.add(
        "SegmDetectorSEGS",
        {
            "segm_detector": [detector, 1],
            "image": [load, 0],
            "threshold": 0.4,
            "dilation": 0,
            "crop_factor": 1.0,
            "drop_size": 10,
            "labels": "all",
        },
        title="Detect People",
    )
    masks = g.add("ImpactSEGSToMaskList", {"segs": [segs, 0]})
    images = g.add("MaskToImage", {"mask": [masks, 0]})
    preview = g.add("PreviewImage", {"images": [images, 0]}, title="Person Masks")
    return g.as_prompt(), preview


#: The BiRefNet weights file the core `LoadBackgroundRemovalModel` node
#: expects, in ComfyUI's `models/background_removal/` — a manually staged
#: model like WD14/SAM (download page: huggingface.co/Comfy-Org/BiRefNet).
#: Without it the node's model combo is empty and the graph fails at queue
#: time with ComfyUI's own validation error, which `generation` surfaces to
#: the chat as-is.
BG_REMOVAL_MODEL = "birefnet.safetensors"


def build_bg_removal(
    source_filename: str,
    *,
    bg_model: str = BG_REMOVAL_MODEL,
    filename_prefix: str = "comfytelegram_cutout",
) -> tuple[dict[str, Any], str]:
    """BiRefNet background removal: cut the subject out of the image and
    save it as a transparent RGBA PNG — the "✂️ Remove BG" button, and the
    first half of the sticker workflow (the second being
    `build_sticker_outline`).

    All core nodes (ComfyUI >= 0.43 ships `RemoveBackground`/
    `LoadBackgroundRemovalModel`; no custom node pack needed), wired like
    ComfyUI's official "Remove Background (BiRefNet)" template including
    its `InvertMask` before `JoinImageWithAlpha`: `JoinImageWithAlpha`'s
    alpha input follows the LoadImage-MASK-output polarity (white =
    transparent), while `RemoveBackground` outputs the *foreground* mask
    (white = subject) — skipping that invert erases the subject and keeps
    the background."""
    g = PromptGraph()
    load = g.add("LoadImage", {"image": source_filename}, title="Source Image")
    bg_model_node = g.add(
        "LoadBackgroundRemovalModel", {"bg_removal_name": bg_model}, title="BiRefNet"
    )
    subject_mask = g.add(
        "RemoveBackground",
        {"bg_removal_model": [bg_model_node, 0], "image": [load, 0]},
        title="Subject Mask",
    )
    alpha = g.add("InvertMask", {"mask": [subject_mask, 0]}, title="Cutout Alpha")
    rgba = g.add(
        "JoinImageWithAlpha",
        {"image": [load, 0], "alpha": [alpha, 0]},
        title="Transparent Cutout",
    )
    save = g.add(
        "SaveImage", {"images": [rgba, 0], "filename_prefix": filename_prefix}, title="Save Cutout"
    )
    return g.as_prompt(), save


def sticker_outline_opening(outline_px: int) -> tuple[int, int]:
    """`(sigma, kernel_size)` of the small disk opening `build_sticker_outline`
    applies to the grown silhouette — kept as its own function because
    `generation._outline_padding` needs the same numbers: that opening's level
    sets sit ~1σ off the edge they work on, so the canvas has to reach a little
    past the grown edge (`kernel_size // 2`) for the finished border not to end
    flush with the canvas boundary. Shared rather than duplicated so the two
    cannot drift apart."""
    sigma = max(2, min(6, round(outline_px / 8)))
    return sigma, min(100, 3 * sigma | 1)


def build_sticker_outline(
    source_filename: str,
    outline_px: int,
    *,
    filename_prefix: str = "comfytelegram_sticker",
) -> tuple[dict[str, Any], str]:
    """A white die-cut outline grown around an already-transparent subject,
    saved again as a transparent RGBA PNG — the "⭕ Outline" button, the
    second half of the sticker workflow.

    No segmentation model here: the subject mask comes from the source
    PNG's own alpha, straight off `LoadImage`'s MASK output (index 1) —
    `LoadImage` splits an RGBA file at load time into an RGB IMAGE tensor
    and that alpha MASK, so there is no 4-channel `IMAGE` anywhere for a
    `SplitImageWithAlpha` to consume. (Wiring `SplitImageWithAlpha` after
    `LoadImage` is a classic trap: it sees the 3-channel tensor, reports
    "fully opaque", and the outline ends up whiting out the whole canvas.)
    That MASK follows the LoadImage polarity (white = transparent), hence
    the `InvertMask`: the growth and `ImageCompositeMasked` (white = show
    source) want the foreground mask. `JoinImageWithAlpha`'s alpha input
    wants the transparent polarity back, hence the second invert on the
    grown mask — same convention dance as `build_bg_removal`. Runs on the
    output of "✂️ Remove BG" or any other transparent PNG —
    `postprocess_callback` checks for alpha before offering it.

    `outline_px` is the white border's width in source-image pixels
    (`GrowMask`'s `expand`); the handlers scale it off the image's
    shorter side and cap it for cost. `generation.add_sticker_outline`
    uploads the source with a transparent margin on the edges where this
    graph would otherwise clip and none on the edges where it wouldn't:
    `GrowMask` cannot grow past the canvas, so a subject touching an image
    edge (a portrait cropped at the bottom) needs room there, while an edge
    already holding `outline_px` plus the opening's safety band needs nothing
    — padding all four sides unconditionally just grows the canvas by dead
    transparent border. See `generation._outline_padding`.

    Shape: Photoshop's outer glow at 100% spread — a hard threshold on
    the alpha first (the border traces the subject's crisp 50%-alpha
    contour, not BiRefNet's soft fringe), plain `GrowMask` dilation
    (tight, exact width), and hard binary thresholds throughout (zero
    partial-alpha pixels). The one concession: a *small disk opening*
    (erode→dilate, radius σ_o ≈ an eighth of the border) blunts needle
    tips and rounds the sharpest corners only — opening can only remove
    area, so concave bays are never bridged, and straight edges and
    obtuse corners lose at most ~1.5σ_o px. Never blur+rethreshold on
    top of a finished growth (that's a morphological closing and bridges
    bays); the opening here is erode-then-dilate, blur strictly before
    each threshold. That opening is then unioned back with the crisp
    subject (`MaskComposite` "add"): it can only remove, and on a thin
    border its 2px floor erases anything narrower than that — a hair
    strand or a claw would come back transparent, so the removal has to
    be confined to the border. The subject is composited through the
    *un-thresholded* soft mask, so hair/fur edges keep their softness
    even though the border behind them is hard-edged."""
    g = PromptGraph()
    load = g.add("LoadImage", {"image": source_filename}, title="Source Image")
    subject_mask = g.add("InvertMask", {"mask": [load, 1]}, title="Subject Mask")
    crisp_subject = g.add(
        "ThresholdMask", {"mask": [subject_mask, 0], "value": 0.5}, title="Crisp Subject Edge"
    )
    # Growth itself is plain `GrowMask` — diamond kernel, hugs the
    # contour at exactly `outline_px`, and that tightness is the look.
    outline_mask = g.add(
        "GrowMask",
        {"mask": [crisp_subject, 0], "expand": outline_px, "tapered_corners": True},
        title="Outline Silhouette",
    )
    # The one concession at extreme points: a *small disk opening*
    # (erode→dilate by radius σ_o) shaves needle tips and rounds the
    # sharpest corners and nothing else. Morphological opening can only
    # remove area, so concave bays are never bridged, and straight
    # edges/obtuse corners lose at most ~1.5σ_o px. Disk-shaped because
    # every mask-dilation *node* here (`GrowMask`, `Mask Dilate Region`,
    # `ImpactDilateMask`) is a cross kernel — a diamond opening would
    # leave diamond-capped tips untouched; the `Morphology` node (real
    # morphology) errors out on this ComfyUI. So the opening is done the
    # gaussian way, calibrated against this ComfyUI: blur σ + threshold
    # 0.84 erodes by ~σ, blur σ + threshold 0.16 dilates by ~σ (the
    # level set sits ~0.99σ off the edge). σ_o ≈ an eighth of the border
    # (2..6px): a 20° spike loses ~5σ_o of tip, a 90° corner ~1.5σ_o px.
    # Blur strictly before each threshold; both thresholds binary, so
    # the outline edge stays a hard die-cut.
    sigma_o, kernel = sticker_outline_opening(outline_px)
    softened = g.add(
        "ImpactGaussianBlurMask",
        {"mask": [outline_mask, 0], "kernel_size": kernel, "sigma": float(sigma_o)},
        title="Soften for Opening",
    )
    eroded = g.add("ThresholdMask", {"mask": [softened, 0], "value": 0.84}, title="Erode (Disk σ)")
    softened = g.add(
        "ImpactGaussianBlurMask",
        {"mask": [eroded, 0], "kernel_size": kernel, "sigma": float(sigma_o)},
        title="Regrow after Opening",
    )
    outline_mask = g.add(
        "ThresholdMask", {"mask": [softened, 0], "value": 0.16}, title="Regrow Level (Hard Edge)"
    )
    # An opening only ever *removes* — and on a thin border it can remove
    # from the subject itself, not just the border: σ_o never drops below
    # 2px, so a 3px hair strand or a claw thinner than 2σ_o is erased
    # outright and the re-dilation can't bring it back (the subject would
    # come back transparent there). Union with the crisp subject, so the
    # opening shapes the border only and never cuts the artwork.
    # `MaskComposite` "add" is a clamped sum = union for binary masks.
    # Side effect worth knowing: where the subject is thinner than 2σ_o the
    # *border* really is gone (the union restores the subject, not the ring
    # around it), so a whisker keeps its pixels but has no white hugging its
    # tip — the right look for a die-cut, and the answer if someone reports
    # "the outline skips the whiskers".
    outline_mask = g.add(
        "MaskComposite",
        {
            "destination": [outline_mask, 0],
            "source": [crisp_subject, 0],
            "x": 0,
            "y": 0,
            "operation": "add",
        },
        title="Keep the Subject Whole",
    )
    white = g.add("MaskToImage", {"mask": [outline_mask, 0]}, title="White Outline")
    composited = g.add(
        "ImageCompositeMasked",
        {
            "destination": [white, 0],
            "source": [load, 0],
            "x": 0,
            "y": 0,
            "resize_source": False,
            "mask": [subject_mask, 0],
        },
        title="Subject on Outline",
    )
    alpha = g.add("InvertMask", {"mask": [outline_mask, 0]}, title="Sticker Alpha")
    rgba = g.add(
        "JoinImageWithAlpha",
        {"image": [composited, 0], "alpha": [alpha, 0]},
        title="Transparent Cutout",
    )
    save = g.add(
        "SaveImage", {"images": [rgba, 0], "filename_prefix": filename_prefix}, title="Save Sticker"
    )
    return g.as_prompt(), save


def build_hand_detailer_drawn_mask(
    source_filename: str,
    mask_filename: str,
    base: PostProcessBaseParams,
    params: DrawnMaskHandDetailerParams,
    *,
    enable_tile_controlnet: bool = False,
) -> tuple[dict[str, Any], str]:
    """Build a hand-detail graph from a mask the user drew freehand (the
    Telegram WebApp mask editor), instead of YOLO/SAM detection
    (`build_hand_detailer`) or a fixed box around a tapped point
    (`build_hand_detailer_manual`). See `_build_drawn_mask_detailer` for the
    shared graph shape behind this and `build_fix_drawn_mask`.

    `enable_tile_controlnet` is exposed here, and *only* here — not on
    `build_fix_drawn_mask`, even though both funnel into the same
    `_build_drawn_mask_detailer` — because it's "✏️ Detail Prompt"'s own
    experiment (`ModelProfile.detail_prompt_tile_controlnet`), never
    "🩹 Fix Artifact"'s. This function alone can't tell "✏️ Detail Prompt"
    apart from a plain "🖌️ Draw Mask" call, though (both are
    `post_process(kind="hand_drawn")`, differing only in whether a caller
    happened to also supply a one-shot prompt override, which a blank
    "✏️ Detail Prompt" submission wouldn't either) — see
    `generation.post_process`'s `is_detail_prompt` parameter, which is what
    actually decides the value this gets called with."""
    return _build_drawn_mask_detailer(
        source_filename,
        mask_filename,
        base,
        params,
        label="Hand",
        enable_tile_controlnet=enable_tile_controlnet,
    )


def build_fix_drawn_mask(
    source_filename: str,
    mask_filename: str,
    base: PostProcessBaseParams,
    params: DrawnMaskFixParams,
    *,
    image_size: tuple[int, int],
    work_size: tuple[int, int],
    context_crop: tuple[int, int, int, int] | None = None,
    refine_region: tuple[tuple[int, int, int, int], tuple[int, int]] | None = None,
) -> tuple[dict[str, Any], str]:
    """Build a general-purpose "🩹 Fix Artifact" graph from a freehand-drawn
    mask. `image_size` is the real source image's own (width, height);
    `work_size` (computed by `generation.post_process` from `image_size` and
    `DrawnMaskFixParams.work_max_size`, preserving aspect ratio) is the
    resolution `_build_anima_fix_drawn_mask` actually downscales the *whole*
    source image to before sampling, upscaling back to `image_size` before
    the final composite. Both ignored by the `_build_drawn_mask_detailer`
    fallback below, which does its own cropping via `MaskToSEGS`'s
    `crop_factor` instead of a resize.

    When `base` is a split-loader (Anima) checkpoint with
    `anima_lllite_inpaint_patch` set, delegates to
    `_build_anima_fix_drawn_mask` — a hand-built pipeline that closely
    mirrors `krita-ai-diffusion`'s own real graph for this exact task
    (captured from this server's `/history` for an actual krita job, not
    inferred), since Impact Pack's `DetailerForEach` turned out to diverge
    from it in ways that mattered for quality: no "background scenery"
    positive-prompt hint, no mask grow/stabilize, no post-sample color
    match to correct drift between the refined patch and its surroundings,
    and — the one that mattered most — sampling a small crop around the
    mask instead of the whole (downscaled) scene, which starved the model
    of the surrounding context it needs to know what to continue.

    `refine_region` (`generation._fix_drawn_geometry`, Anima path only)
    turns on the hi-res second pass — `((x, y, w, h), (refine_w, refine_h))`,
    the region around the mask to re-diffuse in `image_size`'s own pixel
    space plus the resolution to do it at. `None` skips that pass entirely.

    Otherwise (no inpainting-aware path for this checkpoint at all) falls
    back to the same graph shape as `build_hand_detailer_drawn_mask` plus a
    `DrawnMaskFixParams.fill_model` content-aware fill pass — see
    `_build_drawn_mask_detailer`'s `content_aware_fill`."""
    if base.uses_anima_inpaint_pipeline:
        return _build_anima_fix_drawn_mask(
            source_filename,
            mask_filename,
            base,
            params,
            image_size,
            work_size,
            context_crop,
            refine_region,
        )
    return _build_drawn_mask_detailer(
        source_filename, mask_filename, base, params, label="Fix", content_aware_fill=True
    )


def _build_anima_fix_drawn_mask(
    source_filename: str,
    mask_filename: str,
    base: PostProcessBaseParams,
    params: DrawnMaskFixParams,
    image_size: tuple[int, int],
    work_size: tuple[int, int],
    context_crop: tuple[int, int, int, int] | None = None,
    refine_region: tuple[tuple[int, int, int, int], tuple[int, int]] | None = None,
) -> tuple[dict[str, Any], str]:
    """ "🩹 Fix Artifact" for a split-loader (Anima) checkpoint with
    `anima_lllite_inpaint_patch` set — a hand-built pipeline instead of
    `DetailerForEach`, because krita-ai-diffusion's own real graph for this
    exact task (pulled from this server's `/history` for an actual job
    krita submitted, side by side with this bot's own attempt on the same
    source image and mask) turned out not to use `DetailerForEach`/
    `MaskToSEGS` at all, and does several things this bot's
    `DetailerForEach`-based attempt didn't:

    - Its positive prompt was never blank — `base.positive_prompt` is
      expected to already carry `<profile prefix>, background scenery`
      (see `generation._fix_artifact_override_base`) rather than "".
    - The drawn mask is grown, blurred, and stabilized
      (`INPAINT_ExpandMask` → `INPAINT_StabilizeMask`) into a "main" mask
      used for the ControlNet condition, the sampler's noise mask, and the
      post-sample color-match exclusion — not the raw mask directly.
    - A second, separately (lightly) grown mask feeds just the
      content-aware fill step.
    - `ETN_control_apply`'s `image` is the *raw* source, not the
      content-aware-filled one — an earlier attempt fed it the filled image
      on the theory that the raw one would leak the removed object's pixels
      into the ControlNet's structural conditioning; krita's own real graph
      feeds it the raw source, so the `anima-lllite-inpainting-v2.safetensors`
      weights' own metadata must already handle that internally — matched
      here now that there's a verified reference to check against.
    - `INPAINT_ColorMatch` runs on the decoded result before compositing,
      matched against the content-aware-filled image and excluding the
      main mask — corrects color/exposure drift between the freshly
      sampled patch and its surroundings that `DetailerForEach` never did,
      which was showing up as a visibly mismatched, muddy patch.
    - The final composite is masked through a *second*, separately built
      mask (`DrawnMaskFixParams.blend`), not the same grow+blur+stabilize
      mask used for the noise mask/ControlNet condition/color-match
      exclusion above — krita's `denoise_to_compositing_mask` never reuses
      that one either. Reusing it here instead left a soft, wide halo at
      the edit boundary from the wider blur diffusion-time masking wants.
    - It samples over the *whole* image, not a small crop around the mask.
      This turned out to be the one that mattered most: an earlier version
      of this function cropped to a region around the mask instead (cheaper
      than a full-image resize, and DetailerForEach's own crop_factor
      approach was the obvious template to reach for) — confirmed wrong on
      a real removal case pulled from this server's own `/history`: cropped
      to a small region, the diffusion pass painted a literal window
      showing background *through* a hoodie the mask sat inside of, no
      matter the seed, checkpoint, or prompt wording tried. Same mask, same
      seed, sampling the *whole* (downscaled) image instead, it didn't —
      the surrounding scene apparently gives the model the context it
      needs to know "this is fabric, keep it fabric" for the masked hole,
      context a tight crop had thrown away. Matches krita's own real
      behavior: it samples its entire working canvas too, which it can
      afford because that working resolution is decoupled from the source
      image's native one (`ScaledExtent`/`scale_to_initial` in its
      `workflow.py`) — this bot has no such decoupling built in elsewhere,
      so `work_size` (computed by `generation.post_process` from the real
      source image's dimensions and `DrawnMaskFixParams.work_max_size`,
      preserving aspect ratio and never upscaling past the source's own
      resolution) downscales the *whole* image to a sane working resolution
      here instead, the same role krita's own scaling plays — a genuine
      resize, not a crop, so no scene context is lost. (A first version of
      this function had no resize *or* crop at all, and was clocked running
      a full 30-step pass over a raw, un-cropped 4096x4096 source — also
      wrong, just for runtime instead of quality.)

    - When `refine_region` is given, everything above is only *pass 1*: a
      second sampler pass then re-diffuses a crop around the mask at a
      higher resolution (`_build_anima_refine_pass`). krita does the same
      whenever its initial resolution came out below the desired one
      (`workflow.inpaint`'s `refinement_scaling` branch), which for any
      source large enough to hit `work_max_size` is always — so the
      single-pass version of this function was only ever faithful to
      krita's *small-canvas* case, and on a 4096x4096 source produced
      exactly the "looks like it was generated small and scaled up" result
      that it was. See `generation._fix_drawn_geometry`.

    krita's own graph ends by handing a small patch + mask back to its
    Krita-side client, which pastes it onto the canvas layer itself — this
    bot has no such client, so this graph instead scales the color-matched
    result and the main mask back up to the source's own resolution and
    composites onto the *original* full-resolution source with
    `ImageCompositeMasked`, guaranteeing pixels outside the mask stay
    identical to the source regardless of any drift introduced by
    downscaling and re-upscaling.

    Still not guaranteed to cleanly erase — this weight file behaves like a
    general "fill this hole with something plausible" model rather than a
    specialized "erase to background" one — but this is now a faithful
    match to what krita-ai-diffusion itself actually submits, not a
    from-scratch approximation."""
    g = PromptGraph()
    work_w, work_h = work_size
    full_w, full_h = image_size
    if context_crop is None:
        context_crop = (0, 0, full_w, full_h)
    ctx_x, ctx_y, ctx_w, ctx_h = context_crop
    is_full_frame = context_crop == (0, 0, full_w, full_h)

    load = g.add("LoadImage", {"image": source_filename}, title="Source Image")
    raw_mask_full = g.add(
        "LoadImageMask", {"image": mask_filename, "channel": "red"}, title="Drawn Mask"
    )
    # Pass 1 runs on a region around the mark, not the whole frame — see
    # `generation.FixDrawnGeometry`. The image and the mask are cropped to
    # the same region before being scaled down together, so everything
    # downstream of here works in one consistent "context" space.
    context_ref: NodeRef = (load, 0)
    if not is_full_frame:
        context_ref = (
            g.add(
                "ImageCrop",
                {
                    "image": [load, 0],
                    "x": ctx_x,
                    "y": ctx_y,
                    "width": ctx_w,
                    "height": ctx_h,
                },
                title="Crop Source To Context Region",
            ),
            0,
        )
    load_small = g.add(
        "ImageScale",
        {
            "image": list(context_ref),
            "width": work_w,
            "height": work_h,
            "upscale_method": "lanczos",
            "crop": "disabled",
        },
        title="Downscale Context To Working Resolution",
    )
    raw_mask_full_img_uncropped = g.add(
        "MaskToImage", {"mask": [raw_mask_full, 0]}, title="Drawn Mask As Image"
    )
    raw_mask_full_img = raw_mask_full_img_uncropped
    if not is_full_frame:
        raw_mask_full_img = g.add(
            "ImageCrop",
            {
                "image": [raw_mask_full_img_uncropped, 0],
                "x": ctx_x,
                "y": ctx_y,
                "width": ctx_w,
                "height": ctx_h,
            },
            title="Crop Drawn Mask To Context Region",
        )
    raw_mask_small_img = g.add(
        "ImageScale",
        {
            "image": [raw_mask_full_img, 0],
            "width": work_w,
            "height": work_h,
            "upscale_method": "bilinear",
            "crop": "disabled",
        },
        title="Downscale Mask To Working Resolution",
    )
    raw_mask = g.add(
        "ImageToMask", {"image": [raw_mask_small_img, 0], "channel": "red"}, title="Drawn Mask"
    )

    # `model_sampling_shift=None` regardless of what `base`'s own profile
    # sets it to — the captured krita job this whole function replicates has
    # no `ModelSamplingAuraFlow` node at all, and krita's own
    # `load_checkpoint_with_lora` (its `workflow.py`) never applies one for
    # Anima in *any* workflow, inpaint or otherwise; it's specific to this
    # bot's own `build_txt2img`/`build_upscale`. Passing it through
    # unchanged here silently diverged from the graph shape this function
    # exists to match.
    model_ref, _clip_ref, vae_ref, positive, negative = _build_model_clip_vae(
        g, replace(_detailer_base(base), model_sampling_shift=None)
    )
    diff_diffusion = g.add(
        "DifferentialDiffusion", {"model": list(model_ref)}, title="Differential Diffusion"
    )
    model_ref = (diff_diffusion, 0)

    grown_mask = g.add(
        "INPAINT_ExpandMask",
        {
            "mask": [raw_mask, 0],
            "grow": params.mask_grow,
            "blur": params.mask_blur,
            "blur_type": "linear",
        },
        title="Grow + Blur Mask",
    )
    main_mask = g.add(
        "INPAINT_StabilizeMask",
        {"mask": [grown_mask, 0], "epsilon": params.mask_stabilize_epsilon},
        title="Stabilize Mask",
    )
    fill_mask = g.add(
        "INPAINT_ExpandMask",
        {"mask": [raw_mask, 0], "grow": params.fill_mask_grow, "blur": 0, "blur_type": "gaussian"},
        title="Fill Mask",
    )

    fill_model = g.add(
        "INPAINT_LoadInpaintModel",
        {"model_name": params.fill_model},
        title="Content-Aware Fill Model",
    )
    seed = _resolve_seed(params.seed)
    prefilled = g.add(
        "INPAINT_InpaintWithModel",
        {
            "inpaint_model": [fill_model, 0],
            "image": [load_small, 0],
            "mask": [fill_mask, 0],
            "seed": seed,
        },
        title="Content-Aware Fill",
    )

    control_load = g.add(
        "ETN_control_load",
        {"model": list(model_ref), "weights": base.anima_lllite_inpaint_patch},
        title="Load Anima Inpaint ControlNet (LLLite)",
    )
    patched_model = g.add(
        "ETN_control_apply",
        {
            "model": [control_load, 0],
            "control_net": [control_load, 1],
            "image": [load_small, 0],
            "strength": base.anima_lllite_inpaint_patch_strength,
            "start_percent": 0.0,
            "end_percent": 1.0,
            "mask": [main_mask, 0],
        },
        title="Apply Anima Inpaint ControlNet (LLLite)",
    )

    latent = g.add(
        "VAEEncode", {"vae": list(vae_ref), "pixels": [prefilled, 0]}, title="VAE Encode"
    )
    masked_latent = g.add(
        "SetLatentNoiseMask",
        {"samples": [latent, 0], "mask": [main_mask, 0]},
        title="Set Latent Noise Mask",
    )

    guider = g.add(
        "CFGGuider",
        {
            "model": [patched_model, 0],
            "positive": [positive, 0],
            "negative": [negative, 0],
            "cfg": params.cfg,
        },
        title="CFG Guider",
    )
    scheduler = g.add(
        "BasicScheduler",
        {
            "model": [patched_model, 0],
            "scheduler": params.scheduler,
            "steps": params.steps,
            "denoise": 1.0,
        },
        title="Scheduler",
    )
    noise = g.add("RandomNoise", {"noise_seed": seed}, title="Random Noise")
    sampler_select = g.add("KSamplerSelect", {"sampler_name": params.sampler_name}, title="Sampler")
    sampled = g.add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise, 0],
            "guider": [guider, 0],
            "sampler": [sampler_select, 0],
            "sigmas": [scheduler, 0],
            "latent_image": [masked_latent, 0],
        },
        title="Sample",
    )
    decoded = g.add(
        "VAEDecode", {"vae": list(vae_ref), "samples": [sampled, 1]}, title="VAE Decode"
    )

    color_matched = g.add(
        "INPAINT_ColorMatch",
        {
            "target": [decoded, 0],
            "reference": [prefilled, 0],
            "exclude_mask": [main_mask, 0],
            "strength": 1.0,
        },
        title="Color Match",
    )

    # The *compositing* mask is its own thing, not a reuse of `main_mask` —
    # krita's `denoise_to_compositing_mask` rebuilds it from the grow+blur
    # mask *before* stabilization: threshold away the wide diffusion-time
    # blur, then re-shrink/re-blur with a separate, narrower falloff (see
    # `DrawnMaskFixParams.blend`). Pasting through the stabilized `main_mask`
    # directly instead left a soft, wide halo at the edit boundary.
    compositing_mask_thresholded = g.add(
        "ThresholdMask", {"mask": [grown_mask, 0], "value": 0.0}, title="Threshold Mask"
    )
    compositing_mask: NodeRef = (
        g.add(
            "INPAINT_ShrinkMask",
            {
                "mask": [compositing_mask_thresholded, 0],
                "shrink": params.blend // 2,
                "blur": params.blend,
                "blur_type": "gaussian",
            },
            title="Shrink Mask For Compositing",
        ),
        0,
    )

    if refine_region is None:
        # Single pass: scale the whole working-resolution result, and the
        # mask it's composited through, back up to the source's own
        # resolution. A trained upscale model first (same one
        # `build_upscale`'s 4x pass uses), then an exact-size Lanczos resize
        # — a bare Lanczos stretch straight from `work_size` looked visibly
        # soft/blocky next to native-resolution surrounding pixels (see
        # `DrawnMaskFixParams.result_upscale_model`). Explicit width/height
        # (not ImageCompositeMasked's own resize_source) so the mask is
        # guaranteed to match the source's resolution too, not just the
        # image.
        upscale_model = g.add(
            "UpscaleModelLoader",
            {"model_name": params.result_upscale_model},
            title="Result Upscale Model",
        )
        result_model_upscaled = g.add(
            "ImageUpscaleWithModel",
            {"upscale_model": [upscale_model, 0], "image": [color_matched, 0]},
            title="Model-Upscale Result",
        )
        result_ref: NodeRef = (
            g.add(
                "ImageScale",
                {
                    "image": [result_model_upscaled, 0],
                    "width": ctx_w,
                    "height": ctx_h,
                    "upscale_method": "lanczos",
                    "crop": "disabled",
                },
                title="Resize Result To Context Resolution",
            ),
            0,
        )
        # Pass 1 only ever saw `context_crop`, so that's what gets pasted
        # back, at its own offset in the source.
        paste_x, paste_y = ctx_x, ctx_y
        mask_w, mask_h = ctx_w, ctx_h
    else:
        full_crop, refine_size = refine_region
        # `full_crop` is in the source's space; pass 1 works in the context
        # crop's space, so shift before scaling.
        work_crop = _scale_crop(
            (full_crop[0] - ctx_x, full_crop[1] - ctx_y, full_crop[2], full_crop[3]),
            (ctx_w, ctx_h),
            work_size,
        )
        result_ref = _build_anima_refine_pass(
            g,
            base,
            params,
            pass1_result=(color_matched, 0),
            prefilled=(prefilled, 0),
            source_image=(load, 0),
            main_mask=(main_mask, 0),
            control_load=control_load,
            vae_ref=vae_ref,
            positive=positive,
            negative=negative,
            sampler_select=sampler_select,
            seed=seed,
            work_crop=work_crop,
            full_crop=full_crop,
            refine_size=refine_size,
        )
        # Only the crop gets pasted back, so the compositing mask is cropped
        # to match — in working space, where it was built — and then scaled
        # to the crop's own full-resolution size.
        compositing_mask = (
            g.add(
                "CropMask",
                {
                    "mask": list(compositing_mask),
                    "x": work_crop[0],
                    "y": work_crop[1],
                    "width": work_crop[2],
                    "height": work_crop[3],
                },
                title="Crop Compositing Mask To Refine Region",
            ),
            0,
        )
        paste_x, paste_y, mask_w, mask_h = full_crop

    compositing_mask_img = g.add(
        "MaskToImage", {"mask": list(compositing_mask)}, title="Compositing Mask As Image"
    )
    compositing_mask_full_img = g.add(
        "ImageScale",
        {
            "image": [compositing_mask_img, 0],
            "width": mask_w,
            "height": mask_h,
            "upscale_method": "bilinear",
            "crop": "disabled",
        },
        title="Upscale Compositing Mask To Source Resolution",
    )
    compositing_mask_full = g.add(
        "ImageToMask",
        {"image": [compositing_mask_full_img, 0], "channel": "red"},
        title="Compositing Mask",
    )
    composited = g.add(
        "ImageCompositeMasked",
        {
            "destination": [load, 0],
            "source": list(result_ref),
            "x": paste_x,
            "y": paste_y,
            "resize_source": False,
            "mask": [compositing_mask_full, 0],
        },
        title="Composite Onto Source",
    )

    save = g.add(
        "SaveImage",
        {"images": [composited, 0], "filename_prefix": params.filename_prefix},
        title="Save Image",
    )
    return g.as_prompt(), save


def _scale_crop(
    crop: tuple[int, int, int, int],
    from_size: tuple[int, int],
    to_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """An `(x, y, w, h)` crop converted from one resolution space to another,
    clamped to stay inside `to_size`."""
    x, y, w, h = crop
    from_w, from_h = from_size
    to_w, to_h = to_size
    scale_x, scale_y = to_w / from_w, to_h / from_h
    new_x = max(0, min(to_w - 1, int(x * scale_x)))
    new_y = max(0, min(to_h - 1, int(y * scale_y)))
    return (
        new_x,
        new_y,
        max(1, min(to_w - new_x, round(w * scale_x))),
        max(1, min(to_h - new_y, round(h * scale_y))),
    )


def _build_anima_refine_pass(
    g: PromptGraph,
    base: PostProcessBaseParams,
    params: DrawnMaskFixParams,
    *,
    pass1_result: NodeRef,
    prefilled: NodeRef,
    source_image: NodeRef,
    main_mask: NodeRef,
    control_load: str,
    vae_ref: NodeRef,
    positive: str,
    negative: str,
    sampler_select: str,
    seed: int,
    work_crop: tuple[int, int, int, int],
    full_crop: tuple[int, int, int, int],
    refine_size: tuple[int, int],
) -> NodeRef:
    """`_build_anima_fix_drawn_mask`'s hi-res second pass, mirroring krita's
    own `refinement_scaling` branch (`workflow.inpaint`): crop pass 1's
    result to the masked region, upscale it, and re-diffuse it at
    `refine_size` with the inpaint ControlNet re-applied — this time against
    the *source's own native-resolution pixels* for that region rather than
    the downscaled working copy, so the model has real detail to match.

    `work_crop` is the region in pass 1's working resolution, `full_crop` the
    same region in the source image's own resolution. Returns the refined
    image at `full_crop`'s size, ready to composite back at its offset.

    Sampling the tail of the schedule rather than all of it is what keeps
    this a detail pass: the content was decided by pass 1, which saw the
    whole scene. See `DrawnMaskFixParams.refine_denoise` for why that tail
    is cut with `SplitSigmas` rather than `BasicScheduler`'s `denoise`.

    `control_load` is pass 1's own `ETN_control_load` node, reused rather
    than loaded again — krita wires both of its `ETN_control_apply` nodes
    to a single load too. Its MODEL output is the
    differential-diffusion-wrapped model from *before* pass 1's patch
    (krita's `model_orig`), so re-applying the control here against this
    pass's own image and mask doesn't stack two patches."""
    work_x, work_y, work_w, work_h = work_crop
    full_x, full_y, full_w, full_h = full_crop
    refine_w, refine_h = refine_size

    pass1_crop = g.add(
        "ImageCrop",
        {
            "image": list(pass1_result),
            "x": work_x,
            "y": work_y,
            "width": work_w,
            "height": work_h,
        },
        title="Crop Result To Refine Region",
    )
    refine_upscale_model = g.add(
        "UpscaleModelLoader",
        {"model_name": params.refine_upscale_model},
        title="Refine Upscale Model",
    )
    upscaled = g.add(
        "ImageUpscaleWithModel",
        {"upscale_model": [refine_upscale_model, 0], "image": [pass1_crop, 0]},
        title="Model-Upscale Refine Region",
    )
    refine_base = g.add(
        "ImageScale",
        {
            "image": [upscaled, 0],
            "width": refine_w,
            "height": refine_h,
            "upscale_method": "lanczos",
            "crop": "disabled",
        },
        title="Resize Refine Region To Refine Resolution",
    )

    cropped_mask = g.add(
        "CropMask",
        {
            "mask": list(main_mask),
            "x": work_x,
            "y": work_y,
            "width": work_w,
            "height": work_h,
        },
        title="Crop Main Mask To Refine Region",
    )
    cropped_mask_img = g.add(
        "MaskToImage", {"mask": [cropped_mask, 0]}, title="Refine Mask As Image"
    )
    refine_mask_img = g.add(
        "ImageScale",
        {
            "image": [cropped_mask_img, 0],
            "width": refine_w,
            "height": refine_h,
            "upscale_method": "bilinear",
            "crop": "disabled",
        },
        title="Resize Refine Mask",
    )
    refine_mask = g.add(
        "ImageToMask", {"image": [refine_mask_img, 0], "channel": "red"}, title="Refine Mask"
    )

    # The ControlNet condition for this pass comes from the *source's* own
    # native pixels for this region (krita's `images.hires_image`, an
    # `Image.crop(canvas, target_bounds)` of the untouched canvas), not from
    # pass 1's upscaled output — that's the whole point of the pass.
    hires_crop = g.add(
        "ImageCrop",
        {
            "image": list(source_image),
            "x": full_x,
            "y": full_y,
            "width": full_w,
            "height": full_h,
        },
        title="Crop Source To Refine Region",
    )
    hires_ref: NodeRef = (hires_crop, 0)
    if (full_w, full_h) != (refine_w, refine_h):
        hires_ref = (
            g.add(
                "ImageScale",
                {
                    "image": [hires_crop, 0],
                    "width": refine_w,
                    "height": refine_h,
                    "upscale_method": "lanczos",
                    "crop": "disabled",
                },
                title="Resize Source Refine Region",
            ),
            0,
        )

    patched_model = g.add(
        "ETN_control_apply",
        {
            "model": [control_load, 0],
            "control_net": [control_load, 1],
            "image": list(hires_ref),
            "strength": base.anima_lllite_inpaint_patch_strength,
            "start_percent": 0.0,
            "end_percent": 1.0,
            "mask": [refine_mask, 0],
        },
        title="Apply Anima Inpaint ControlNet (Refine)",
    )

    latent = g.add(
        "VAEEncode", {"vae": list(vae_ref), "pixels": [refine_base, 0]}, title="VAE Encode (Refine)"
    )
    masked_latent = g.add(
        "SetLatentNoiseMask",
        {"samples": [latent, 0], "mask": [refine_mask, 0]},
        title="Set Latent Noise Mask (Refine)",
    )
    guider = g.add(
        "CFGGuider",
        {
            "model": [patched_model, 0],
            "positive": [positive, 0],
            "negative": [negative, 0],
            "cfg": params.cfg,
        },
        title="CFG Guider (Refine)",
    )
    # A full-length schedule at denoise 1.0, with its front discarded by
    # SplitSigmas — krita's `apply_strength`/`start_at_step` exactly (see
    # `DrawnMaskFixParams.refine_denoise`). `BasicScheduler`'s own `denoise`
    # is a different operation and lands on a noisier starting sigma.
    scheduler = g.add(
        "BasicScheduler",
        {
            "model": [patched_model, 0],
            "scheduler": params.scheduler,
            "steps": params.steps,
            "denoise": 1.0,
        },
        title="Scheduler (Refine)",
    )
    split = g.add(
        "SplitSigmas",
        {
            "sigmas": [scheduler, 0],
            "step": round(params.steps * (1 - params.refine_denoise)),
        },
        title="Split Sigmas (Refine)",
    )
    noise = g.add("RandomNoise", {"noise_seed": seed}, title="Random Noise (Refine)")
    sampled = g.add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise, 0],
            "guider": [guider, 0],
            "sampler": [sampler_select, 0],
            # SplitSigmas outputs (high_sigmas, low_sigmas); the tail is 1.
            "sigmas": [split, 1],
            "latent_image": [masked_latent, 0],
        },
        title="Sample (Refine)",
    )
    decoded = g.add(
        "VAEDecode", {"vae": list(vae_ref), "samples": [sampled, 1]}, title="VAE Decode (Refine)"
    )
    # Matched against the *content-aware-filled* image cropped to this
    # region — the same reference pass 1 colour-matched against, which is
    # what krita uses here too (its `input_cropped`). Referencing pass 1's
    # own output instead would let any colour drift it introduced compound.
    # The reference being a different size than the target is fine and is
    # what krita does as well: only its colour statistics are read.
    prefilled_crop = g.add(
        "ImageCrop",
        {
            "image": list(prefilled),
            "x": work_x,
            "y": work_y,
            "width": work_w,
            "height": work_h,
        },
        title="Crop Filled Image To Refine Region",
    )
    color_matched = g.add(
        "INPAINT_ColorMatch",
        {
            "target": [decoded, 0],
            "reference": [prefilled_crop, 0],
            "exclude_mask": [refine_mask, 0],
            "strength": 1.0,
        },
        title="Color Match (Refine)",
    )
    if (refine_w, refine_h) == (full_w, full_h):
        return (color_matched, 0)
    return (
        g.add(
            "ImageScale",
            {
                "image": [color_matched, 0],
                "width": full_w,
                "height": full_h,
                "upscale_method": "lanczos",
                "crop": "disabled",
            },
            title="Resize Refine Result To Source Resolution",
        ),
        0,
    )


def _build_drawn_mask_detailer(
    source_filename: str,
    mask_filename: str,
    base: PostProcessBaseParams,
    params: DrawnMaskHandDetailerParams | DrawnMaskFixParams,
    *,
    label: str,
    content_aware_fill: bool = False,
    enable_tile_controlnet: bool = False,
) -> tuple[dict[str, Any], str]:
    """Shared graph shape behind `build_hand_detailer_drawn_mask` and
    `build_fix_drawn_mask` — both `source_filename` and `mask_filename` must
    already exist in ComfyUI's `input` directory (upload both first via
    `ComfyClient.upload_image`); the mask is a plain grayscale PNG (white =
    inpaint, black = keep), read via the core `LoadImageMask` node's red
    channel. `label` ("Hand"/"Fix") only affects node titles shown in the
    ComfyUI UI, not graph behavior.

    `content_aware_fill` (only set by `build_fix_drawn_mask` — `params` must
    be a `DrawnMaskFixParams` when it's True) runs `INPAINT_LoadInpaintModel`
    + `INPAINT_InpaintWithModel` (ComfyUI-Inpaint-Nodes' MAT/LaMa-family
    models — non-diffusion, trained specifically on content-aware "erase and
    continue the background") over the masked region first, and feeds
    *that* image into `DetailerForEach` instead of the raw source. Skipped
    for the hand-detail variant, where the masked region should be corrected
    against the subject prompt, not structurally erased first.

    This function is only actually reached with `content_aware_fill=True`
    when `build_fix_drawn_mask` did *not* route to `_build_anima_fix_drawn_mask`
    instead — i.e. `base.uses_anima_inpaint_pipeline` is guaranteed false
    here, since that exact condition is what sends the call there first.
    No Anima-specific ControlNet patching happens in this
    function for that reason; see `_build_anima_fix_drawn_mask` for that
    entire pipeline instead. No SDXL/SD1.5 equivalent is wired in at all yet
    for this fallback — that would need either a custom Impact Pack
    `detailer_hook` for the Fooocus inpaint patch, or an inpaint ControlNet
    through the `tile_controlnet`-style path.

    Same downstream shape as `build_hand_detailer_manual` (`MaskToSEGS` ->
    `DetailerForEach`) and the same reasoning for skipping a detection-check
    `PreviewImage` node — a mask the user drew by hand is never empty.

    `enable_tile_controlnet` (only ever True via `build_hand_detailer_drawn_mask`
    — see its own docstring for why `build_fix_drawn_mask` never sets it)
    conditions the detailer's positive/negative on `base.tile_controlnet`,
    the exact `ControlNetLoader`+`ControlNetApplyAdvanced` wiring
    `_build_tiled_upscale` already uses, conditioned on the same raw source
    image either way — even when `content_aware_fill` also ran, which only
    ever applies to the "Fix" label this flag never fires for anyway. A
    no-op if `base.tile_controlnet` isn't set, same as the upscale pass's
    own check."""
    g = PromptGraph()

    load = g.add("LoadImage", {"image": source_filename}, title="Source Image")
    model_ref, clip_ref, vae_ref, positive, negative = _build_model_clip_vae(
        g, _detailer_base(base)
    )

    mask = g.add(
        "LoadImageMask",
        {"image": mask_filename, "channel": "red"},
        title="Drawn Mask",
    )
    seed = _resolve_seed(params.seed)

    detailer_image: NodeRef = (load, 0)
    denoise = params.denoise
    if content_aware_fill:
        assert isinstance(params, DrawnMaskFixParams)
        fill_model = g.add(
            "INPAINT_LoadInpaintModel",
            {"model_name": params.fill_model},
            title="Content-Aware Fill Model",
        )
        prefilled = g.add(
            "INPAINT_InpaintWithModel",
            {"inpaint_model": [fill_model, 0], "image": [load, 0], "mask": [mask, 0], "seed": seed},
            title="Content-Aware Fill",
        )
        detailer_image = (prefilled, 0)

    positive_ref: NodeRef = (positive, 0)
    negative_ref: NodeRef = (negative, 0)
    if enable_tile_controlnet:
        positive_ref, negative_ref = _apply_tile_controlnet(
            g, base, load, vae_ref, positive_ref, negative_ref
        )

    detailer = _add_segs_detailer(
        g,
        image_ref=detailer_image,
        mask_ref=(mask, 0),
        model_ref=model_ref,
        clip_ref=clip_ref,
        vae_ref=vae_ref,
        positive=positive_ref,
        negative=negative_ref,
        params=params,
        seed=seed,
        crop_factor=params.crop_factor,
        denoise=denoise,
        segs_title="Drawn Region SEGS",
        detailer_title=f"{label} Detailer (drawn mask)",
    )

    save = g.add(
        "SaveImage",
        {"images": [detailer, 0], "filename_prefix": params.filename_prefix},
        title="Save Image",
    )
    return g.as_prompt(), save


#: The resolutions FLUX.1 Kontext was trained at, from ComfyUI's own
#: `comfy_extras/nodes_flux.py` (`PREFERRED_KONTEXT_RESOLUTIONS`, what its
#: `FluxKontextImageScale` node snaps an input to). Every entry is ~1MP —
#: the model's whole operating range. Past that it doesn't degrade
#: gracefully, it tiles: a 2048x2048 latent comes back as several copies of
#: the scene side by side, since nothing in it ever saw a canvas that big.
KONTEXT_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
    (1024, 1024),
    (1104, 944),
    (1184, 880),
    (1248, 832),
    (1328, 800),
    (1392, 752),
    (1456, 720),
    (1504, 688),
    (1568, 672),
)


def kontext_resolution(size: tuple[int, int]) -> tuple[int, int]:
    """The `KONTEXT_RESOLUTIONS` entry whose aspect ratio is closest to
    `size`'s — the same pick `FluxKontextImageScale` makes, done in Python
    instead so the caller knows the dimensions up front (the latent has to
    be sized to match) and only ever uploads the ~1MP copy."""
    width, height = size
    aspect = width / height
    return min(KONTEXT_RESOLUTIONS, key=lambda wh: abs(aspect - wh[0] / wh[1]))


@dataclass
class KontextModelFiles:
    """The FLUX.1 Kontext [dev] model files, by ComfyUI filename. Unrelated
    to the image's own checkpoint — Kontext is a separate model entirely,
    so these come from `Settings` (`Settings.flux_kontext_*`, the only
    place their defaults are spelled out), not a profile."""

    unet: str
    clip_l: str
    t5xxl: str
    vae: str


@dataclass
class KontextParams:
    """Sampler settings for a Kontext edit, matching
    `flux_kontext_sample.json`. `steps`/`guidance` have no defaults here —
    they come from `Settings.flux_kontext_steps`/`flux_kontext_guidance`.
    `cfg` stays 1.0 — Kontext dev is guidance-distilled, so prompt adherence
    comes from `guidance` (`FluxGuidance`) and the negative is just a
    zeroed-out conditioning; a real cfg would double the cost per step for
    nothing."""

    steps: int
    guidance: float
    sampler_name: str = "euler"
    scheduler: str = "simple"
    seed: int | None = None


def build_kontext_edit(
    source_image_name: str,
    instruction: str,
    size: tuple[int, int],
    files: KontextModelFiles,
    params: KontextParams,
) -> tuple[dict[str, Any], str]:
    """A FLUX.1 Kontext instruction edit of an uploaded image, wired like
    `flux_kontext_sample.json` with its `cg-use-everywhere` broadcasts made
    explicit: the source is VAE-encoded and attached to the prompt via
    `ReferenceLatent` (that's how Kontext "sees" the image — it's context,
    not an img2img starting point), then sampled from an empty latent at
    full denoise.

    `source_image_name` must already be scaled to `size`, a
    `KONTEXT_RESOLUTIONS` entry (see `kontext_resolution`) — the empty
    latent is sized from `size` directly, so the output matches the
    reference's aspect ratio instead of the sample's fixed 1024x1024 square.

    Returns (graph, save_node_id)."""
    g = PromptGraph()
    width, height = size

    unet = g.add("UNETLoader", {"unet_name": files.unet, "weight_dtype": "default"}, title="UNET")
    clip = g.add(
        "DualCLIPLoader",
        {
            "clip_name1": files.clip_l,
            "clip_name2": files.t5xxl,
            "type": "flux",
            "device": "default",
        },
        title="Text Encoders",
    )
    vae = g.add("VAELoader", {"vae_name": files.vae}, title="VAE")

    load = g.add("LoadImage", {"image": source_image_name}, title="Source Image")
    encoded = g.add("VAEEncode", {"pixels": [load, 0], "vae": [vae, 0]}, title="Encode Reference")

    prompt = g.add(
        "CLIPTextEncode", {"clip": [clip, 0], "text": instruction}, title="Edit Instruction"
    )
    referenced = g.add("ReferenceLatent", {"conditioning": [prompt, 0], "latent": [encoded, 0]})
    positive = g.add("FluxGuidance", {"conditioning": [referenced, 0], "guidance": params.guidance})
    negative = g.add("ConditioningZeroOut", {"conditioning": [prompt, 0]})

    latent = g.add("EmptySD3LatentImage", {"width": width, "height": height, "batch_size": 1})
    sampler = g.add(
        "KSampler",
        {
            "model": [unet, 0],
            "positive": [positive, 0],
            "negative": [negative, 0],
            "latent_image": [latent, 0],
            "seed": _resolve_seed(params.seed),
            "steps": params.steps,
            "cfg": 1.0,
            "sampler_name": params.sampler_name,
            "scheduler": params.scheduler,
            "denoise": 1.0,
        },
    )
    decoded = g.add("VAEDecode", {"samples": [sampler, 0], "vae": [vae, 0]})
    save = g.add("SaveImage", {"images": [decoded, 0], "filename_prefix": "comfytelegram_kontext"})
    return g.as_prompt(), save
