import asyncio
import io
import logging
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from comfytelegram import generation
from comfytelegram.comfy_client import ComfyUIError, JobProgress
from comfytelegram.generation import (
    _bbox_diagonal,
    _detailer_found_nothing,
    _fix_drawn_geometry,
    _mask_bbox,
    _native_fix_mask_params,
    _to_post_process_base,
    generate,
    post_process,
    repeat,
)
from comfytelegram.png_metadata import extract_metadata
from comfytelegram.profiles import ModelProfile, ProfileDefaults
from comfytelegram.workflows import (
    DrawnMaskFixParams,
    GenerationParams,
    LoraSpec,
    sticker_outline_opening,
)


def _solid_png(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _solid_mask_png(width: int, height: int, value: int) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (width, height), value).save(buf, format="PNG")
    return buf.getvalue()


def _rect_mask_png(width: int, height: int, box: tuple[int, int, int, int]) -> bytes:
    """A mask with a marked-white rectangle (`box`, PIL's `(x0, y0, x1, y1)`)
    on an otherwise-black background — for tests that need a specific
    bounding-box size instead of `_solid_mask_png`'s whole-image mark."""
    from PIL import ImageDraw

    img = Image.new("L", (width, height), 0)
    ImageDraw.Draw(img).rectangle(box, fill=255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_fix_drawn_geometry_crops_context_around_the_mask():
    # Pass 1 must see a region proportional to the mark, not the whole
    # frame — on a 4096x4096 source, downscaling everything left the region
    # being repaired at ~200px of the pass, far too few to resolve what it
    # was meant to continue. See FixDrawnGeometry's docstring.
    mask = _rect_mask_png(4096, 4096, (1800, 1900, 2300, 2500))
    params = DrawnMaskFixParams()
    geo = _fix_drawn_geometry(mask, (4096, 4096), params)

    cx, cy, cw, ch = geo.context_crop
    assert (cw, ch) != (4096, 4096)  # not the whole frame
    # The mark, plus its grow/feather falloff, has to be inside it.
    grow, feather, _blend = _native_fix_mask_params(_bbox_diagonal(_mask_bbox(mask)))
    assert cx <= 1800 - (grow + feather)
    assert cy <= 1900 - (grow + feather)
    assert cx + cw >= 2300 + (grow + feather)
    assert cy + ch >= 2500 + (grow + feather)
    assert cw % 16 == 0 and ch % 16 == 0


def test_fix_drawn_geometry_gives_the_region_a_krita_like_share_of_pass_one():
    # The measurement that motivated context cropping: krita's first pass
    # gave the repaired region ~49% of its frame, this bot's gave it ~16%.
    mask = _rect_mask_png(4096, 4096, (1800, 1900, 2300, 2500))
    geo = _fix_drawn_geometry(mask, (4096, 4096), DrawnMaskFixParams())

    work_w, _work_h = geo.work_size
    scale = work_w / geo.context_crop[2]
    # The region here is the refine target when there is one, else the crop
    # the mask sits in; either way measure the mask's own padded extent.
    region = geo.refine_region[0] if geo.refine_region else geo.context_crop
    share = max(region[2], region[3]) * scale / work_w
    assert 0.35 < share < 0.65


def test_fix_drawn_geometry_work_size_is_bounded_and_snapped():
    mask = _rect_mask_png(4096, 4096, (1000, 1000, 3000, 3000))
    params = DrawnMaskFixParams()
    geo = _fix_drawn_geometry(mask, (4096, 4096), params)
    w, h = geo.work_size
    assert max(w, h) <= params.work_max_size
    assert w % 16 == 0 and h % 16 == 0


def test_fix_drawn_geometry_empty_mask_falls_back_to_whole_frame():
    mask = _solid_mask_png(4096, 4096, 0)
    geo = _fix_drawn_geometry(mask, (4096, 4096), DrawnMaskFixParams())
    assert geo.context_crop == (0, 0, 4096, 4096)
    assert geo.refine_region is None


def test_fix_drawn_geometry_mask_params_are_in_work_space():
    # grow/feather are computed from the mask at native resolution (krita
    # applies them before downscaling) and then scaled into the space the
    # graph actually applies them in.
    mask = _rect_mask_png(4096, 4096, (1800, 1900, 2300, 2500))
    geo = _fix_drawn_geometry(mask, (4096, 4096), DrawnMaskFixParams())
    grow_n, feather_n, _blend_n = _native_fix_mask_params(_bbox_diagonal(_mask_bbox(mask)))
    scale = geo.work_size[0] / geo.context_crop[2]
    assert geo.mask_grow == max(0, round(grow_n * scale))
    assert geo.mask_blur == max(1, round(feather_n * scale))


def test_fix_drawn_geometry_skips_refine_when_pass_one_already_resolves_it():
    # With the context crop in place pass 1 often already renders the region
    # near its native size, and a second pass has nothing to add — the same
    # condition krita's ScaledExtent.refinement_scaling reports as `none`.
    mask = _rect_mask_png(1000, 1000, (400, 400, 600, 600))
    geo = _fix_drawn_geometry(mask, (1000, 1000), DrawnMaskFixParams())
    assert geo.refine_region is None


def test_fix_drawn_geometry_refine_region_covers_the_feathered_mask():
    mask = _rect_mask_png(8192, 8192, (3600, 3800, 4600, 5000))
    geo = _fix_drawn_geometry(mask, (8192, 8192), DrawnMaskFixParams())
    if geo.refine_region is None:
        pytest.skip("no refine pass for this geometry")
    (x, y, w, h), (rw, rh) = geo.refine_region
    grow, feather, _blend = _native_fix_mask_params(_bbox_diagonal(_mask_bbox(mask)))
    assert x <= 3600 - (grow + feather)
    assert x + w >= 4600 + (grow + feather)
    assert w % 16 == 0 and h % 16 == 0
    assert rw % 16 == 0 and rh % 16 == 0
    # The refine region always sits inside what pass 1 actually saw.
    cx, cy, cw, ch = geo.context_crop
    assert x >= cx and y >= cy and x + w <= cx + cw and y + h <= cy + ch


def test_fix_drawn_geometry_target_stays_flush_against_the_true_image_edge():
    """A mask touching the true image edge used to leave `target` (and so
    `refine_region`'s own compositing mask, `_build_anima_fix_drawn_mask`'s
    `full_crop`) up to 15px short of that edge whenever the padded span
    wasn't already a multiple of 16 — `ImageCompositeMasked` then left that
    outermost strip as the original, unrefined source pixels instead of the
    refined patch. Confirmed live: a mask painted solid to the bottom-right
    corner of a real 4096x4096 image still showed a sharp seam of original
    content a few pixels in from the true edge. See `_snap_span`."""
    size = (4096, 4096)
    mask = _rect_mask_png(*size, (3500, 3500, 4095, 4095))
    geo = _fix_drawn_geometry(mask, size, DrawnMaskFixParams())
    assert geo.refine_region is not None
    (x, y, w, h), _refine_size = geo.refine_region
    assert x + w == size[0]
    assert y + h == size[1]


def test_snap_span_anchors_to_whichever_edge_is_already_flush():
    # Touches the right/bottom true edge (hi == limit): must anchor there,
    # not to lo, or the shrunk span's far edge pulls back inside the true
    # boundary.
    lo, hi = generation._snap_span(3902, 4096, 4096)
    assert hi == 4096
    assert (hi - lo) % 16 == 0

    # Touches the left/top true edge (lo == 0): anchor there instead.
    lo, hi = generation._snap_span(0, 194, 4096)
    assert lo == 0
    assert (hi - lo) % 16 == 0

    # Touches neither edge: anchoring doesn't matter, just stay inside the
    # original span and a multiple of 16.
    lo, hi = generation._snap_span(1000, 1194, 4096)
    assert (hi - lo) % 16 == 0
    assert lo >= 1000 and hi <= 1194


class _StubComfyClient:
    """Minimal stand-in for `ComfyClient` — just enough of the queue/watch/
    history/download surface for `generate()`'s `_run_graph` call to run
    end to end without a live ComfyUI server."""

    def __init__(self) -> None:
        self.queued_graph: dict | None = None
        self.connected_client_id: str | None = None

    async def queue_prompt(self, prompt: dict, *, client_id: str) -> str:
        assert self.connected_client_id == client_id, (
            "the event socket must be connected before the prompt is queued — "
            "see ComfyClient.connect_events"
        )
        self.queued_graph = prompt
        return "prompt-1"

    @asynccontextmanager
    async def connect_events(self, *, client_id: str):
        self.connected_client_id = client_id
        yield self._Events()

    class _Events:
        async def watch(self, prompt_id: str):
            yield JobProgress(node_id=None, value=None, max=None, done=True)

    async def get_history(self, prompt_id: str) -> dict:
        save_node_id = next(
            node_id
            for node_id, node in self.queued_graph.items()
            if node["class_type"] == "SaveImage"
        )
        return {
            "status": {"status_str": "success", "completed": True},
            "outputs": {
                save_node_id: {
                    "images": [{"filename": "out.png", "subfolder": "", "type": "output"}]
                }
            },
        }

    async def get_image_bytes(self, filename: str, subfolder: str, folder_type: str) -> bytes:
        return b"fake-image-bytes"


class _StubUploadingComfyClient(_StubComfyClient):
    """`_StubComfyClient` plus `upload_image`, for `post_process()` tests.
    `output_bytes` is what the main `SaveImage` node produces. `mask_bytes`
    (grayscale PNG bytes — all-black simulates "nothing detected") is what
    the detailer's detection-check `PreviewImage` node produces (see
    `_build_detailer` — a `PreviewImage`, not `SaveImage`, so the check
    doesn't leave a stray file in ComfyUI's permanent output folder); None
    (the default) simulates that node never producing an image at all
    (e.g. an upscale graph, which has no such node)."""

    def __init__(self, output_bytes: bytes, mask_bytes: bytes | None = None) -> None:
        super().__init__()
        self._output_bytes = output_bytes
        self._mask_bytes = mask_bytes

    async def upload_image(
        self, source, *, filename: str | None = None, subfolder: str = "", overwrite: bool = False
    ) -> dict:
        return {"name": filename or "uploaded.png"}

    def _main_save_node_id(self) -> str:
        return next(
            node_id
            for node_id, node in self.queued_graph.items()
            if node["class_type"] == "SaveImage"
        )

    def _detection_node_id(self) -> str | None:
        return next(
            (
                node_id
                for node_id, node in self.queued_graph.items()
                if node["class_type"] == "PreviewImage"
            ),
            None,
        )

    async def get_history(self, prompt_id: str) -> dict:
        outputs = {
            self._main_save_node_id(): {
                "images": [{"filename": "out.png", "subfolder": "", "type": "output"}]
            }
        }
        detection_id = self._detection_node_id()
        if detection_id is not None and self._mask_bytes is not None:
            outputs[detection_id] = {
                "images": [{"filename": "mask.png", "subfolder": "", "type": "temp"}]
            }
        return {"status": {"status_str": "success", "completed": True}, "outputs": outputs}

    async def get_image_bytes(self, filename: str, subfolder: str, folder_type: str) -> bytes:
        if filename == "mask.png":
            return self._mask_bytes
        return self._output_bytes


@pytest.mark.asyncio
async def test_detailer_found_nothing_true_for_a_black_mask():
    client = AsyncMock()
    client.get_image_bytes.return_value = _solid_mask_png(4, 4, 0)
    history = {
        "outputs": {"9": {"images": [{"filename": "m.png", "subfolder": "", "type": "output"}]}}
    }

    assert await _detailer_found_nothing(client, history, "9") is True


@pytest.mark.asyncio
async def test_detailer_found_nothing_false_for_a_non_black_mask():
    client = AsyncMock()
    client.get_image_bytes.return_value = _solid_mask_png(4, 4, 200)
    history = {
        "outputs": {"9": {"images": [{"filename": "m.png", "subfolder": "", "type": "output"}]}}
    }

    assert await _detailer_found_nothing(client, history, "9") is False


@pytest.mark.asyncio
async def test_detailer_found_nothing_false_when_node_produced_no_images():
    client = AsyncMock()
    history = {"outputs": {"9": {"images": []}}}

    assert await _detailer_found_nothing(client, history, "9") is False


@pytest.mark.asyncio
async def test_detailer_found_nothing_false_when_node_id_absent():
    client = AsyncMock()
    history = {"outputs": {}}

    assert await _detailer_found_nothing(client, history, "9") is False


@pytest.mark.asyncio
async def test_detailer_found_nothing_false_when_download_fails():
    client = AsyncMock()
    client.get_image_bytes.side_effect = RuntimeError("boom")
    history = {
        "outputs": {"9": {"images": [{"filename": "m.png", "subfolder": "", "type": "output"}]}}
    }

    assert await _detailer_found_nothing(client, history, "9") is False


@pytest.mark.asyncio
async def test_post_process_face_detailer_flags_unchanged_when_mask_is_black():
    source = _solid_png(10, 10, (255, 0, 0))
    # Slightly different from the source, simulating ComfyUI's own
    # float32 round-trip noise on a true pass-through — this must NOT by
    # itself prevent "unchanged" from being reported, since the mask (not
    # the output image) is the actual detection signal now.
    output = _solid_png(10, 10, (254, 1, 1))
    mask = _solid_mask_png(10, 10, 0)
    client = _StubUploadingComfyClient(output, mask_bytes=mask)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(client, "face", source, "source.png", params)

    assert result.unchanged is True


@pytest.mark.asyncio
async def test_post_process_hand_detailer_does_not_flag_a_real_change():
    source = _solid_png(10, 10, (255, 0, 0))
    output = _solid_png(10, 10, (0, 255, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(output, mask_bytes=mask)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(client, "hand", source, "source.png", params)

    assert result.unchanged is False


@pytest.mark.asyncio
async def test_post_process_face_detailer_defaults_to_changed_when_mask_missing():
    """If the detection-check node's image can't be found at all,
    post_process() must default to "assume something happened" rather
    than risk wrongly suppressing a real result."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source, mask_bytes=None)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(client, "face", source, "source.png", params)

    assert result.unchanged is False


@pytest.mark.asyncio
async def test_post_process_face_honors_profile_detailer_denoise():
    """A profile's `defaults.detailer_denoise` (added after Banana Splitz XXL
    was observed artifacting even at FaceDetailerParams' own 0.6 default)
    must actually reach the queued FaceDetailer node."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_denoise=0.15,
    )

    await post_process(client, "face", source, "source.png", params)

    face_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "FaceDetailer"
    )
    assert face_node["inputs"]["denoise"] == 0.15


@pytest.mark.asyncio
async def test_post_process_face_honors_profile_detailer_cfg_and_steps():
    """A profile's `defaults.detailer_cfg`/`detailer_steps` (added so a
    checkpoint like Banana Splitz XXL, whose own cfg=4.0/steps=30 differ
    from FaceDetailerParams' hard-coded cfg=5.0/steps=25, can carry those
    values into its detailer passes) must reach the queued FaceDetailer
    node."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_cfg=4.0,
        detailer_steps=30,
    )

    await post_process(client, "face", source, "source.png", params)

    face_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "FaceDetailer"
    )
    assert face_node["inputs"]["cfg"] == 4.0
    assert face_node["inputs"]["steps"] == 30


@pytest.mark.asyncio
async def test_post_process_face_honors_checkpoint_loader_vae_override():
    """`vae_name` set on an otherwise-default `loader="checkpoint"` profile
    (see `ModelProfile.vae_name`) should reach every post-processing graph
    too, not just the initial txt2img build — `_build_model_clip_vae` is
    shared by all of them."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="banana_splitz_xxl.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        vae_name="sdxl_vae.safetensors",
    )

    await post_process(client, "face", source, "source.png", params)

    vae_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "VAELoader"
    )
    assert vae_node["inputs"]["vae_name"] == "sdxl_vae.safetensors"


@pytest.mark.asyncio
async def test_post_process_hand_honors_profile_detailer_denoise():
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_denoise=0.15,
    )

    await post_process(client, "hand", source, "source.png", params)

    hand_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "FaceDetailer"
    )
    assert hand_node["inputs"]["denoise"] == 0.15


@pytest.mark.asyncio
async def test_post_process_detailer_denoise_prefers_live_profile_over_stale_frozen_params():
    """Same "edit the profile, see it on the next tap" reasoning as
    `test_post_process_upscale_prefers_live_profile_over_stale_frozen_params`
    — a same-day profile edit to `detailer_denoise`/`detailer_cfg`/
    `detailer_steps` should reach the very next "🎯 Face Detail" tap, not
    just images generated after the edit."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="banana_splitz_xxl.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_denoise=0.3,  # frozen at generation time — since lowered further
        detailer_cfg=5.0,  # frozen at generation time — since corrected to 4.0
        detailer_steps=25,  # frozen at generation time — since corrected to 30
    )
    live_profile = ModelProfile(
        match=["banana*"],
        display_name="Banana",
        defaults=ProfileDefaults(detailer_denoise=0.15, detailer_cfg=4.0, detailer_steps=30),
    )

    await post_process(client, "face", source, "source.png", params, profiles=[live_profile])

    face_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "FaceDetailer"
    )
    assert face_node["inputs"]["denoise"] == 0.15
    assert face_node["inputs"]["cfg"] == 4.0
    assert face_node["inputs"]["steps"] == 30


@pytest.mark.asyncio
async def test_post_process_face_honors_profile_detailer_disable_lora():
    """A profile's `defaults.detailer_disable_lora` (added after Banana
    Splitz XXL's detailer pass came out visibly worse with any LoRA
    attached, regardless of which one) should keep LoRAs out of the
    detailer graph's model/clip pipeline entirely."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        loras=[LoraSpec(name="a.safetensors")],
        detailer_disable_lora=True,
    )

    await post_process(client, "face", source, "source.png", params)

    assert "LoraLoader" not in [n["class_type"] for n in client.queued_graph.values()]


@pytest.mark.asyncio
async def test_post_process_detailer_disable_lora_prefers_live_profile_over_stale_frozen_params():
    """Same "edit the profile, see it on the next tap" reasoning as
    `test_post_process_detailer_denoise_prefers_live_profile_over_stale_frozen_params`
    — a same-day profile edit turning `detailer_disable_lora` on should
    reach the very next "🎯 Face Detail" tap, not just images generated
    after the edit."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="banana_splitz_xxl.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        loras=[LoraSpec(name="a.safetensors")],
        detailer_disable_lora=False,  # frozen at generation time — since turned on
    )
    live_profile = ModelProfile(
        match=["banana*"],
        display_name="Banana",
        defaults=ProfileDefaults(detailer_disable_lora=True),
    )

    await post_process(client, "face", source, "source.png", params, profiles=[live_profile])

    assert "LoraLoader" not in [n["class_type"] for n in client.queued_graph.values()]


@pytest.mark.asyncio
async def test_post_process_upscale_never_flags_unchanged():
    """An upscale graph has no detection-check node at all, so there's no
    "detector found nothing" case to flag for it."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(client, "upscale", source, "source.png", params)

    assert result.unchanged is False


@pytest.mark.asyncio
async def test_post_process_homogenize_never_flags_unchanged():
    """Same reasoning as the "upscale" case above — no detection-check node
    for this kind either."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(client, "homogenize", source, "source.png", params)

    assert result.unchanged is False


@pytest.mark.asyncio
async def test_post_process_homogenize_runs_at_upscale_by_one():
    """The whole point of "🧵 Homogenize" is a tiled img2img pass with no
    resolution change — `TiledRefineParams.upscale_by` must stay 1.0
    regardless of the profile's `upscale_denoise` (that override is
    documented as `"upscale"`-only, see `GenerationParams.upscale_denoise`,
    and shouldn't leak into this separate, lower-denoise pass)."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        upscale_denoise=0.9,
    )

    await post_process(client, "homogenize", source, "source.png", params)

    refine_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "UltimateSDUpscale"
    )
    assert refine_node["inputs"]["upscale_by"] == 1.0
    assert refine_node["inputs"]["denoise"] != 0.9


@pytest.mark.asyncio
async def test_post_process_upscale_honors_profile_upscale_denoise():
    """A profile's `defaults.upscale_denoise` (e.g. furrytoonmix_illustrious.json,
    tuned alongside its `tile_controlnet`) must actually reach the queued
    UltimateSDUpscale node instead of always using UpscaleParams' own 0.2
    default."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        upscale_denoise=0.5,
    )

    await post_process(client, "upscale", source, "source.png", params)

    upscale_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "UltimateSDUpscale"
    )
    assert upscale_node["inputs"]["denoise"] == 0.5


@pytest.mark.asyncio
async def test_post_process_upscale_prefers_live_profile_over_stale_frozen_params():
    """`params.upscale_denoise`/`tile_controlnet_strength` are whatever the
    profile said back when this image was generated — if the profile's JSON
    file was edited since, a same-day "🔍 Upscale 4x" tap should pick up the
    new values immediately, not the stale ones frozen into `params`."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="furrytoonmix_xlIllustriousV2.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        tile_controlnet_strength=0.25,
        upscale_denoise=0.4,
    )
    live_profile = ModelProfile(
        match=["furrytoonmix_*"],
        display_name="FurryToonMix",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        tile_controlnet_strength=0.4,
        defaults=ProfileDefaults(upscale_denoise=0.3),
    )

    await post_process(client, "upscale", source, "source.png", params, profiles=[live_profile])

    upscale_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "UltimateSDUpscale"
    )
    controlnet_apply = next(
        node
        for node in client.queued_graph.values()
        if node["class_type"] == "ControlNetApplyAdvanced"
    )
    assert upscale_node["inputs"]["denoise"] == 0.3
    assert controlnet_apply["inputs"]["strength"] == 0.4


@pytest.mark.asyncio
async def test_post_process_upscale_prompt_override_replaces_the_conditioning():
    """ "✏️ Prompt" replaces what the tiled upscale pass is conditioned on —
    both sides if both were given — without touching the graph shape or the
    result's own recorded prompt."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox, sitting",
        negative_prompt="blurry",
    )

    result = await post_process(
        client,
        "upscale",
        source,
        "source.png",
        params,
        upscale_prompt_override="fine fur detail",
        upscale_negative_prompt_override="lowres",
    )

    upscale_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "UltimateSDUpscale"
    )

    def _conditioning(ref) -> str:
        """Follow the `positive`/`negative` wiring back to its CLIPTextEncode
        — with no tile ControlNet on this checkpoint it's a direct link."""
        return client.queued_graph[str(ref[0])]["inputs"]["text"]

    assert _conditioning(upscale_node["inputs"]["positive"]) == "fine fur detail"
    assert _conditioning(upscale_node["inputs"]["negative"]) == "lowres"
    # The result still describes the generation it came from, same as the
    # denoise/tile-strength overrides before it never rewrote metadata.
    assert result.full_params.positive_prompt == "a fox, sitting"


@pytest.mark.asyncio
async def test_post_process_upscale_prompt_override_is_independent_per_side():
    """Only the side that was actually replaced changes; the other keeps the
    image's own prompt."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
    )

    await post_process(
        client, "upscale", source, "source.png", params, upscale_prompt_override="fine fur detail"
    )

    upscale_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "UltimateSDUpscale"
    )
    assert client.queued_graph[str(upscale_node["inputs"]["positive"][0])]["inputs"]["text"] == (
        "fine fur detail"
    )
    assert client.queued_graph[str(upscale_node["inputs"]["negative"][0])]["inputs"]["text"] == (
        "blurry"
    )


@pytest.mark.asyncio
async def test_post_process_homogenize_ignores_the_upscale_prompt_override():
    """ "🧵 Homogenize" has no prompt entry of its own — the override is
    `kind="upscale"`-only, so its conditioning stays the image's own."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
    )

    await post_process(
        client, "homogenize", source, "source.png", params, upscale_prompt_override="fine fur"
    )

    refine_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "UltimateSDUpscale"
    )
    assert client.queued_graph[str(refine_node["inputs"]["positive"][0])]["inputs"]["text"] == (
        "a fox"
    )


@pytest.mark.asyncio
async def test_post_process_upscale_without_matching_profile_keeps_frozen_params():
    """No shipped profile matches this checkpoint any more (removed, or a
    foreign/imported image) — fall back to whatever was frozen into `params`
    at generation time instead of dropping the tile-controlnet branch."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="furrytoonmix_xlIllustriousV2.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        tile_controlnet_strength=0.25,
        upscale_denoise=0.4,
    )

    await post_process(client, "upscale", source, "source.png", params, profiles=[])

    upscale_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "UltimateSDUpscale"
    )
    controlnet_apply = next(
        node
        for node in client.queued_graph.values()
        if node["class_type"] == "ControlNetApplyAdvanced"
    )
    assert upscale_node["inputs"]["denoise"] == 0.4
    assert controlnet_apply["inputs"]["strength"] == 0.25


@pytest.mark.asyncio
async def test_post_process_hand_manual_never_flags_unchanged():
    """A manually-marked mask has no detection-check node either (see
    `build_hand_detailer_manual`) — it's never "nothing detected"."""
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(
        client, "hand_manual", source, "source.png", params, point_frac=(0.5, 0.5)
    )

    assert result.unchanged is False


@pytest.mark.asyncio
async def test_post_process_hand_manual_requires_point_frac():
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    with pytest.raises(ValueError):
        await post_process(client, "hand_manual", source, "source.png", params)


@pytest.mark.asyncio
async def test_post_process_hand_manual_honors_profile_detailer_denoise():
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_denoise=0.15,
    )

    await post_process(client, "hand_manual", source, "source.png", params, point_frac=(0.5, 0.5))

    detailer_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "DetailerForEach"
    )
    assert detailer_node["inputs"]["denoise"] == 0.15


@pytest.mark.asyncio
async def test_post_process_hand_manual_honors_profile_detailer_cfg_and_steps():
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_cfg=4.0,
        detailer_steps=30,
    )

    await post_process(client, "hand_manual", source, "source.png", params, point_frac=(0.5, 0.5))

    detailer_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "DetailerForEach"
    )
    assert detailer_node["inputs"]["cfg"] == 4.0
    assert detailer_node["inputs"]["steps"] == 30


def _pixels(png: bytes) -> bytes:
    """A PNG's decoded pixels. Used instead of comparing raw bytes because
    `generation._tag_images` now stamps every collected image with its own
    generation metadata chunk (see `png_metadata`), so the bytes that come
    back out of `post_process` are deliberately not identical to the ones
    ComfyUI served — the image itself still is."""
    return Image.open(io.BytesIO(png)).convert("RGB").tobytes()


@pytest.mark.asyncio
async def test_run_graph_falls_back_to_history_when_websocket_event_is_lost(monkeypatch):
    """Reproduces a real, observed failure: ComfyUI can finish and drop a
    fast job's terminal event before the websocket watcher ever sees it
    (see `_run_graph`'s `_WS_EVENT_FALLBACK_SECONDS` docstring) — the job
    still shows up in `/history` as completed, and `_run_graph` must not
    hang forever waiting on an event that's already gone."""
    monkeypatch.setattr(generation, "_WS_EVENT_FALLBACK_SECONDS", 0.01)

    class _HangingEvents:
        async def watch(self, prompt_id: str):
            await asyncio.Event().wait()
            yield  # pragma: no cover - never reached; makes this an async generator

    class _StubHangingComfyClient(_StubUploadingComfyClient):
        @asynccontextmanager
        async def connect_events(self, *, client_id: str):
            self.connected_client_id = client_id
            yield _HangingEvents()

    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubHangingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(
        client, "hand_manual", source, "source.png", params, point_frac=(0.5, 0.5)
    )

    assert _pixels(result.data) == _pixels(source)
    assert extract_metadata(result.data)["kind"] == "hand_manual"


@pytest.mark.asyncio
async def test_run_graph_keeps_polling_past_a_premature_terminal_event(monkeypatch):
    """Reproduces a real, observed failure: ComfyUI fired the terminal
    `executing{node: null}` websocket event within milliseconds of a job
    being queued — right after its leading, already-`execution_cached`
    nodes — while the job's actual (non-cached, GPU-bound) work went on to
    take roughly 90 more seconds. Trusting that event outright reported a
    job that later succeeded as an instant failure. `_run_graph` must
    corroborate a `done` event against `/history` and, if it disagrees,
    keep polling on the same cadence a lost event would use instead of
    giving up."""
    monkeypatch.setattr(generation, "_WS_EVENT_FALLBACK_SECONDS", 0)

    class _PrematureDoneEvents:
        async def watch(self, prompt_id: str):
            yield JobProgress(node_id=None, value=None, max=None, done=True)

    class _StubPrematureDoneClient(_StubUploadingComfyClient):
        def __init__(self, output_bytes: bytes) -> None:
            super().__init__(output_bytes)
            self.history_calls = 0

        @asynccontextmanager
        async def connect_events(self, *, client_id: str):
            self.connected_client_id = client_id
            yield _PrematureDoneEvents()

        async def get_history(self, prompt_id: str) -> dict | None:
            self.history_calls += 1
            if self.history_calls < 3:
                return {"status": {"status_str": "running", "completed": False}}
            return await super().get_history(prompt_id)

    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubPrematureDoneClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(client, "upscale", source, "source.png", params)

    assert _pixels(result.data) == _pixels(source)
    assert client.history_calls >= 3


@pytest.mark.asyncio
async def test_run_graph_still_raises_when_the_job_itself_errors():
    """A job that ComfyUI genuinely finishes with an error must still be
    reported as one — the premature-terminal-event fix above only defers
    judgment until `/history` actually says the job is complete, it
    doesn't suppress a real failure once it is."""

    class _StubErroringClient(_StubUploadingComfyClient):
        async def get_history(self, prompt_id: str) -> dict | None:
            return {"status": {"status_str": "error", "completed": True}, "outputs": {}}

    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubErroringClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    with pytest.raises(ComfyUIError, match="failed"):
        await post_process(client, "upscale", source, "source.png", params)


@pytest.mark.asyncio
async def test_run_graph_error_status_is_terminal_without_completed(monkeypatch):
    """ComfyUI may record failed jobs with `completed: False` — an error
    check that only runs after the loop's `completed` gate hangs forever on
    that shape (and with the old timeout-cancels-the-watcher bug even a
    `completed: True` error hung once the watcher had died). The
    `status_str == "error"` status alone must end the wait."""
    monkeypatch.setattr(generation, "_WS_EVENT_FALLBACK_SECONDS", 0.01)

    class _StubErrorNoCompleteClient(_StubUploadingComfyClient):
        async def get_history(self, prompt_id: str) -> dict | None:
            return {"status": {"status_str": "error", "completed": False}}

    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubErrorNoCompleteClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    with pytest.raises(ComfyUIError, match="failed"):
        await post_process(client, "upscale", source, "source.png", params)


@pytest.mark.asyncio
async def test_run_graph_watcher_survives_fallback_timeouts(monkeypatch):
    """`asyncio.wait_for(watcher.__anext__(), ...)` cancels `__anext__` on
    timeout, which used to throw a CancelledError into `JobEvents.watch`
    and kill it — after the first fallback-timeout's worth of socket
    silence (routine during a cold model load), every later progress event
    was lost and `on_progress` went quiet for the rest of the run. With
    the watcher behind a feeder task + queue, it must keep delivering
    events after any number of polling fallbacks."""
    monkeypatch.setattr(generation, "_WS_EVENT_FALLBACK_SECONDS", 0.01)

    steps_seen: list[JobProgress] = []
    forwarded: list[JobProgress] = []

    class _SlowStartEvents:
        async def watch(self, prompt_id: str):
            # ~20 fallback timeouts of silence before the first event —
            # the cold-model-load shape that killed the old in-place watcher
            await asyncio.sleep(0.2)
            step = JobProgress(node_id="3", value=1, max=10)
            steps_seen.append(step)
            yield step
            yield JobProgress(node_id=None, value=None, max=None, done=True)

    class _StubSlowStartClient(_StubUploadingComfyClient):
        def __init__(self, output_bytes: bytes) -> None:
            super().__init__(output_bytes)
            self.history_calls = 0

        @asynccontextmanager
        async def connect_events(self, *, client_id: str):
            self.connected_client_id = client_id
            yield _SlowStartEvents()

        async def get_history(self, prompt_id: str) -> dict | None:
            self.history_calls += 1
            # not complete until the terminal event arrived through the
            # watcher (which only happens if it survived the fallback
            # timeouts) — capped so a regression fails the assertions
            # below instead of hanging the test
            if (not forwarded or not forwarded[-1].done) and self.history_calls < 100:
                return {"status": {"status_str": "running", "completed": False}}
            return await super().get_history(prompt_id)

    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubSlowStartClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    async def on_progress(progress: JobProgress) -> None:
        forwarded.append(progress)

    result = await post_process(
        client, "upscale", source, "source.png", params, on_progress=on_progress
    )

    assert steps_seen, "watcher died before its first event"
    assert [p.value for p in forwarded if not p.done] == [1]
    assert forwarded[-1].done
    assert _pixels(result.data) == _pixels(source)


@pytest.mark.asyncio
async def test_post_process_hand_drawn_never_flags_unchanged():
    """A freehand-drawn mask has no detection-check node either (see
    `build_hand_detailer_drawn_mask`) — it's never "nothing detected"."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(client, "hand_drawn", source, "source.png", params, mask_bytes=mask)

    assert result.unchanged is False
    mask_load = next(n for n in client.queued_graph.values() if n["class_type"] == "LoadImageMask")
    assert mask_load["inputs"]["image"] == "mask_source.png"


@pytest.mark.asyncio
async def test_post_process_hand_drawn_requires_mask_bytes():
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    with pytest.raises(ValueError):
        await post_process(client, "hand_drawn", source, "source.png", params)


@pytest.mark.asyncio
async def test_post_process_hand_drawn_falls_back_to_profile_detailer_denoise():
    """A plain "🖌️ Draw Mask" tap (no one-shot `denoise` submitted) should
    still pick up the checkpoint's `detailer_denoise` instead of always
    landing on `DrawnMaskHandDetailerParams`' own hard-coded 0.5 default."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_denoise=0.15,
    )

    await post_process(client, "hand_drawn", source, "source.png", params, mask_bytes=mask)

    detailer_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "DetailerForEach"
    )
    assert detailer_node["inputs"]["denoise"] == 0.15


@pytest.mark.asyncio
async def test_post_process_hand_drawn_explicit_denoise_overrides_profile_detailer_denoise():
    """ "✏️ Detail Prompt"'s own one-shot `denoise` field, when actually
    submitted, still wins over the checkpoint's `detailer_denoise` default —
    the whole point of a per-submission field is trying a different value
    without editing the profile's JSON file first."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_denoise=0.15,
    )

    await post_process(
        client, "hand_drawn", source, "source.png", params, mask_bytes=mask, denoise=0.4
    )

    detailer_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "DetailerForEach"
    )
    assert detailer_node["inputs"]["denoise"] == 0.4


@pytest.mark.asyncio
async def test_post_process_hand_drawn_honors_profile_detailer_cfg_and_steps():
    """`detailer_cfg`/`detailer_steps` have no one-shot field on "✏️ Detail
    Prompt" at all — they apply from the profile unconditionally for
    "🖌️ Draw Mask"/"✏️ Detail Prompt" alike."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_cfg=4.0,
        detailer_steps=30,
    )

    await post_process(client, "hand_drawn", source, "source.png", params, mask_bytes=mask)

    detailer_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "DetailerForEach"
    )
    assert detailer_node["inputs"]["cfg"] == 4.0
    assert detailer_node["inputs"]["steps"] == 30


@pytest.mark.asyncio
async def test_post_process_fix_drawn_ignores_detailer_denoise():
    """ "🩹 Fix Artifact" always uses `DrawnMaskFixParams`' own fixed,
    higher, removal-oriented denoise/cfg/steps by design — the checkpoint's
    `detailer_denoise`/`detailer_cfg`/`detailer_steps` (tuned for the
    hand-touch-up/face-detail family) must never reach it. Deliberately uses
    override values that don't coincidentally match `DrawnMaskFixParams`'
    own defaults (cfg=4.0/steps=30, captured from a real krita-ai-diffusion
    job) — otherwise this would pass even if the exclusion were broken."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        detailer_denoise=0.15,
        detailer_cfg=7.0,
        detailer_steps=15,
    )

    await post_process(client, "fix_drawn", source, "source.png", params, mask_bytes=mask)

    detailer_node = next(
        node for node in client.queued_graph.values() if node["class_type"] == "DetailerForEach"
    )
    fix_defaults = DrawnMaskFixParams()
    assert detailer_node["inputs"]["denoise"] == fix_defaults.denoise
    assert detailer_node["inputs"]["cfg"] == fix_defaults.cfg
    assert detailer_node["inputs"]["steps"] == fix_defaults.steps


@pytest.mark.asyncio
async def test_post_process_hand_drawn_ignores_tile_controlnet_without_is_detail_prompt():
    """A plain "🖌️ Draw Mask" call (`is_detail_prompt` defaults False) must
    never get the tile-ControlNet branch, even when the profile has both
    `tile_controlnet` and `detail_prompt_tile_controlnet` set — that
    combination is meant for "✏️ Detail Prompt" only."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        detail_prompt_tile_controlnet=True,
    )

    await post_process(client, "hand_drawn", source, "source.png", params, mask_bytes=mask)

    types = {node["class_type"] for node in client.queued_graph.values()}
    assert "ControlNetLoader" not in types
    assert "ControlNetApplyAdvanced" not in types


@pytest.mark.asyncio
async def test_post_process_hand_drawn_wires_tile_controlnet_for_detail_prompt():
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        tile_controlnet_strength=0.6,
        detail_prompt_tile_controlnet=True,
    )

    await post_process(
        client,
        "hand_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        is_detail_prompt=True,
    )

    types = {node["class_type"] for node in client.queued_graph.values()}
    assert "ControlNetLoader" in types
    assert "ControlNetApplyAdvanced" in types
    apply = next(
        node
        for node in client.queued_graph.values()
        if node["class_type"] == "ControlNetApplyAdvanced"
    )
    assert apply["inputs"]["strength"] == 0.6
    detailer = next(
        node for node in client.queued_graph.values() if node["class_type"] == "DetailerForEach"
    )
    apply_id = next(
        nid
        for nid, node in client.queued_graph.items()
        if node["class_type"] == "ControlNetApplyAdvanced"
    )
    assert detailer["inputs"]["positive"] == [apply_id, 0]
    assert detailer["inputs"]["negative"] == [apply_id, 1]


@pytest.mark.asyncio
async def test_post_process_hand_drawn_detail_prompt_without_toggle_is_noop():
    """`is_detail_prompt=True` alone isn't enough — the profile also has to
    opt in via `detail_prompt_tile_controlnet` (default False)."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
    )

    await post_process(
        client,
        "hand_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        is_detail_prompt=True,
    )

    types = {node["class_type"] for node in client.queued_graph.values()}
    assert "ControlNetLoader" not in types


@pytest.mark.asyncio
async def test_post_process_hand_drawn_detail_prompt_prefers_live_profile_over_frozen_params():
    """Same "edit the profile, see it on the next tap" reasoning as
    `test_post_process_upscale_prefers_live_profile_over_stale_frozen_params`
    — `detail_prompt_tile_controlnet` re-resolves off the checkpoint's
    *current* profile, not whatever was frozen into `params` at generation
    time, so toggling it while testing takes effect immediately."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="banana.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        detail_prompt_tile_controlnet=False,  # frozen at generation time — since flipped on
    )
    live_profile = ModelProfile(
        match=["banana*"],
        display_name="Banana",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        detail_prompt_tile_controlnet=True,
    )

    await post_process(
        client,
        "hand_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        is_detail_prompt=True,
        profiles=[live_profile],
    )

    types = {node["class_type"] for node in client.queued_graph.values()}
    assert "ControlNetLoader" in types


@pytest.mark.asyncio
async def test_post_process_hand_drawn_tile_controlnet_override_enables_it_over_profile_default():
    """The WebApp's own checkbox (`tile_controlnet_override`) wins over the
    profile's `detail_prompt_tile_controlnet` default, even when the
    profile itself has the toggle off — the whole point of a per-submission
    checkbox is trying it without editing the profile's JSON field first."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        detail_prompt_tile_controlnet=False,
    )

    await post_process(
        client,
        "hand_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        is_detail_prompt=True,
        tile_controlnet_override=True,
    )

    types = {node["class_type"] for node in client.queued_graph.values()}
    assert "ControlNetLoader" in types


@pytest.mark.asyncio
async def test_post_process_hand_drawn_tile_controlnet_override_disables_it_over_profile_default():
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        detail_prompt_tile_controlnet=True,
    )

    await post_process(
        client,
        "hand_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        is_detail_prompt=True,
        tile_controlnet_override=False,
    )

    types = {node["class_type"] for node in client.queued_graph.values()}
    assert "ControlNetLoader" not in types


@pytest.mark.asyncio
async def test_post_process_hand_drawn_tile_controlnet_override_ignored_without_is_detail_prompt():
    """A plain "🖌️ Draw Mask" call never shows the checkbox at all, so
    `tile_controlnet_override` should never even arrive as True for one —
    but defensively, `is_detail_prompt=False` must still win regardless."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
    )

    await post_process(
        client,
        "hand_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        tile_controlnet_override=True,
    )

    types = {node["class_type"] for node in client.queued_graph.values()}
    assert "ControlNetLoader" not in types


@pytest.mark.asyncio
async def test_post_process_hand_drawn_detailer_disable_lora_override_wins_over_profile():
    """The WebApp's own "Disable LoRAs" checkbox wins over whatever the
    image's own frozen `detailer_disable_lora` says — unlike
    `tile_controlnet_override`, this one isn't scoped to
    `is_detail_prompt`, since it's relevant to a plain "🖌️ Draw Mask" call
    too."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        loras=[LoraSpec(name="a.safetensors")],
        detailer_disable_lora=False,
    )

    await post_process(
        client,
        "hand_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        detailer_disable_lora_override=True,
    )

    assert "LoraLoader" not in [n["class_type"] for n in client.queued_graph.values()]


@pytest.mark.asyncio
async def test_post_process_hand_drawn_detailer_disable_lora_override_can_reenable_it():
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        loras=[LoraSpec(name="a.safetensors")],
        detailer_disable_lora=True,
    )

    await post_process(
        client,
        "hand_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        detailer_disable_lora_override=False,
    )

    assert "LoraLoader" in [n["class_type"] for n in client.queued_graph.values()]


@pytest.mark.asyncio
async def test_post_process_hand_drawn_detailer_disable_lora_override_none_keeps_profile_value():
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        loras=[LoraSpec(name="a.safetensors")],
        detailer_disable_lora=True,
    )

    await post_process(
        client,
        "hand_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        detailer_disable_lora_override=None,
    )

    assert "LoraLoader" not in [n["class_type"] for n in client.queued_graph.values()]


@pytest.mark.asyncio
async def test_post_process_fix_drawn_never_reads_detail_prompt_toggle():
    """`is_detail_prompt` only ever means anything for `kind="hand_drawn"`
    — passing it (mistakenly or not) alongside `kind="fix_drawn"` must not
    wire the tile-ControlNet branch into "🩹 Fix Artifact" at all."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        detail_prompt_tile_controlnet=True,
    )

    await post_process(
        client,
        "fix_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        is_detail_prompt=True,
    )

    types = {node["class_type"] for node in client.queued_graph.values()}
    assert "ControlNetLoader" not in types


@pytest.mark.asyncio
async def test_post_process_fix_drawn_never_flags_unchanged():
    """Same reasoning as `hand_drawn` — a freehand-drawn mask has no
    detection-check node (see `build_fix_drawn_mask`), so it's never
    reported as "nothing detected"."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await post_process(client, "fix_drawn", source, "source.png", params, mask_bytes=mask)

    assert result.unchanged is False
    mask_load = next(n for n in client.queued_graph.values() if n["class_type"] == "LoadImageMask")
    assert mask_load["inputs"]["image"] == "mask_source.png"
    detailer = next(n for n in client.queued_graph.values() if n["class_type"] == "DetailerForEach")
    assert detailer["inputs"]["denoise"] == DrawnMaskFixParams().denoise


@pytest.mark.asyncio
async def test_post_process_fix_drawn_logs_whether_anima_lllite_patch_engaged(caplog):
    """The graph itself doesn't make it obvious from the outside whether
    `anima_lllite_inpaint_patch` actually fired for a given run (e.g. a
    stale `full_params` from before a profile added the field, vs. a
    checkpoint that never had it configured) — this log line is what lets
    that be confirmed from the bot's own logs instead of guessing."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    caplog.set_level(logging.INFO, logger="comfytelegram.generation")

    caplog.clear()
    unset_params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )
    await post_process(client, "fix_drawn", source, "source.png", unset_params, mask_bytes=mask)
    assert "skipped (loader='checkpoint', not 'split')" in caplog.text

    caplog.clear()
    engaged_params = GenerationParams(
        checkpoint="anima_unet.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        loader="split",
        anima_lllite_inpaint_patch="anima-lllite-inpainting-v2.safetensors",
        anima_lllite_inpaint_patch_strength=0.8,
    )
    await post_process(client, "fix_drawn", source, "source.png", engaged_params, mask_bytes=mask)
    assert "patch='anima-lllite-inpainting-v2.safetensors'" in caplog.text
    assert "strength=0.8" in caplog.text


@pytest.mark.asyncio
async def test_post_process_fix_drawn_sizes_mask_grow_from_drawn_mask_not_fixed_default():
    """The Anima path used to run every "🩹 Fix Artifact" job through the
    same fixed `DrawnMaskFixParams.mask_grow`/`mask_blur`/`blend` regardless
    of how big the actual drawn mark was — krita-ai-diffusion computes these
    per job from the mark's own bounding-box size instead
    (`_native_fix_mask_params`). A small mark and a huge one on the same
    image size should come out with different `INPAINT_ExpandMask.grow`."""
    source = _solid_png(2000, 2000, (255, 0, 0))
    small_mask = _rect_mask_png(2000, 2000, (975, 975, 1025, 1025))  # 50x50
    huge_mask = _rect_mask_png(2000, 2000, (100, 100, 1900, 1900))  # 1800x1800
    params = GenerationParams(
        checkpoint="anima_unet.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        loader="split",
        anima_lllite_inpaint_patch="anima-lllite-inpainting-v2.safetensors",
        anima_lllite_inpaint_patch_strength=1.0,
    )

    small_client = _StubUploadingComfyClient(source)
    await post_process(
        small_client, "fix_drawn", source, "source.png", params, mask_bytes=small_mask
    )
    small_grow = next(
        n["inputs"]["grow"]
        for n in small_client.queued_graph.values()
        if n["class_type"] == "INPAINT_ExpandMask" and n["inputs"]["blur"] > 0
    )

    huge_client = _StubUploadingComfyClient(source)
    await post_process(huge_client, "fix_drawn", source, "source.png", params, mask_bytes=huge_mask)
    huge_grow = next(
        n["inputs"]["grow"]
        for n in huge_client.queued_graph.values()
        if n["class_type"] == "INPAINT_ExpandMask" and n["inputs"]["blur"] > 0
    )

    assert huge_grow > small_grow
    # Neither should just be DrawnMaskFixParams()'s static fallback default —
    # both jobs' marks differ enough in size from the one krita reference
    # job that default was captured from.
    assert small_grow != DrawnMaskFixParams().mask_grow
    assert huge_grow != DrawnMaskFixParams().mask_grow


def _fix_artifact_override_profile() -> ModelProfile:
    return ModelProfile(
        match=["anima*aesthetic*"],
        display_name="Anima Aesthetic",
        loader="split",
        clip_name="qwen_3_06b_base.safetensors",
        clip_type="stable_diffusion",
        vae_name="qwen_image_vae.safetensors",
        model_sampling_shift=3.0,
        anima_lllite_inpaint_patch="anima-lllite-inpainting-v2.safetensors",
        anima_lllite_inpaint_patch_strength=1.0,
        fix_artifact_checkpoint="anima-base-v1.0.safetensors",
        negative_prompt_prefix="worst quality, low quality",
    )


@pytest.mark.asyncio
async def test_post_process_fix_drawn_uses_fix_artifact_checkpoint_override():
    """A furrytoonmix-generated image's own checkpoint has no inpainting-aware
    path wired — "🩹 Fix Artifact" should switch to whichever profile sets
    `fix_artifact_checkpoint` (Anima Aesthetic) instead, regardless of what
    generated the image."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="furrytoonmix_xlIllustriousV2.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
    )

    await post_process(
        client,
        "fix_drawn",
        source,
        "source.png",
        params,
        mask_bytes=mask,
        profiles=[_fix_artifact_override_profile()],
    )

    unet = next(n for n in client.queued_graph.values() if n["class_type"] == "UNETLoader")
    assert unet["inputs"]["unet_name"] == "anima-base-v1.0.safetensors"
    class_types = [n["class_type"] for n in client.queued_graph.values()]
    assert "CheckpointLoaderSimple" not in class_types
    # positive_prompt is "<profile prefix>, background scenery" (no prefix
    # set on this profile, so just "background scenery") — not blank, and
    # not the original furrytoonmix image's "a fox"; negative comes from
    # the override profile too, not the original image's "blurry".
    texts = {
        n["inputs"]["text"]
        for n in client.queued_graph.values()
        if n["class_type"] == "CLIPTextEncode"
    }
    assert "background scenery" in texts
    assert "worst quality, low quality" in texts
    assert "blurry" not in texts
    assert "a fox" not in texts


@pytest.mark.asyncio
async def test_post_process_fix_drawn_without_override_profile_keeps_own_checkpoint():
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="furrytoonmix_xlIllustriousV2.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
    )

    await post_process(
        client, "fix_drawn", source, "source.png", params, mask_bytes=mask, profiles=[]
    )

    ckpt = next(
        n for n in client.queued_graph.values() if n["class_type"] == "CheckpointLoaderSimple"
    )
    assert ckpt["inputs"]["ckpt_name"] == "furrytoonmix_xlIllustriousV2.safetensors"


@pytest.mark.asyncio
async def test_post_process_fix_drawn_anima_own_checkpoint_without_override_still_gets_prompt():
    """No profile sets fix_artifact_checkpoint (so no override_base matches),
    but this image's own checkpoint already has loader='split' and
    anima_lllite_inpaint_patch set — build_fix_drawn_mask's routing check
    only looks at those two fields, so it still routes to
    _build_anima_fix_drawn_mask regardless of the missing override. That
    pipeline documents it expects a non-blank positive prompt; the old
    unconditional `positive_prompt=""` fallback would have silently
    violated that."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="anima_unet.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        loader="split",
        clip_name="qwen_3_06b_base.safetensors",
        vae_name="qwen_image_vae.safetensors",
        anima_lllite_inpaint_patch="anima-lllite-inpainting-v2.safetensors",
    )

    await post_process(
        client, "fix_drawn", source, "source.png", params, mask_bytes=mask, profiles=[]
    )

    texts = {
        n["inputs"]["text"]
        for n in client.queued_graph.values()
        if n["class_type"] == "CLIPTextEncode"
    }
    assert "" not in texts
    assert "a fox" not in texts


@pytest.mark.asyncio
async def test_post_process_fix_drawn_clears_positive_prompt():
    """The original positive prompt describes the whole scene, including
    whatever the user just drew a mask over to remove — conditioning the
    inpaint on it steers the model toward a nicer version of the exact
    content being removed instead of erasing it, so `fix_drawn` must not
    forward it into the graph's `CLIPTextEncode`."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt="blurry"
    )

    await post_process(client, "fix_drawn", source, "source.png", params, mask_bytes=mask)

    encodes = [n for n in client.queued_graph.values() if n["class_type"] == "CLIPTextEncode"]
    texts = {n["inputs"]["text"] for n in encodes}
    assert "a fox" not in texts
    assert "" in texts
    assert "blurry" in texts


@pytest.mark.asyncio
async def test_post_process_fix_drawn_requires_mask_bytes():
    source = _solid_png(10, 10, (255, 0, 0))
    client = _StubUploadingComfyClient(source)
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    with pytest.raises(ValueError):
        await post_process(client, "fix_drawn", source, "source.png", params)


def test_to_post_process_base_carries_only_the_relevant_fields():
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        seed=42,
        steps=25,
        cfg=6.5,
        clip_skip=-2,
        loras=[LoraSpec(name="a.safetensors", strength_model=0.8, strength_clip=1.0)],
    )

    base = _to_post_process_base(params)

    assert base.checkpoint == "ckpt.safetensors"
    assert base.positive_prompt == "a fox"
    assert base.negative_prompt == "blurry"
    assert base.clip_skip == -2
    assert base.loras == params.loras
    # PostProcessBaseParams doesn't carry seed/steps/cfg/etc at all — the
    # post-processing stage re-resolves those itself via
    # UpscaleParams/FaceDetailerParams instead of inheriting the original run's.
    assert not hasattr(base, "seed")
    assert not hasattr(base, "steps")
    assert not hasattr(base, "cfg")


def test_to_post_process_base_carries_split_loader_fields():
    """Without this, a post-processing pass on a split-architecture (e.g.
    Anima) generation would silently fall back to loader="checkpoint" and
    try to load the UNET filename through CheckpointLoaderSimple."""
    params = GenerationParams(
        checkpoint="anima-aesthetic-v1.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        loader="split",
        clip_name="qwen_3_06b_base.safetensors",
        clip_type="stable_diffusion",
        vae_name="qwen_image_vae.safetensors",
        model_sampling_shift=3.0,
    )

    base = _to_post_process_base(params)

    assert base.loader == "split"
    assert base.clip_name == "qwen_3_06b_base.safetensors"
    assert base.clip_type == "stable_diffusion"
    assert base.vae_name == "qwen_image_vae.safetensors"
    assert base.model_sampling_shift == 3.0


def test_to_post_process_base_carries_tile_controlnet_fields():
    """Without this, a checkpoint with a tile ControlNet configured would
    lose it on every post-processing pass since build_upscale only sees
    PostProcessBaseParams, not the original GenerationParams."""
    params = GenerationParams(
        checkpoint="illustriousXL_v10.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        tile_controlnet_strength=0.55,
    )

    base = _to_post_process_base(params)

    assert base.tile_controlnet == "xinsir_tile_sdxl.safetensors"
    assert base.tile_controlnet_strength == 0.55


def test_to_post_process_base_carries_anima_lllite_inpaint_patch_fields():
    """Without this, "🩹 Fix Artifact" on an Anima checkpoint with the patch
    configured would lose it, since build_fix_drawn_mask only sees
    PostProcessBaseParams, not the original GenerationParams."""
    params = GenerationParams(
        checkpoint="anima-aesthetic-v1.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        loader="split",
        anima_lllite_inpaint_patch="anima-lllite-inpainting-v2.safetensors",
        anima_lllite_inpaint_patch_strength=0.8,
    )

    base = _to_post_process_base(params)

    assert base.anima_lllite_inpaint_patch == "anima-lllite-inpainting-v2.safetensors"
    assert base.anima_lllite_inpaint_patch_strength == 0.8


def test_to_post_process_base_carries_upscale_denoise():
    params = GenerationParams(
        checkpoint="illustriousXL_v10.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        upscale_denoise=0.5,
    )

    base = _to_post_process_base(params)

    assert base.upscale_denoise == 0.5


def test_to_post_process_base_carries_detailer_denoise():
    params = GenerationParams(
        checkpoint="banana_splitz_xxl.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        detailer_denoise=0.15,
    )

    base = _to_post_process_base(params)

    assert base.detailer_denoise == 0.15


def test_to_post_process_base_carries_detailer_cfg_and_steps():
    params = GenerationParams(
        checkpoint="banana_splitz_xxl.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        detailer_cfg=4.0,
        detailer_steps=30,
    )

    base = _to_post_process_base(params)

    assert base.detailer_cfg == 4.0
    assert base.detailer_steps == 30


def test_to_post_process_base_carries_detailer_disable_lora():
    params = GenerationParams(
        checkpoint="banana_splitz_xxl.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        detailer_disable_lora=True,
    )

    base = _to_post_process_base(params)

    assert base.detailer_disable_lora is True


@pytest.mark.asyncio
async def test_generate_overrides_force_batch_size_regardless_of_profile_default():
    """ "/stream" passes `overrides={"batch_size": 1}` to force single-image
    generations no matter what the checkpoint's own profile defaults to —
    verify that wins over `defaults.batch_size=4` end to end."""
    profile = ModelProfile(
        match=["*ckpt*"], display_name="X", defaults=ProfileDefaults(batch_size=4)
    )
    client = _StubComfyClient()

    images = await generate(
        client, "ckpt.safetensors", "a fox", profile, overrides={"batch_size": 1}
    )

    assert len(images) == 1
    assert images[0].full_params.batch_size == 1


# --- VRAM-aware batch clamp -----------------------------------------------------


def test_max_safe_batch_matches_the_measured_4090_limit():
    """Live-bisected on this install (ComfyUI 0.43, cudaMallocAsync): with
    ~21.5GB free the KSampler took 96×1024² and OOMed at 112 — a ~115MP
    ceiling. At the calibrated 250MB/MP the clamp sits at 79, safely below
    the real OOM; the old 2000MB/MP folklore would have stopped at 10."""
    stats = {"devices": [{"vram_free": 21_500_000_000, "vram_total": 25_257_050_112}]}
    assert generation._max_safe_batch(stats, 1024, 1024, 250) == 79
    assert generation._max_safe_batch(stats, 1024, 1024, 2000) == 10
    # with the model already loaded (~15.4GB free), the measured-good
    # 48×1024² must pass unclamped
    loaded = {"devices": [{"vram_free": 15_394_997_040}]}
    assert generation._max_safe_batch(loaded, 1024, 1024, 250) == 55


def test_max_safe_batch_reads_vram_free_not_the_allocator_pool():
    """On a `cudaMallocAsync` ComfyUI (this install), `torch_vram_*` only
    tracks a tiny allocator pool (~200MB on a 24GB card) — reading it would
    clamp every batch to 1. `vram_free` is the real device number;
    `torch_vram_free` is only a fallback for builds lacking `vram_free`."""
    real = {"devices": [{"vram_free": 15_000_000_000, "torch_vram_free": 124_000_000}]}
    assert generation._max_safe_batch(real, 1024, 1024, 250) == 54
    fallback = {"devices": [{"torch_vram_free": 15_000_000_000}]}
    assert generation._max_safe_batch(fallback, 1024, 1024, 250) == 54


def test_max_safe_batch_scales_with_resolution_and_uses_the_roomiest_device():
    stats = {
        "devices": [
            {"vram_free": 2_000_000_000},  # nearly-full second GPU
            {"vram_free": 15_000_000_000},
        ]
    }
    # Half the pixels → half the marginal cost → double the fit (14 = 2×7
    # lands exactly here, though floors can shave one off elsewhere).
    assert generation._max_safe_batch(stats, 512, 1024, 2000) == 2 * 7
    # Less free VRAM than the reserve leaves only a batch of one.
    assert (
        generation._max_safe_batch({"devices": [{"vram_free": 500_000_000}]}, 1024, 1024, 2000) == 1
    )


def test_max_safe_batch_none_without_usable_vram_numbers():
    """CPU-only ComfyUI or an unexpected payload shape: the clamp must bow
    out (None) rather than guess."""
    assert generation._max_safe_batch({"devices": []}, 1024, 1024, 2000) is None
    assert generation._max_safe_batch({}, 1024, 1024, 2000) is None
    assert generation._max_safe_batch({"devices": [{"type": "cpu"}]}, 1024, 1024, 2000) is None
    # malformed entries must be skipped, not crash the generation
    assert generation._max_safe_batch({"devices": ["cuda:0"]}, 1024, 1024, 2000) is None
    # `bool` is an `int` subclass — a JSON `true` is not a VRAM number
    assert (
        generation._max_safe_batch({"devices": [{"torch_vram_free": True}]}, 10, 10, 2000) is None
    )


def test_max_safe_batch_none_for_a_nonsensical_size():
    """width/height ≤ 0 (a hand-edited profile default) would divide by a
    zero marginal cost."""
    stats = {"devices": [{"vram_free": 15_000_000_000}]}
    assert generation._max_safe_batch(stats, 0, 1024, 2000) is None
    assert generation._max_safe_batch(stats, 1024, -8, 2000) is None


class _StubStatsComfyClient(_StubComfyClient):
    """`_StubComfyClient` plus `get_system_stats`, for the batch-clamp tests."""

    def __init__(self, stats: dict) -> None:
        super().__init__()
        self._stats = stats

    async def get_system_stats(self) -> dict:
        return self._stats


class _StubFailingStatsComfyClient(_StubComfyClient):
    async def get_system_stats(self) -> dict:
        raise RuntimeError("connection reset")


def _queued_batch_size(graph: dict) -> int:
    latent = next(n for n in graph.values() if n["class_type"] == "EmptyLatentImage")
    return latent["inputs"]["batch_size"]


@pytest.mark.asyncio
async def test_generate_clamps_the_queued_batch_and_notes_it():
    """A batch bigger than the GPU can sample is queued at the estimated max
    and the user is told — instead of walking into `Allocation on device`.
    The images' metadata keeps the *requested* batch size, so "🔁 Generate
    Again" re-runs the user's own request (re-clamped at that moment)."""
    client = _StubStatsComfyClient({"devices": [{"vram_free": 4_000_000_000}]})
    notes: list[str] = []

    async def on_note(note: str) -> None:
        notes.append(note)

    images = await generate(
        client,
        "ckpt.safetensors",
        "a fox",
        None,
        overrides={"batch_size": 16},
        on_note=on_note,
    )

    # default 250MB/MP: 1 + floor((4000 - 1024) / 262.144) = 12
    assert _queued_batch_size(client.queued_graph) == 12
    assert len(notes) == 1
    assert "16→12" in notes[0]
    assert images[0].full_params.batch_size == 16


@pytest.mark.asyncio
async def test_generate_uses_the_profiles_batch_vram_mb_per_mp():
    """A profile that knows its model is cheaper (SD1.5-class ~800MB/MP)
    gets a higher clamp than the conservative default."""
    profile = ModelProfile(match=["*ckpt*"], display_name="X", batch_vram_mb_per_mp=800)
    client = _StubStatsComfyClient({"devices": [{"vram_free": 15_000_000_000}]})

    await generate(client, "ckpt.safetensors", "a fox", profile, overrides={"batch_size": 16})

    # 1 + floor((15000 - 1024) / (800 * 1024*1024/1e6)) = 17 ≥ 16, i.e. no
    # clamp and no note at all.
    assert _queued_batch_size(client.queued_graph) == 16


@pytest.mark.asyncio
async def test_generate_never_clamps_on_a_failed_system_stats_call():
    """A broken estimate must not silently override the requested batch."""
    client = _StubFailingStatsComfyClient()
    notes: list[str] = []

    async def on_note(note: str) -> None:
        notes.append(note)

    await generate(
        client, "ckpt.safetensors", "a fox", None, overrides={"batch_size": 16}, on_note=on_note
    )

    assert _queued_batch_size(client.queued_graph) == 16
    assert notes == []


@pytest.mark.asyncio
async def test_generate_skips_the_stats_call_for_a_batch_of_one():
    """The clamp only matters for batches — a single image must not pay a
    /system_stats round-trip."""

    class _NoStatsClient(_StubComfyClient):
        stats_called = False

        async def get_system_stats(self) -> dict:
            self.stats_called = True
            return {"devices": [{"torch_vram_free": 0}]}

    client = _NoStatsClient()
    await generate(client, "ckpt.safetensors", "a fox", None, overrides={"batch_size": 1})
    assert not client.stats_called


@pytest.mark.asyncio
async def test_repeat_clamps_a_fresh_seed_rerun():
    """ "🔁 Generate Again" re-runs the requested batch (metadata kept it at
    16 even though the last run clamped) and gets clamped itself to the VRAM
    free *now*."""
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        batch_size=16,
    )
    client = _StubStatsComfyClient({"devices": [{"vram_free": 2_000_000_000}]})

    await repeat(client, params)

    # default 250MB/MP: 1 + floor((2000 - 1024) / 262.144) = 4
    assert _queued_batch_size(client.queued_graph) == 4


@pytest.mark.asyncio
async def test_frozen_seed_rerun_never_clamps_the_batch():
    """ "🎨 Paint Regions"/"🦴 Pose strength…" re-runs reproduce image k by
    re-running the *whole batch* on the same seed and keeping slice k — a
    clamped batch draws different noise (and can drop slice k entirely), so
    those callers pass `clamp_batch=False` and must not even hit
    /system_stats."""
    client = _StubStatsComfyClient({"devices": [{"vram_free": 100_000_000}]})
    stats_calls = 0

    async def counting_stats() -> dict:
        nonlocal stats_calls
        stats_calls += 1
        return {"devices": [{"vram_free": 100_000_000}]}

    client.get_system_stats = counting_stats  # type: ignore[method-assign]
    params = GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        batch_size=16,
    )

    await repeat(client, params, seed=42, clamp_batch=False)

    assert stats_calls == 0
    assert _queued_batch_size(client.queued_graph) == 16


@pytest.mark.asyncio
async def test_post_process_fix_drawn_uses_fix_artifact_prompt_overrides():
    """When a profile sets the fix-artifact-only prompts, the removal pass
    uses those rather than the profile's generation prefixes — and still
    appends "background scenery"."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    profile = _fix_artifact_override_profile()
    profile.positive_prompt_prefix = "generation only"
    profile.negative_prompt_prefix = "generation negative"
    profile.fix_artifact_positive_prefix = "removal quality tags"
    profile.fix_artifact_negative_prefix = "removal negative"
    params = GenerationParams(
        checkpoint="furrytoonmix_xlIllustriousV2.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
    )

    await post_process(
        client, "fix_drawn", source, "source.png", params, mask_bytes=mask, profiles=[profile]
    )

    texts = [
        n["inputs"]["text"]
        for n in client.queued_graph.values()
        if n["class_type"] == "CLIPTextEncode"
    ]
    assert "removal quality tags, background scenery" in texts
    assert "removal negative" in texts
    assert not any("generation only" in t for t in texts)


@pytest.mark.asyncio
async def test_post_process_fix_drawn_falls_back_to_generation_prefixes():
    """Without the fix-artifact-only prompts set, the removal pass keeps
    using the profile's normal prefixes — the previous behaviour."""
    source = _solid_png(10, 10, (255, 0, 0))
    mask = _solid_mask_png(10, 10, 255)
    client = _StubUploadingComfyClient(source)
    profile = _fix_artifact_override_profile()
    profile.positive_prompt_prefix = "generation only"
    profile.negative_prompt_prefix = "generation negative"
    params = GenerationParams(
        checkpoint="furrytoonmix_xlIllustriousV2.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
    )

    await post_process(
        client, "fix_drawn", source, "source.png", params, mask_bytes=mask, profiles=[profile]
    )

    texts = [
        n["inputs"]["text"]
        for n in client.queued_graph.values()
        if n["class_type"] == "CLIPTextEncode"
    ]
    assert "generation only, background scenery" in texts
    assert "generation negative" in texts


@pytest.mark.asyncio
async def test_add_sticker_outline_pads_only_the_edges_the_outline_needs():
    """`GrowMask` cannot grow past the canvas, so the outline pass uploads the
    source with transparent margin — but only on the edges the grown border
    would be clipped by, plus the room the source's own aspect ratio drags
    along. The paste must stay mask-less — pasting through the alpha would
    premultiply the RGB and square the alpha (the sticker halo bug)."""
    canvas = Image.new("RGBA", (200, 120), (0, 0, 0, 0))
    # touches the left and bottom edges; 20px of canvas left above it, 140 right
    canvas.paste(Image.new("RGBA", (60, 100), (200, 120, 40, 128)), (0, 20))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    source = buf.getvalue()

    out = io.BytesIO()
    Image.new("RGBA", (225, 135), (255, 255, 255, 255)).save(out, format="PNG")
    client = _StubUploadingComfyClient(out.getvalue())
    uploaded: list[bytes] = []
    original_upload = client.upload_image

    async def capture(data, **kwargs):
        uploaded.append(data)
        return await original_upload(data, **kwargs)

    client.upload_image = capture
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await generation.add_sticker_outline(client, source, "source.png", params, 10)

    (sent,) = uploaded
    padded = Image.open(io.BytesIO(sent))
    # the subject's bbox is (0, 20, 60, 120): only left and bottom are short of
    # the growth room (13 = 10px of border + 3px of opening slack), and the
    # canvas then grows top and right too to hold the 5:3 ratio at 225x135
    assert generation._outline_padding(Image.open(io.BytesIO(source)), 10) == (19, 1, 6, 14)
    assert padded.size == (225, 135)
    assert padded.getbbox() == (19, 21, 79, 121)
    assert padded.getpixel((18, 71)) == (0, 0, 0, 0)  # the new margin is transparent
    assert padded.getpixel((49, 71)) == (200, 120, 40, 128)  # not (100,60,20,64)
    load = next(n for n in client.queued_graph.values() if n["class_type"] == "LoadImage")
    assert load["inputs"]["image"] == "sticker_source.png"
    assert result.full_params is params
    assert extract_metadata(result.data)["kind"] == "outline"


def test_outline_padding_keeps_the_openings_safety_band():
    """The margin on a clipped edge is the geometric shortfall *plus* the graph
    opening's safety band — `sticker_outline_opening`'s `kernel_size // 2` — so
    the finished border doesn't end flush with the canvas boundary, where a
    rounding in the growth or in the 0.16 threshold would drop its outer row.
    Pinned to absolute numbers as well as to the helper, so neither one can
    drift silently. A subject with room everywhere, and a source with no pixel
    at the growth alpha (which grows no outline at all), both get nothing."""
    edge_to_edge = Image.new("RGBA", (40, 40), (200, 120, 40, 255))  # spans the canvas
    for outline_px, margin in ((4, 3), (16, 3), (128, 9)):
        _, kernel = sticker_outline_opening(outline_px)
        assert kernel // 2 == margin
        need = outline_px + margin
        assert generation._outline_padding(edge_to_edge, outline_px) == (need, need, need, need)

    roomy = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    roomy.paste(Image.new("RGBA", (40, 40), (200, 120, 40, 255)), (30, 30))
    assert generation._outline_padding(roomy, 16) == (0, 0, 0, 0)

    empty = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    assert generation._outline_padding(empty, 4) == (0, 0, 0, 0)


def test_outline_padding_grows_the_canvas_at_the_sources_ratio():
    """The framing is not negotiable: growing one axis only leaves the sticker
    square and `crop_transparent_margins` (which locks onto the ratio it is
    handed) with a framing nobody asked for — a live 4096×4166 outline was the
    report. So the growth is the smallest enlargement of the source's own
    reduced ratio that covers both axes' shortfalls, and the room that drags
    along is split across that axis' edges."""
    square = Image.new("RGBA", (4096, 4096), (0, 0, 0, 0))
    square.paste(Image.new("RGBA", (1900, 3796), (200, 120, 40, 255)), (1100, 300))
    # Medium (0.015 of the shorter side) on a 4096px side = 61px of border,
    # +9px of opening slack: only the bottom edge is short, by 70px
    left, top, right, bottom = generation._outline_padding(square, 61)
    assert (left, top, right, bottom) == (35, 0, 35, 70)
    assert (4096 + left + right, 4096 + top + bottom) == (4166, 4166)

    # a non-square bucket: 1216x832, subject flush at the bottom, 16px short.
    # gcd 32 -> the reduced pair is 38x26, so the canvas moves in 38x26 steps:
    # 32 steps is the source itself, 33 (1254x858) is the first that fits
    wide = Image.new("RGBA", (1216, 832), (0, 0, 0, 0))
    wide.paste(Image.new("RGBA", (600, 732), (200, 120, 40, 255)), (300, 100))
    left, top, right, bottom = generation._outline_padding(wide, 13)
    new_w, new_h = 1216 + left + right, 832 + top + bottom
    assert (new_w, new_h) == (1254, 858)
    assert (new_w // 38, new_h // 26) == (33, 33)
    assert new_w * 832 == new_h * 1216  # the exact same ratio, not a close one


def test_outline_padding_does_not_quadruple_a_coprime_canvas():
    """ComfyUI's buckets are multiples of 8, so their reduced ratio pair is
    small and the exact-ratio lock costs a handful of px. An arbitrary
    uploaded RGBA edit can be coprime (1000x999), where the exact-ratio step is
    the whole image: a 7px shortfall would double both axes and quadruple what
    `GrowMask` has to dilate. The guard takes a canvas a fraction of a percent
    off the ratio instead of paying four times the pixels for exactness."""
    frame = Image.new("RGBA", (1000, 999), (0, 0, 0, 0))
    frame.paste(Image.new("RGBA", (700, 999), (200, 120, 40, 255)), (150, 0))
    padding = generation._outline_padding(frame, 4)  # 4px of border + 3px of band
    assert padding == (7, 7, 7, 7)
    new_w, new_h = 1000 + padding[0] + padding[2], 999 + padding[1] + padding[3]
    assert (new_w, new_h) == (1014, 1013)  # not 2000x1998
    assert abs(new_w / new_h - 1000 / 999) / (1000 / 999) < 5e-5


@pytest.mark.asyncio
async def test_remove_background_carries_the_source_params_and_tags_the_result():
    """The cutout result keeps the source's `full_params` so its own
    keyboard (upscale, download, the outline pass) still works."""
    client = _StubUploadingComfyClient(_solid_png(8, 8, (0, 0, 255)))
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await generation.remove_background(
        client, _solid_png(8, 8, (0, 0, 0)), "s.png", params
    )

    assert result.full_params is params
    assert extract_metadata(result.data)["kind"] == "cutout"
    assert "RemoveBackground" in {n["class_type"] for n in client.queued_graph.values()}


@pytest.mark.asyncio
async def test_kontext_edit_downscales_large_source_to_a_1mp_bucket():
    """A 4x-upscaled source must reach ComfyUI at ~1MP — past that Kontext
    tiles the scene into repeated copies instead of editing it."""
    source = _solid_png(4096, 2731, (255, 0, 0))
    client = _StubUploadingComfyClient(_solid_png(8, 8, (0, 0, 255)))
    uploaded: list[bytes] = []
    original_upload = client.upload_image

    async def capture(data, **kwargs):
        uploaded.append(data)
        return await original_upload(data, **kwargs)

    client.upload_image = capture
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await generation.kontext_edit(
        client,
        source,
        "source.png",
        params,
        "make it night",
        files=generation.KontextModelFiles(unet="k.st", clip_l="l.st", t5xxl="t5.st", vae="ae.st"),
        params=generation.KontextParams(steps=20, guidance=2.5),
    )

    (sent,) = uploaded
    assert Image.open(io.BytesIO(sent)).size == (1248, 832)
    latent = next(
        n for n in client.queued_graph.values() if n["class_type"] == "EmptySD3LatentImage"
    )
    assert (latent["inputs"]["width"], latent["inputs"]["height"]) == (1248, 832)
    assert result.full_params is params
    assert extract_metadata(result.data)["kind"] == "kontext"


def test_kontext_crop_box_grows_a_small_mark_to_a_native_resolution_neighborhood():
    """Kontext only matches what it can see, so a crop smaller than ~1024
    source px must be grown to that floor instead of being upscaled to the
    bucket — real context at real pixels beats a zoomed, blurred window on
    a sliver of the object."""
    box = generation._kontext_crop_box((1800, 1900, 2001, 2101), (4096, 4096))
    assert box[2] - box[0] >= 1024
    assert box[3] - box[1] >= 1024
    # The mark itself (and its padding) stays inside, and the box stays
    # centered on it rather than sliding to an image corner.
    assert box[0] <= 1730 and box[1] <= 1830 and box[2] >= 2071 and box[3] >= 2171
    assert box[0] >= 0 and box[2] <= 4096 and box[1] >= 0 and box[3] <= 4096


def test_kontext_crop_box_takes_the_whole_axis_when_the_image_is_smaller():
    assert generation._kontext_crop_box((100, 100, 200, 200), (800, 700)) == (0, 0, 800, 700)


def test_kontext_crop_box_anchors_a_corner_mark_flush_with_the_edges():
    # Mark painted into the corner: the grown box must still cover the
    # corner itself, not just be a 1024 square somewhere near it.
    box = generation._kontext_crop_box((0, 0, 150, 150), (4096, 4096))
    assert box[0] == 0 and box[1] == 0
    assert box[2] - box[0] >= 1024 and box[3] - box[1] >= 1024


def test_kontext_mask_at_source_size_resamples_a_mismatched_mask():
    """A mask that came back at the display copy's dimensions while the
    source was re-fetched at full size (or vice versa) must be resampled
    into the source's coordinate space before the bbox/stitch math runs."""
    mask = _rect_mask_png(1000, 750, (700, 150, 800, 250))
    normalized = generation._kontext_mask_at_source_size(_solid_png(2000, 1500, (0, 0, 0)), mask)
    assert Image.open(io.BytesIO(normalized)).size == (2000, 1500)
    # The mark lands where the same painting on a full-size canvas would
    # (within the resample's edge blend).
    normalized_bbox = generation._mask_bbox(normalized)
    reference_bbox = generation._mask_bbox(_rect_mask_png(2000, 1500, (1400, 300, 1600, 500)))
    assert all(abs(a - b) <= 2 for a, b in zip(normalized_bbox, reference_bbox))
    # An already-matching mask passes through untouched.
    same = _rect_mask_png(2000, 1500, (1400, 300, 1600, 500))
    assert generation._kontext_mask_at_source_size(_solid_png(2000, 1500, (0, 0, 0)), same) is same


@pytest.mark.asyncio
async def test_kontext_edit_painted_with_a_half_res_mask_still_edits_the_right_spot():
    source = _solid_png(2000, 1500, (255, 0, 0))
    mask = _rect_mask_png(1000, 750, (700, 150, 800, 250))
    client = _StubUploadingComfyClient(_solid_png(1024, 1024, (0, 255, 0)))
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await generation.kontext_edit(
        client,
        source,
        "source.png",
        params,
        "make it red leather",
        files=generation.KontextModelFiles(unet="k.st", clip_l="l.st", t5xxl="t5.st", vae="ae.st"),
        params=generation.KontextParams(steps=20, guidance=2.5),
        mask_png=mask,
    )

    image = Image.open(io.BytesIO(result.data))
    assert image.size == (2000, 1500)
    assert image.getpixel((1500, 400)) == (0, 255, 0)  # the mark, in source coords
    assert image.getpixel((100, 100)) == (255, 0, 0)


@pytest.mark.asyncio
async def test_kontext_edit_painted_crops_to_the_mask_and_stitches_it_back():
    """A painted-region edit must ship only the mask's padded crop (at the
    bucket size that crop's own aspect ratio picks) and come back at the
    source's full size — the painted area showing the edit, everything
    outside it pixel-identical. That's the whole point of crop-and-stitch:
    a small mark on a big source gets the model's full ~1MP budget instead
    of a thumbnail's share of it."""
    source = _solid_png(2000, 1500, (255, 0, 0))
    mask = _rect_mask_png(2000, 1500, (1400, 300, 1600, 500))
    client = _StubUploadingComfyClient(_solid_png(1024, 1024, (0, 255, 0)))
    uploaded: list[bytes] = []
    original_upload = client.upload_image

    async def capture(data, **kwargs):
        uploaded.append(data)
        return await original_upload(data, **kwargs)

    client.upload_image = capture
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    result = await generation.kontext_edit(
        client,
        source,
        "source.png",
        params,
        "make it red leather",
        files=generation.KontextModelFiles(unet="k.st", clip_l="l.st", t5xxl="t5.st", vae="ae.st"),
        params=generation.KontextParams(steps=20, guidance=2.5),
        mask_png=mask,
    )

    # bbox 201x201 + 0.35 padding → 341x341, grown to the 1024px native
    # minimum (clamped at the right edge) → the square 1024x1024 bucket.
    (sent,) = uploaded
    assert Image.open(io.BytesIO(sent)).size == (1024, 1024)
    latent = next(
        n for n in client.queued_graph.values() if n["class_type"] == "EmptySD3LatentImage"
    )
    assert (latent["inputs"]["width"], latent["inputs"]["height"]) == (1024, 1024)

    image = Image.open(io.BytesIO(result.data))
    assert image.size == (2000, 1500)
    assert image.getpixel((1500, 400)) == (0, 255, 0)  # inside the painted area: edited
    assert image.getpixel((1560, 460)) == (0, 255, 0)  # grown past the mask edge: still edited
    assert image.getpixel((100, 100)) == (255, 0, 0)  # outside the crop: untouched
    assert extract_metadata(result.data)["kind"] == "kontext"


@pytest.mark.asyncio
async def test_kontext_edit_painted_with_an_empty_mask_falls_back_to_the_whole_image():
    source = _solid_png(1200, 900, (255, 0, 0))
    mask = _solid_mask_png(1200, 900, 0)
    client = _StubUploadingComfyClient(_solid_png(8, 8, (0, 0, 255)))
    uploaded: list[bytes] = []
    original_upload = client.upload_image

    async def capture(data, **kwargs):
        uploaded.append(data)
        return await original_upload(data, **kwargs)

    client.upload_image = capture
    params = GenerationParams(
        checkpoint="ckpt.safetensors", positive_prompt="a fox", negative_prompt=""
    )

    await generation.kontext_edit(
        client,
        source,
        "source.png",
        params,
        "make it night",
        files=generation.KontextModelFiles(unet="k.st", clip_l="l.st", t5xxl="t5.st", vae="ae.st"),
        params=generation.KontextParams(steps=20, guidance=2.5),
        mask_png=mask,
    )

    # The whole-image path, not a crop: the full frame scaled to its bucket.
    (sent,) = uploaded
    assert Image.open(io.BytesIO(sent)).size == (1184, 880)


def _cutout_png(
    width: int,
    height: int,
    box: tuple[int, int, int, int] | None,
    extra: tuple[tuple[int, int, int, int], int] | None = None,
) -> bytes:
    """A transparent RGBA PNG with one filled rectangle (`box`, PIL's
    `(x0, y0, x1, y1)`) — the shape of a ✂️ Remove BG result: subject in the
    middle, dead transparent canvas around it. `box=None` is a fully
    transparent canvas; `extra` adds a second `(box, alpha)` rectangle for
    tests that need a soft or faint region."""
    from PIL import ImageDraw

    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    if box is not None:
        draw.rectangle(box, fill=(255, 0, 0, 255))
    if extra is not None:
        draw.rectangle(extra[0], fill=(255, 0, 0, extra[1]))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _crop_params() -> GenerationParams:
    return GenerationParams(
        checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
    )


def test_crop_transparent_margins_cuts_the_canvas_but_not_the_ratio():
    """The whole point of the button: the empty border goes away, the source's
    aspect ratio stays. A square subject in a 16:9 frame has to grow its box
    sideways rather than shrink it — measured: bbox (400,300,701,601), flush,
    grown from 301x301 to 16:9 = 535x301."""
    result = generation.crop_transparent_margins(
        _cutout_png(1600, 900, (400, 300, 700, 600)), "cut.png", _crop_params()
    )

    assert result is not None
    image = Image.open(io.BytesIO(result.data))
    assert image.size == (535, 301)
    assert abs(image.width / image.height - 1600 / 900) < 0.01
    assert image.width < 1600 and image.height < 900
    assert image.mode == "RGBA"


def test_crop_transparent_margins_cuts_flush_and_keeps_the_subject_centred():
    """No breathing room around the subject: the box ends on its outermost
    pixel, flush on the axis the ratio locks, with the leftover canvas split
    evenly on the other axis. A percentage margin here re-adds the dead border
    the button exists to remove and shrinks the subject again in the 512px
    Telegram square, so flush is the behaviour, not an oversight."""
    result = generation.crop_transparent_margins(
        _cutout_png(1600, 900, (400, 300, 700, 600)), "cut.png", _crop_params()
    )
    assert result is not None

    image = Image.open(io.BytesIO(result.data))
    bbox = image.getchannel("A").getbbox()
    assert bbox == (117, 0, 418, 301)
    # flush on the binding axis, and the slack on the other axis is symmetric
    assert bbox[1] == 0 and bbox[3] == image.height
    assert bbox[0] == image.width - bbox[2]
    # centred: the subject's centre and the canvas' centre agree to a pixel
    assert abs((bbox[0] + bbox[2]) / 2 - image.width / 2) <= 1
    assert abs((bbox[1] + bbox[3]) / 2 - image.height / 2) <= 1


def test_crop_transparent_margins_ignores_a_faint_alpha_halo():
    """A stray alpha-3 pixel across the canvas must not hold the crop open:
    the threshold below `CROP_ALPHA_THRESHOLD` counts as empty, or the button
    would cut nothing at all on a soft-edged cutout."""
    with_halo = generation.crop_transparent_margins(
        _cutout_png(1600, 900, (400, 300, 700, 600), extra=((1500, 800, 1502, 802), 3)),
        "cut.png",
        _crop_params(),
    )

    assert with_halo is not None
    assert Image.open(io.BytesIO(with_halo.data)).size == (535, 301)


def _soft_cutout_png(
    size: tuple[int, int],
    box: tuple[int, int, int, int],
    fringe: tuple[int, int, int, int] | None = None,
    *,
    fringe_alpha: int = 40,
    subject_alpha: int = 255,
    haze: int = 0,
    specks: tuple[tuple[tuple[int, int, int, int], int], ...] = (),
) -> bytes:
    """A cutout the way BiRefNet actually leaves one — `build_bg_removal` joins
    its soft matte through unthresholded: `fringe` is a low-alpha ring around
    the solid subject, `haze` an invisible low alpha over the whole frame, and
    `specks` a sequence of `(box, alpha)` elsewhere in it. `ImageDraw` writes
    pixels rather than compositing them, so the fringe goes down first and the
    subject is painted over its middle: what survives is the ring."""
    from PIL import ImageDraw

    im = Image.new("RGBA", size, (255, 0, 0, haze) if haze else (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    if fringe is not None:
        draw.rectangle(fringe, fill=(255, 0, 0, fringe_alpha))
    draw.rectangle(box, fill=(255, 0, 0, subject_alpha))
    for speck, alpha in specks:
        draw.rectangle(speck, fill=(255, 255, 255, alpha))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _crop_size(image: bytes) -> tuple[int, int] | None:
    """The size "🔲 Crop" would produce, None for its 'nothing to cut' answer."""
    result = generation.crop_transparent_margins(image, "cut.png", _crop_params())
    return None if result is None else Image.open(io.BytesIO(result.data)).size


def test_crop_transparent_margins_ignores_birefnet_haze_and_specks():
    """BiRefNet's matte is never cleanly zero, and nothing in the graph
    thresholds it: every cutout carries an invisible haze of alpha ~10-60 over
    the whole frame, plus the odd stray speck. That is *above*
    `CROP_ALPHA_THRESHOLD`, so the frame-wide box is the haze rather than the
    subject — the crop kept most of the frame, and once the aspect lock had to
    fit that inflated box the button reported "nothing to crop" on an image with
    visible margin on all four sides. The box is anchored on the solid core
    instead, so the crop is as tight as on a clean cutout."""
    clean = _crop_size(_cutout_png(1600, 900, (400, 300, 700, 600)))
    hazy = _crop_size(_soft_cutout_png((1600, 900), (400, 300, 700, 600), haze=10))
    specked = _crop_size(
        _soft_cutout_png(
            (1600, 900),
            (400, 300, 700, 600),
            specks=(((20, 20, 40, 40), 30), ((1560, 860, 1580, 880), 30)),
        )
    )

    assert clean == (535, 301)
    assert hazy == clean
    assert specked == clean


def test_crop_transparent_margins_keeps_the_subjects_own_soft_edge():
    """Anchoring on the core must not mean cropping to it: an antialiased edge
    right at the subject — alpha 40 here, above the crop threshold and well
    below solid — stays in the crop even while haze covers the rest of the
    frame. The window is applied spatially, and the alpha level inside it only
    tightens as far as the haze forces."""
    assert _crop_size(
        _soft_cutout_png((1600, 900), (400, 300, 700, 600), fringe=(380, 280, 720, 620), haze=10)
    ) == (606, 341)


def test_crop_transparent_margins_keeps_a_faint_edge_within_the_allowance():
    """A fainter edge (alpha 20, below the ladder's 32) inside the fringe
    allowance is still the subject — and one far-away speck must not be what
    forces the stricter level and drops it."""
    faint = _crop_size(
        _soft_cutout_png(
            (1600, 900),
            (400, 300, 700, 600),
            fringe=(360, 260, 740, 640),
            fringe_alpha=20,
        )
    )
    faint_and_specked = _crop_size(
        _soft_cutout_png(
            (1600, 900),
            (400, 300, 700, 600),
            fringe=(380, 280, 720, 620),
            fringe_alpha=20,
            specks=(((1500, 800, 1502, 802), 9),),
        )
    )

    assert faint == (677, 381)
    assert faint_and_specked == (606, 341)


def test_crop_transparent_margins_cuts_a_soft_edge_past_the_allowance():
    """The allowance is how much of a soft tail still counts as the subject: a
    tail reaching past it presses the window at every alpha level, so the core
    allowance, so the core
    is all that survives and the *whole* tail goes — not just the part past the
    allowance, because a box anchored on a box has nothing to trim against.
    That cliff is what the connected-component entry in TODO exists to remove,
    and it sits right at the allowance: a tail 45px out (the allowance itself)
    is kept and costs nothing, a tail 60px out costs all 60px."""
    assert _crop_size(
        _soft_cutout_png(
            (1600, 900),
            (400, 300, 700, 600),
            fringe=(340, 240, 760, 660),
            fringe_alpha=20,
        )
    ) == (535, 301)
    assert _crop_size(
        _soft_cutout_png(
            (1600, 900),
            (400, 300, 700, 600),
            fringe=(355, 255, 745, 645),
            fringe_alpha=20,
        )
    ) == (695, 391)


def test_crop_transparent_margins_keeps_a_subject_at_the_canvas_edge():
    """A soft edge that legitimately runs to the canvas border is not
    contamination: a window edge that *is* the canvas edge cannot be pressed,
    so the alpha level stays loose and the edge survives the haze."""
    assert _crop_size(
        _soft_cutout_png((1600, 900), (40, 300, 340, 600), (0, 260, 340, 640), haze=10)
    ) == (677, 381)


def test_crop_transparent_margins_falls_back_to_the_core_under_dense_haze():
    """Haze at or above every level of the ladder presses the window at all of
    them, so the core is the only box left that is certainly subject: the crop
    tightens to it rather than following the haze out to the window's edge."""
    assert _crop_size(_soft_cutout_png((1600, 900), (400, 300, 700, 600), haze=100)) == (535, 301)
    # and the same when the ladder *lands* on its strictest level rather than
    # falling through it: haze at 50 is visible to levels 8 and 32 — that is
    # what makes it press them — and at 64 it disappears along with the edge at
    # 40, which is too faint to survive that level either, so the core is left
    assert _crop_size(
        _soft_cutout_png(
            (1600, 900), (400, 300, 700, 600), (380, 280, 720, 620), fringe_alpha=40, haze=50
        )
    ) == (535, 301)


def test_crop_transparent_margins_cuts_a_sticker_that_spans_one_axis():
    """The real failure, from a comfytelegram_sticker_ output: an outlined
    sticker is binary-alpha and ⭕ Outline pads exactly the shortfall, so the
    silhouette ends up nearly flush along one axis — the user's file spanned
    4009 of 4096 vertically with ~100px of visible margin left and right. The
    2% margin this used to add around the subject (80px there) pushed the box
    past the canvas, so the button answered "nothing to crop" on an image with
    margin on all four sides. Flush, the box is the subject's own extent grown
    to the source ratio, and it cuts."""
    cropped = generation.crop_transparent_margins(
        _soft_cutout_png((1024, 1024), (95, 44, 952, 1012)), "sticker.png", _crop_params()
    )
    assert cropped is not None

    image = Image.open(io.BytesIO(cropped.data))
    assert image.size == (969, 969)
    bbox = image.getchannel("A").getbbox()
    assert bbox == (56, 0, 914, 969)  # flush top and bottom, slack split sideways
    assert abs(bbox[0] - (image.width - bbox[2])) <= 1


def test_crop_transparent_margins_without_a_solid_core_falls_back():
    """A subject that never reaches the solid level (a wholly soft cutout, or a
    BiRefNet run that found nothing but haze) has no core to anchor a window on,
    so it keeps the plain low-alpha box: the fix changes nothing there rather
    than inventing a subject."""
    soft_only = _soft_cutout_png((1600, 900), (400, 300, 700, 600), subject_alpha=60, haze=10)
    with Image.open(io.BytesIO(soft_only)) as im:
        anchored = generation._subject_bbox(im.convert("RGBA"))

    assert anchored == (0, 0, 1600, 900)  # the frame-wide box, as before
    assert _crop_size(soft_only) is None


@pytest.mark.parametrize(
    "image, expected",
    [
        # nothing above the crop threshold anywhere
        (_cutout_png(1600, 900, None), "empty"),
        # BiRefNet found no subject and left its haze: that boxes as the whole
        # canvas, but it is residue, not a subject filling the frame
        (
            _soft_cutout_png((1600, 900), (400, 300, 700, 600), subject_alpha=60, haze=10),
            "empty",
        ),
        # the same verdict for a wash too dense for the alpha ladder to shed:
        # no core anywhere and content over every edge is residue either way
        (_cutout_png(1600, 900, None, extra=((0, 0, 1599, 899), 100)), "empty"),
        # a wholly soft subject that still has an edge inside the frame is a
        # subject, and it is the lock that ran out of room
        (
            _soft_cutout_png((1600, 900), (600, 0, 1000, 899), subject_alpha=40),
            "tight",
        ),
        # a subject the aspect lock cannot frame any tighter
        (_cutout_png(1600, 900, (0, 0, 1599, 899)), "tight"),
    ],
)
def test_crop_block_reason_names_the_dead_end(image, expected):
    """The two None answers get different replies, so which one it is has to be
    right: 'nothing to frame' on an image with a subject in it is as wrong as
    'fills the frame' on an empty one."""
    assert generation.crop_block_reason(image) == expected


@pytest.mark.parametrize(
    "box, fringe, specks, expected",
    [
        # a 1px core (`ImageDraw.rectangle` corners are inclusive): the
        # allowance falls back to its floor rather than to 0
        ((800, 450, 800, 450), None, (), (800, 450, 801, 451)),
        # core flush with the canvas edge: the window clamps, it does not invert
        ((0, 300, 299, 599), None, (), (0, 300, 300, 600)),
        # a core covering the frame: no spare room to judge against, box as is
        ((0, 0, 1599, 899), None, (), (0, 0, 1600, 900)),
        # haze over everything but a core: the core's ring is the subject
        ((400, 300, 700, 600), (380, 280, 720, 620), (), (380, 280, 721, 621)),
        # known limit, pinned: a speck at *solid* alpha counts as core, so it
        # widens the box — see the TODO about a connected-component box
        (
            (400, 300, 700, 600),
            None,
            (((1560, 860, 1579, 879), 200),),
            (400, 300, 1580, 880),
        ),
    ],
)
def test_subject_bbox_anchors_on_the_core(box, fringe, specks, expected):
    image = _soft_cutout_png((1600, 900), box, fringe, haze=10, specks=specks)
    with Image.open(io.BytesIO(image)) as im:
        assert generation._subject_bbox(im.convert("RGBA")) == expected


def test_subject_bbox_is_none_without_any_alpha():
    with Image.open(io.BytesIO(_cutout_png(1600, 900, None))) as im:
        assert generation._subject_bbox(im.convert("RGBA")) is None


@pytest.mark.parametrize(
    "size, bbox",
    [
        # the extremes of what a BiRefNet mask can leave behind: a near-line
        # subject, a subject pinned to an edge, both orientations
        ((1600, 900), (533, 0, 800, 1)),
        ((900, 1600), (0, 533, 1, 800)),
        ((1600, 900), (0, 0, 1, 700)),
        ((1024, 1024), (1023, 1023, 1024, 1024)),
        ((1344, 1824), (200, 1500, 1100, 1700)),
    ],
)
def test_crop_transparent_margins_ratio_holds_on_both_axes(size, bbox):
    """Not just the axis that gets grown: a floor on the grown side leaves the
    *other* axis off by up to `width/height` px (1.44px for the 1px-tall
    subject in a 16:9 canvas), which is why the growth rounds instead. Both
    axes have to stay within a pixel of the source ratio, or the crop quietly
    changes the shape of the frame."""
    width, height = size

    box = generation._aspect_locked_crop_box(size, bbox)

    assert box is not None
    box_w, box_h = box[2] - box[0], box[3] - box[1]
    assert abs(box_w / box_h - width / height) < 1 / box_h
    assert abs(box_h / box_w - height / width) < 1 / box_w


@pytest.mark.parametrize(
    "box, extra",
    [
        # nothing but transparency: no subject to crop to
        (None, None),
        # subject already fills the frame: the box is the whole canvas
        ((0, 0, 1599, 899), None),
        # full-height subject in a 16:9 frame: trimming the sides would
        # change the ratio, so an aspect-locked crop can do nothing here
        ((600, 0, 1000, 899), None),
    ],
)
def test_crop_transparent_margins_declines_when_there_is_nothing_to_cut(box, extra):
    """None, not a duplicate of the source: the caller turns it into a
    "nothing to crop" note instead of sending the same image twice."""
    assert (
        generation.crop_transparent_margins(
            _cutout_png(1600, 900, box, extra), "c.png", _crop_params()
        )
        is None
    )


def test_crop_transparent_margins_keeps_soft_edges_and_tags_the_result():
    """A semi-transparent edge survives at its own alpha (a plain box crop, so
    nothing premultiplies anything), and the result still carries the source's
    params so its own post-processing keyboard keeps working."""
    result = generation.crop_transparent_margins(
        _cutout_png(1600, 900, (400, 300, 700, 600), extra=((701, 300, 740, 600), 128)),
        "cut.png",
        _crop_params(),
    )
    assert result is not None

    image = Image.open(io.BytesIO(result.data))
    alpha_histogram = image.getchannel("A").histogram()
    assert alpha_histogram[0] and alpha_histogram[128] and alpha_histogram[255]
    metadata = extract_metadata(result.data)
    assert metadata["kind"] == "crop"
    assert metadata["params"]["positive_prompt"] == "a fox"
