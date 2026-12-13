""" "🎨 Paint Regions": the editor meta and starting mask
(`_paint_regions_meta`/`_paint_regions_initial_mask`), opening it from the
keyboard, recovering the seed (`_txt2img_seed`), and the submitted
painting turning into a regional generation (`_run_paint_regions_job`, via
`_process_one_inpaint_job`)."""

import io
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from test_detail_prompt import _callback_update, _context

from comfytelegram.comfy_client import ComfyUIError
from comfytelegram.generation import GeneratedImage
from comfytelegram.handlers import (
    AGAIN_CALLBACK_PREFIX,
    PAINT_REGIONS_CALLBACK_KIND,
    PAINT_REGIONS_JOB_KIND,
    _deserialize_generation_params,
    _paint_regions_initial_mask,
    _paint_regions_meta,
    _process_one_inpaint_job,
    _send_and_store_bot_result,
    _serialize_generation_params,
    _txt2img_seed,
    postprocess_callback,
)
from comfytelegram.png_metadata import build_metadata, embed_metadata
from comfytelegram.profiles import LoraDefault, ModelProfile
from comfytelegram.regional import painted_regions
from comfytelegram.storage import Storage
from comfytelegram.workflows import GenerationParams, RegionSpec

_PROFILE = ModelProfile(
    match=["*"],
    display_name="p",
    positive_prompt_prefix="masterpiece",
    loras=[LoraDefault(name="chars/marlow.safetensors", default_enabled=False)],
)


@pytest.fixture
def storage(tmp_path: Path) -> Storage:
    s = Storage(tmp_path / "state.sqlite3")
    yield s
    s.close()


def _params(**kw) -> GenerationParams:
    fields = {
        "checkpoint": "ckpt.safetensors",
        "positive_prompt": "masterpiece, 2boys, cuddling",
        "negative_prompt": "lowres",
        "raw_positive_prompt": "2boys, cuddling",
        "raw_negative_prompt": "lowres",
        "width": 64,
        "height": 48,
    }
    fields.update(kw)
    return GenerationParams(**fields)


def _png(pixels: np.ndarray, *, graph: dict | None = None) -> bytes:
    info = PngInfo()
    if graph is not None:
        info.add_text("prompt", json.dumps(graph))
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG", pnginfo=info)
    return out.getvalue()


def _left_painting(width=64, height=48, cols=20) -> bytes:
    pixels = np.zeros((height, width), dtype=np.uint8)
    pixels[:, :cols] = 255
    return _png(pixels)


def _white(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("L")) >= 128


# --- opening the editor ----------------------------------------------------------


def test_meta_prefills_a_plain_prompt_as_the_whole_image(storage):
    meta = _paint_regions_meta(_params(), storage, 1, 7, [_PROFILE])

    assert meta["mode"] == "regions"
    assert (meta["positive"], meta["negative"]) == ("2boys, cuddling", "lowres")
    assert meta["regions"] == ["", ""]
    assert "64×48" in meta["readonly"]["text"]
    assert [lora["name"] for lora in meta["loras"]] == ["chars/marlow"]


def test_meta_splits_a_regional_prompt_back_into_its_parts(storage):
    params = _params(raw_positive_prompt="2boys, park\n[left] red hair\n[right] black hair")

    meta = _paint_regions_meta(params, storage, 1, None, [_PROFILE])

    assert meta["positive"] == "2boys, park"
    assert meta["regions"] == ["red hair", "black hair"]


def test_meta_bakes_each_region_s_artist_in_and_drops_the_aspect_tag(storage):
    """The editor is where the user edits the prompt, so it gets the artist the
    image was actually drawn with — each region's own, back in its own box —
    and no `<ar:…>`, which this flow ignores anyway (the size is the source
    image's, as the editor's readonly note says). The stored region prompts
    carry the global prompt in front of them, as `resolve_generation_params`
    stores them, which is why the region boxes must not pair against the
    global pick."""
    params = _params(
        raw_positive_prompt="2boys, <ra>, <ar:2:3>\n[left] red hair, <ra>\n[right] black hair",
        positive_prompt="masterpiece, 2boys, wlop",
        regions=[
            RegionSpec("left", "masterpiece, 2boys, wlop, red hair, fuf", 0.0, 0.0, 0.5, 1.0),
            RegionSpec("right", "masterpiece, 2boys, wlop, black hair", 0.5, 0.0, 0.5, 1.0),
        ],
        random_artists=["wlop", "fuf"],
    )

    meta = _paint_regions_meta(params, storage, 1, None, [_PROFILE])

    assert meta["positive"] == "2boys, wlop"
    assert meta["regions"] == ["red hair, fuf", "black hair"]


def test_meta_bakes_the_artist_in_the_profile_s_spelling(storage):
    """Same knob as everywhere else an `<ra>` artist is written: a profile
    trained on raw tag strings gets the booru spelling back in its own editor."""
    profile = ModelProfile(match=["*"], display_name="p", artist_tag_underscores=True)
    params = _params(
        raw_positive_prompt="2boys, <ra>",
        positive_prompt="masterpiece, 2boys, kurose makoto",
        random_artists=["kurose_makoto"],
    )

    meta = _paint_regions_meta(params, storage, 1, None, [profile])

    assert meta["positive"] == "2boys, kurose_makoto"


def test_initial_mask_is_the_left_half_or_the_first_region():
    source = _png(np.zeros((40, 100, 3), dtype=np.uint8))

    left = _white(_paint_regions_initial_mask(source, None))
    assert left.shape == (40, 100)
    assert left[:, :50].all() and not left[:, 50:].any()

    # A painted image opens with its own painting, scaled to the source
    # (which may since have been upscaled).
    painted, rest = painted_regions(_left_painting(), "a", "b", 64, 48)
    assert _white(_paint_regions_initial_mask(source, painted))[:, :25].all()
    assert not _white(_paint_regions_initial_mask(source, rest))[:, :25].any()


@pytest.mark.asyncio
async def test_button_opens_the_editor_as_a_regions_job(storage):
    storage.store_pending_result("abc", 1, "file", "a.png", _serialize_generation_params(_params()))
    update, _query = _callback_update(f"pp:{PAINT_REGIONS_CALLBACK_KIND}:abc")
    context = _context(storage)
    context.bot_data["settings"] = MagicMock(allowed_user_ids=None, inpaint_relay_url="https://r")

    with patch("comfytelegram.handlers._open_mask_editor", new=AsyncMock()) as open_editor:
        await postprocess_callback(update, context)
        kwargs = open_editor.await_args.kwargs
        mask = await kwargs["initial_mask_for"](_png(np.zeros((10, 20, 3), dtype=np.uint8)))

    assert kwargs["job_kind"] == PAINT_REGIONS_JOB_KIND
    assert kwargs["meta_overrides"]["mode"] == "regions"
    assert _white(mask)[:, :10].all() and not _white(mask)[:, 10:].any()


@pytest.mark.asyncio
async def test_button_without_a_relay_says_so(storage):
    storage.store_pending_result("abc", 1, "file", "a.png", _serialize_generation_params(_params()))
    update, query = _callback_update(f"pp:{PAINT_REGIONS_CALLBACK_KIND}:abc")

    await postprocess_callback(update, _context(storage))

    query.message.reply_text.assert_awaited_once_with("Mask drawing isn't configured on this bot.")


# --- the seed --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_seed_comes_from_a_txt2img_graph_only():
    pixels = np.zeros((4, 4), dtype=np.uint8)
    txt2img = {
        "1": {"class_type": "EmptyLatentImage", "inputs": {}},
        "2": {"class_type": "KSampler", "inputs": {"seed": 1234}},
    }
    upscale = {"2": {"class_type": "KSampler", "inputs": {"seed": 99}}}
    client = MagicMock(get_image_bytes=AsyncMock(return_value=_png(pixels, graph=txt2img)))
    pending = {"filename": "a.png", "file_id": "f"}

    assert await _txt2img_seed(client, MagicMock(), pending) == 1234
    client.get_image_bytes.return_value = _png(pixels, graph=upscale)
    assert await _txt2img_seed(client, MagicMock(), pending) is None
    client.get_image_bytes.side_effect = ComfyUIError("gone")
    assert await _txt2img_seed(client, MagicMock(), pending) is None


def _telegram_bot(data: bytes) -> MagicMock:
    bot = MagicMock()
    bot.get_file = AsyncMock(
        return_value=MagicMock(download_as_bytearray=AsyncMock(return_value=bytearray(data)))
    )
    return bot


@pytest.mark.asyncio
async def test_an_imported_file_gives_its_seed_back_from_its_own_chunks():
    """A re-imported "📥 Download file" PNG is Telegram-only: ComfyUI may not
    have it, so the seed comes from the document itself."""
    pixels = np.zeros((4, 4), dtype=np.uint8)
    txt2img = {
        "1": {"class_type": "EmptyLatentImage", "inputs": {}},
        "2": {"class_type": "KSampler", "inputs": {"seed": 1234}},
    }
    client = MagicMock(get_image_bytes=AsyncMock(side_effect=AssertionError("not ComfyUI's")))
    pending = {"filename": "tgonly_a.png", "file_id": "doc"}

    bot = _telegram_bot(_png(pixels, graph=txt2img))
    assert await _txt2img_seed(client, bot, pending) == 1234
    bot.get_file.assert_awaited_once_with("doc")

    # No ComfyUI graph left: our own chunk counts, if it says txt2img.
    def own_chunk(kind):
        params = _serialize_generation_params(_params())
        return embed_metadata(
            _png(pixels), build_metadata(params=params, kind=kind, filename="a.png", seed=55)
        )

    assert await _txt2img_seed(client, _telegram_bot(own_chunk("txt2img")), pending) == 55
    assert await _txt2img_seed(client, _telegram_bot(own_chunk("upscale")), pending) is None
    # A photo-type edit: re-encoded to JPEG, no chunks at all.
    jpeg = io.BytesIO()
    Image.new("RGB", (4, 4)).save(jpeg, "JPEG")
    assert await _txt2img_seed(client, _telegram_bot(jpeg.getvalue()), pending) is None


# --- the submission --------------------------------------------------------------


async def _submit(
    storage,
    result: dict,
    *,
    profiles=(_PROFILE,),
    seed=1234,
    noise_index=None,
    source_batch_size=1,
):
    source = _params(batch_size=source_batch_size, sampler_name="euler_ancestral", clip_skip=-2)
    storage.store_pending_result(
        "abc", 42, "file", "a.png", _serialize_generation_params(source), noise_index
    )
    application = MagicMock()
    application.bot.send_message = AsyncMock(return_value=AsyncMock())
    application.bot_data = {"profiles": list(profiles)}
    settings = MagicMock(inpaint_relay_url="https://r", telegram_bot_token="t", allowed_user_ids=())
    job = {
        "token": "tok",
        "chat_id": 42,
        "message_thread_id": 9,
        "result_id": "abc",
        "kind": PAINT_REGIONS_JOB_KIND,
    }

    async def fake_generate(*args, regions, overrides, **kwargs):
        # Echo back what it was asked for, the way generate() resolves it.
        params = _params(regions=regions, **overrides)
        return [
            GeneratedImage(data=b"img", filename=f"o{i}.png", full_params=params, noise_index=i)
            for i in range(params.batch_size)
        ]

    with (
        patch(
            "comfytelegram.handlers._relay_poll_result",
            new=AsyncMock(return_value={"init_data": "x", **result}),
        ),
        patch(
            "comfytelegram.handlers.validate_webapp_init_data",
            return_value={"user": json.dumps({"id": 42})},
        ),
        patch("comfytelegram.handlers._relay_delete_job", new=AsyncMock()),
        patch("comfytelegram.handlers._txt2img_seed", new=AsyncMock(return_value=seed)),
        patch("comfytelegram.handlers.generate", new=AsyncMock(side_effect=fake_generate)) as gen,
        patch("comfytelegram.handlers._send_and_store_bot_result", new=AsyncMock()) as send,
    ):
        await _process_one_inpaint_job(application, settings, storage, MagicMock(), job)
    return gen, send, application.bot.send_message


@pytest.mark.asyncio
async def test_a_painting_generates_with_the_painted_side_and_its_inverse(storage):
    gen, send, send_message = await _submit(
        storage,
        {
            "mask": _left_painting(),
            "positive": "2boys, cuddling",
            "negative": "bad hands",
            "region_prompts": ["red hair", "black hair"],
        },
    )

    args, kwargs = gen.await_args.args, gen.await_args.kwargs
    assert args[1:3] == ("ckpt.safetensors", "2boys, cuddling")
    assert "bad hands" in kwargs["extra_negative_prompt"]
    painted, rest = kwargs["regions"]
    assert (painted.prompt, painted.invert_mask) == ("red hair", False)
    assert (rest.prompt, rest.invert_mask) == ("black hair", True)
    assert painted.mask_png == rest.mask_png
    # The painted-over image's whole batch again: same seed, size and
    # sampling settings — nothing smaller reproduces its noise.
    assert kwargs["overrides"] == {
        "width": 64,
        "height": 48,
        "seed": 1234,
        "batch_size": 1,
        "steps": 30,
        "cfg": 7.0,
        "sampler_name": "euler_ancestral",
        "scheduler": "normal",
        "clip_skip": -2,
    }
    assert kwargs["raw_positive_prompt"] == "2boys, cuddling\n[left] red hair\n[right] black hair"
    send.assert_awaited_once()
    assert send.await_args.kwargs["message_thread_id"] == 9
    assert send_message.await_args.args[1].startswith("Done — same seed")
    assert storage.list_inpaint_jobs() == []


@pytest.mark.asyncio
async def test_a_painting_drops_the_prompt_directives_in_its_region_fields(storage):
    """The two region boxes go straight into a region's own `CLIPTextEncode`,
    so every prompt directive has to come out of them — and the editor
    prefills those boxes from the prompt *as typed*, so a tag written only on
    the global line turns up in a region box anyway. `<ra>` is never rolled
    here (this re-run reproduces an image that already has its artist), and
    `<ar:…>` would be pointless: the run keeps the painted image's size."""
    gen, _, _ = await _submit(
        storage,
        {
            "mask": _left_painting(),
            "positive": "2boys, <ra>",
            "negative": "bad hands, <ra>",
            "region_prompts": ["red hair, <ra>, <ar:3:2>", "black hair, <ar:16:9>"],
        },
    )

    args, kwargs = gen.await_args.args, gen.await_args.kwargs
    assert "<ra>" not in args[2]
    assert "<ra>" not in kwargs["extra_negative_prompt"]
    painted, rest = kwargs["regions"]
    assert painted.prompt == "red hair"
    assert rest.prompt == "black hair"
    # The source image's own size, untouched by a tag in either box.
    assert (kwargs["overrides"]["width"], kwargs["overrides"]["height"]) == (64, 48)
    # Kept in the copy shown as typed, like `<lora:…>`.
    assert "<ra>" in kwargs["raw_positive_prompt"]


@pytest.mark.asyncio
async def test_without_a_seed_the_run_rolls_a_fresh_one(storage):
    gen, _send, _msg = await _submit(
        storage,
        {"mask": _left_painting(), "positive": "x", "region_prompts": ["a", "b"]},
        seed=None,
    )

    assert gen.await_args.kwargs["overrides"] == {"width": 64, "height": 48}


@pytest.mark.asyncio
async def test_an_empty_painting_is_refused_without_generating(storage):
    gen, _send, send_message = await _submit(
        storage,
        {"mask": _png(np.zeros((48, 64), dtype=np.uint8)), "region_prompts": ["a", "b"]},
    )

    gen.assert_not_awaited()
    assert "not none or all of it" in send_message.await_args.args[1]


@pytest.mark.asyncio
async def test_unknown_names_are_dropped_with_a_warning_and_known_loras_kept(storage):
    gen, _send, send_message = await _submit(
        storage,
        {
            "mask": _left_painting(),
            "positive": "2boys $nobody",
            "region_prompts": ["<lora:marlow:0.7> red hair", "<lora:missing> black hair"],
        },
    )

    warnings = [call.args[1] for call in send_message.await_args_list]
    assert any("$nobody" in text for text in warnings)
    assert any("<lora:missing>" in text for text in warnings)
    painted, rest = gen.await_args.kwargs["regions"]
    assert [lora.name for lora in painted.loras] == ["chars/marlow.safetensors"]
    assert rest.loras == [] and "missing" not in rest.prompt


@pytest.mark.asyncio
async def test_generate_again_rerolls_the_painting_at_the_normal_batch_size(storage):
    storage.set_override_fields(42, "ckpt.safetensors", {"batch_size": 4})
    gen, _send, send_message = await _submit(
        storage,
        {"mask": _left_painting(), "positive": "x", "region_prompts": ["a", "b"]},
    )

    assert gen.await_args.kwargs["overrides"]["batch_size"] == 1
    assert "tries 4 new one(s)" in send_message.await_args.args[1]
    button = send_message.await_args.kwargs["reply_markup"].inline_keyboard[0][0]
    snapshot_id = button.callback_data.removeprefix(AGAIN_CALLBACK_PREFIX)
    snapshot = _deserialize_generation_params(
        storage.get_generation_snapshot(snapshot_id)["params"]
    )
    assert snapshot.batch_size == 4
    # Serialization never keeps the seed, so Generate Again always rerolls —
    # but the painting itself comes along.
    assert snapshot.seed is None
    assert [region.invert_mask for region in snapshot.regions] == [False, True]
    assert snapshot.regions[0].mask_png


@pytest.mark.asyncio
async def test_painting_over_a_later_batch_image_reruns_its_batch_and_keeps_it(storage):
    """Image 3 of a batch of 4 is slice 2 of every noise draw that batch made
    — only the whole batch again reproduces it, and only its slice is sent."""
    gen, send, _msg = await _submit(
        storage,
        {"mask": _left_painting(), "positive": "x", "region_prompts": ["a", "b"]},
        noise_index=2,
        source_batch_size=4,
    )

    assert gen.await_args.kwargs["overrides"]["batch_size"] == 4
    assert gen.await_args.kwargs["auto_region_loras"] is False
    send.assert_awaited_once()
    assert send.await_args.args[3].filename == "o2.png"


@pytest.mark.asyncio
async def test_bot_results_store_their_noise_index(storage):
    bot = MagicMock()
    bot.send_photo = AsyncMock(return_value=MagicMock(photo=[MagicMock(file_id="f")]))
    image = GeneratedImage(
        data=_png(np.zeros((4, 4), dtype=np.uint8)),
        filename="o.png",
        full_params=_params(),
        noise_index=3,
    )

    result_id = await _send_and_store_bot_result(bot, 42, storage, image)

    assert storage.get_pending_result(result_id)["noise_index"] == 3
