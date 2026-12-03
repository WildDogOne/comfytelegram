import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from comfytelegram.handlers import _flatten_sticker, sticker_message


def _webp_bytes(*, transparent: bool) -> bytes:
    """A real (tiny) WebP like Telegram hands back for a sticker: a red
    square, optionally on a transparent field."""
    image = Image.new(
        "RGBA" if transparent else "RGB",
        (16, 16),
        (255, 255, 255, 0) if transparent else (255, 255, 255),
    )
    for x in range(4, 12):
        for y in range(4, 12):
            image.putpixel((x, y), (255, 0, 0, 255))
    out = io.BytesIO()
    image.save(out, format="WEBP")
    return out.getvalue()


def _settings_mock() -> MagicMock:
    return MagicMock(allowed_user_ids=None)


def _sticker_update_mock(
    *, chat_id: int = 1, user_id: int = 1, is_animated: bool = False, is_video: bool = False
) -> tuple[MagicMock, AsyncMock]:
    sticker = MagicMock(file_id="sticker-file", is_animated=is_animated, is_video=is_video)
    message = AsyncMock()
    message.sticker = sticker
    message.caption = None
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = chat_id
    update.effective_user.id = user_id
    return update, message


def _context_mock(
    *, checkpoint: str | None = "ckpt.safetensors", sticker_bytes: bytes = b""
) -> MagicMock:
    context = MagicMock()
    context.chat_data = {}
    storage = MagicMock()
    storage.get_checkpoint.return_value = checkpoint
    client = AsyncMock()
    context.bot_data = {"settings": _settings_mock(), "storage": storage, "comfy_client": client}
    tg_file = AsyncMock()
    tg_file.download_as_bytearray.return_value = bytearray(sticker_bytes)
    context.bot = AsyncMock()
    context.bot.get_file.return_value = tg_file
    return context


def test_flatten_sticker_composites_transparency_onto_white():
    flat = _flatten_sticker(_webp_bytes(transparent=True))
    image = Image.open(io.BytesIO(flat))
    assert image.format == "PNG"
    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 255, 255)  # the transparent field is now white
    red, green, blue = image.getpixel(
        (8, 8)
    )  # the sticker itself survives (lossy WebP shifts it a bit)
    assert red > 200 and green < 60 and blue < 60


def test_flatten_sticker_leaves_opaque_bytes_untouched():
    data = _webp_bytes(transparent=False)
    assert _flatten_sticker(data) is data


@pytest.mark.asyncio
async def test_sticker_message_sends_both_derived_prompts_with_generate_buttons():
    update, message = _sticker_update_mock()
    context = _context_mock(sticker_bytes=_webp_bytes(transparent=True))

    with (
        patch("comfytelegram.handlers.analyze_tags", new=AsyncMock(return_value="1girl, outdoors")),
        patch(
            "comfytelegram.handlers.analyze_caption_deep",
            new=AsyncMock(return_value=("a girl outside", "blurry")),
        ),
    ):
        await sticker_message(update, context)

    context.bot.get_file.assert_awaited_once_with("sticker-file")
    analyzed = context.bot_data["storage"]
    assert analyzed.store_derived_prompt.call_count == 2
    negative_args = [call.args[-1] for call in analyzed.store_derived_prompt.call_args_list]
    assert "blurry" in negative_args

    texts = [call.args[0] for call in message.reply_text.await_args_list]
    assert any(t.startswith("🏷️ WD14 tags:\n1girl, outdoors") for t in texts)
    assert any(
        t.startswith("💬 Qwen-VL caption (deep):\na girl outside")
        and "🚫 Suggested negative:\nblurry" in t
        for t in texts
    )


@pytest.mark.asyncio
async def test_sticker_message_analyzes_the_white_flattened_copy():
    update, _message = _sticker_update_mock()
    context = _context_mock(sticker_bytes=_webp_bytes(transparent=True))

    tags = AsyncMock(return_value="1girl")
    with (
        patch("comfytelegram.handlers.analyze_tags", new=tags),
        patch(
            "comfytelegram.handlers.analyze_caption_deep",
            new=AsyncMock(return_value=("a girl", "")),
        ),
    ):
        await sticker_message(update, context)

    analyzed_bytes = tags.await_args.args[0]
    image = Image.open(io.BytesIO(analyzed_bytes))
    assert image.format == "PNG"
    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.asyncio
async def test_sticker_message_declines_animated_stickers():
    update, message = _sticker_update_mock(is_animated=True)
    context = _context_mock()

    await sticker_message(update, context)

    assert any(
        "animated or video sticker" in call.args[0] for call in message.reply_text.await_args_list
    )
    context.bot.get_file.assert_not_called()


@pytest.mark.asyncio
async def test_sticker_message_can_set_the_pose():
    """/pose waiting + a sticker upload: the flattened copy goes to the pose
    flow and no analysis runs."""
    update, _message = _sticker_update_mock()
    context = _context_mock(sticker_bytes=_webp_bytes(transparent=True))
    context.chat_data["awaiting_pose"] = {0: True}

    with patch("comfytelegram.handlers._set_pose_from_image", new=AsyncMock()) as pose_from_image:
        await sticker_message(update, context)

    pose_from_image.assert_awaited_once()
    pose_bytes = pose_from_image.await_args.args[3]
    assert Image.open(io.BytesIO(pose_bytes)).mode == "RGB"  # flattened, detector-ready
    context.bot_data["storage"].store_derived_prompt.assert_not_called()
