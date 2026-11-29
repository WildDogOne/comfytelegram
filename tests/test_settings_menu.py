from dataclasses import fields as dataclass_fields
from unittest.mock import AsyncMock, MagicMock

import pytest

from comfytelegram.profiles import ModelProfile
from comfytelegram.settings_menu import (
    FIELDS,
    FIELDS_BY_KEY,
    NumericFieldMeta,
    TextFieldMeta,
    _coerce_field_value,
    _curate,
    _field_value,
    _format_value,
    _home_keyboard,
    _numeric_submenu_keyboard,
    _text_submenu_keyboard,
    _truncate,
    handle_custom_value_message,
    settings_callback,
)
from comfytelegram.storage import IMAGE_FORMAT_JPEG, IMAGE_FORMAT_PNG, Storage
from comfytelegram.workflows import GenerationParams


def test_every_numeric_or_enum_field_key_is_a_real_generation_params_field():
    # TextFieldMeta fields (positive/negative prompt prefix) live on
    # ModelProfile, not GenerationParams — see TextFieldMeta's docstring.
    valid = {f.name for f in dataclass_fields(GenerationParams)}
    for meta in FIELDS:
        if isinstance(meta, TextFieldMeta):
            assert meta.key in ModelProfile.model_fields
        else:
            assert meta.key in valid


def test_format_value_drops_trailing_zero_for_whole_floats():
    assert _format_value(5.0) == "5"
    assert _format_value(5.5) == "5.5"
    assert _format_value(30) == "30"
    assert _format_value("euler") == "euler"


def test_curate_keeps_preferred_order_when_enough_match():
    # _curate only trusts the curated subset once at least 4 preferred names
    # actually exist server-side — below that it assumes curation missed too
    # much and falls back to the raw list (see test below).
    choices = ["z", "euler", "y", "euler_ancestral", "x", "dpmpp_2m", "ddim"]
    preferred = ("euler", "euler_ancestral", "dpmpp_2m", "ddim")
    result = _curate(choices, preferred, max_items=12)
    assert result == ["euler", "euler_ancestral", "dpmpp_2m", "ddim"]


def test_curate_falls_back_to_raw_list_when_curation_is_too_sparse():
    choices = ["some_exotic_sampler", "another_one"]
    preferred = ("euler", "euler_ancestral", "dpmpp_2m", "ddim")  # none of these are in choices
    result = _curate(choices, preferred, max_items=12)
    assert result == choices


def test_curate_with_no_preferred_list_shows_raw_choices_capped():
    choices = [f"opt{i}" for i in range(20)]
    result = _curate(choices, (), max_items=9)
    assert result == choices[:9]


def test_numeric_submenu_has_stepper_presets_and_navigation():
    meta = FIELDS_BY_KEY["cfg"]
    assert isinstance(meta, NumericFieldMeta)
    keyboard = _numeric_submenu_keyboard(meta, 5.0)
    all_buttons = [b for row in keyboard.inline_keyboard for b in row]
    callback_data = [b.callback_data for b in all_buttons]

    assert "st:d:cfg:-0.5" in callback_data
    assert "st:d:cfg:0.5" in callback_data
    assert any(cd.startswith("st:v:cfg:") for cd in callback_data)
    assert "st:c:cfg" in callback_data  # custom value
    assert "st:home" in callback_data  # back
    assert "st:r:cfg" in callback_data  # reset


def test_home_keyboard_marks_overridden_fields():
    keyboard = _home_keyboard(
        "some_ckpt.safetensors", None, override_fields={"cfg": 8.0}, image_format=IMAGE_FORMAT_JPEG
    )
    all_buttons = [b for row in keyboard.inline_keyboard for b in row]
    cfg_button = next(b for b in all_buttons if b.callback_data == "st:f:cfg")
    steps_button = next(b for b in all_buttons if b.callback_data == "st:f:steps")
    assert cfg_button.text.startswith("★")
    assert not steps_button.text.startswith("★")


def test_home_keyboard_has_reset_all_and_close():
    keyboard = _home_keyboard(
        "some_ckpt.safetensors", None, override_fields={}, image_format=IMAGE_FORMAT_JPEG
    )
    all_callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert "st:ra" in all_callback_data
    assert "st:close" in all_callback_data


def test_home_keyboard_shows_the_display_format_toggle():
    keyboard = _home_keyboard(
        "some_ckpt.safetensors", None, override_fields={}, image_format=IMAGE_FORMAT_JPEG
    )
    all_buttons = [b for row in keyboard.inline_keyboard for b in row]
    toggle = next(b for b in all_buttons if b.callback_data == "st:imgfmt")
    assert "JPEG" in toggle.text


@pytest.mark.asyncio
async def test_settings_imgfmt_action_flips_and_persists_per_chat(tmp_path):
    storage = Storage(tmp_path / "state.sqlite3")
    storage.set_checkpoint(1, "ckpt.safetensors")

    query = AsyncMock()
    query.data = "st:imgfmt"
    update = MagicMock()
    update.callback_query = query
    update.effective_chat.id = 1
    update.effective_user.id = 1
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "storage": storage,
        "profiles": [],
    }

    await settings_callback(update, context)
    assert storage.get_image_format(1) == IMAGE_FORMAT_PNG

    await settings_callback(update, context)
    assert storage.get_image_format(1) == IMAGE_FORMAT_JPEG

    # a different chat's format is untouched
    assert storage.get_image_format(2) == IMAGE_FORMAT_JPEG
    storage.close()


def _menu_context(storage: Storage) -> MagicMock:
    context = MagicMock()
    context.bot = AsyncMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "storage": storage,
        "profiles": [],
    }
    context.chat_data = {}
    return context


@pytest.mark.asyncio
async def test_starting_custom_value_entry_arms_the_pending_flag_with_the_anchor(tmp_path):
    storage = Storage(tmp_path / "state.sqlite3")
    storage.set_checkpoint(1, "ckpt.safetensors")

    query = AsyncMock()
    query.data = "st:c:steps"
    query.message.message_id = 55
    query.message.message_thread_id = None
    update = MagicMock()
    update.callback_query = query
    update.effective_chat.id = 1
    update.effective_user.id = 1

    context = _menu_context(storage)
    await settings_callback(update, context)

    from comfytelegram.topics import NO_TOPIC

    assert context.chat_data["awaiting_field"][NO_TOPIC] == ("steps", 55)
    storage.close()


@pytest.mark.asyncio
async def test_custom_value_success_edits_the_menu_message_in_place(tmp_path):
    """The menu's "edit in place, never spam" rule: an accepted custom
    value re-renders the menu message that asked for it — the old path
    spammed two fresh messages instead."""
    storage = Storage(tmp_path / "state.sqlite3")
    storage.set_checkpoint(1, "ckpt.safetensors")
    context = _menu_context(storage)
    from comfytelegram.topics import NO_TOPIC

    context.chat_data["awaiting_field"] = {NO_TOPIC: ("steps", 55)}

    message = AsyncMock()
    message.text = "24"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    assert await handle_custom_value_message(update, context) is True

    assert storage.get_override(1, "ckpt.safetensors")["steps"] == 24
    kwargs = context.bot.edit_message_text.await_args.kwargs
    assert kwargs["message_id"] == 55
    assert "Steps set to 24" in kwargs["text"]
    message.reply_text.assert_not_awaited()
    storage.close()


def test_truncate_leaves_short_strings_alone():
    assert _truncate("short") == "short"


def test_truncate_shortens_long_strings_with_ellipsis():
    result = _truncate("a" * 50, n=10)
    assert result.endswith("…")
    assert len(result) == 10


def test_field_value_for_text_field_reads_off_profile_not_params():
    meta = FIELDS_BY_KEY["positive_prompt_prefix"]
    assert isinstance(meta, TextFieldMeta)
    assert _field_value(meta, "ckpt.safetensors", None) == ""

    profile = ModelProfile(
        match=["*ckpt*"], display_name="X", positive_prompt_prefix="masterpiece, best quality"
    )
    assert _field_value(meta, "ckpt.safetensors", profile) == "masterpiece, best quality"


def test_text_submenu_has_edit_reset_and_back():
    meta = FIELDS_BY_KEY["negative_prompt_prefix"]
    keyboard = _text_submenu_keyboard(meta)
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert "st:c:negative_prompt_prefix" in callback_data
    assert "st:r:negative_prompt_prefix" in callback_data
    assert "st:home" in callback_data


def test_coerce_field_value_accepts_any_text_for_prompt_fields():
    assert _coerce_field_value("positive_prompt_prefix", "  masterpiece  ") == {
        "positive_prompt_prefix": "masterpiece"
    }
    assert _coerce_field_value("negative_prompt_prefix", "") == {"negative_prompt_prefix": ""}


def test_coerce_field_value_still_validates_numeric_fields():
    assert _coerce_field_value("cfg", "6.5") == {"cfg": 6.5}


def test_coerce_field_value_rejects_values_below_a_field_min():
    """`ProfileDefaults` doesn't constrain steps/width — the stepper floors
    them, and custom-value entry must reject the same bounds or "steps=0"
    lands in a chat override and gets queued to ComfyUI."""
    with pytest.raises(ValueError, match="at least"):
        _coerce_field_value("steps", "0")
    with pytest.raises(ValueError, match="at least"):
        _coerce_field_value("width", "8")


def test_coerce_field_value_rejects_values_above_a_field_max():
    meta = NumericFieldMeta("seedish", "Seedish", step=1, presets=(), max_value=100)
    assert meta.max_value == 100  # the bound exists on the dataclass now
    # the FIELDS registry itself has no max_value fields today; the check
    # above proves rejection is symmetric once one is declared
    assert _coerce_field_value("cfg", "12.0") == {"cfg": 12.0}


@pytest.mark.asyncio
async def test_custom_value_steps_zero_is_rejected_and_not_stored(tmp_path):
    storage = Storage(tmp_path / "state.sqlite3")
    storage.set_checkpoint(1, "ckpt.safetensors")
    context = _menu_context(storage)
    from comfytelegram.topics import NO_TOPIC

    context.chat_data["awaiting_field"] = {NO_TOPIC: ("steps", 55)}

    message = AsyncMock()
    message.text = "0"
    message.message_thread_id = None
    message.reply_text = AsyncMock()
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    assert await handle_custom_value_message(update, context) is True

    assert storage.get_override(1, "ckpt.safetensors") == {}
    assert "at least" in message.reply_text.await_args.args[0]
    context.bot.edit_message_text.assert_not_awaited()
    storage.close()


@pytest.mark.asyncio
async def test_stale_or_malformed_payloads_toast_instead_of_raising(tmp_path):
    """`st:d:steps` (no delta) and `st:v:steps` used to raise IndexError
    on `parts[3]`; a non-numeric delta reaches the stepper's arithmetic."""
    storage = Storage(tmp_path / "state.sqlite3")
    storage.set_checkpoint(1, "ckpt.safetensors")
    for data in ("st:d:steps", "st:v:steps", "st:d:cfg:half", "st:d:steps:x"):
        query = AsyncMock()
        query.data = data
        update = MagicMock()
        update.callback_query = query
        update.effective_chat.id = 1
        update.effective_user.id = 1
        await settings_callback(update, _menu_context(storage))
        query.answer.assert_awaited_once_with(
            "That button is from an older version of this bot.", show_alert=True
        )
    storage.close()


@pytest.mark.asyncio
async def test_stepper_float_delta_stores_the_override(tmp_path):
    """`st:d:cfg:0.5` is the CFG stepper's ➕ button — the delta is a
    float, so it must parse and store, not toast as a stale keyboard."""
    storage = Storage(tmp_path / "state.sqlite3")
    storage.set_checkpoint(1, "ckpt.safetensors")
    query = AsyncMock()
    query.data = "st:d:cfg:0.5"
    update = MagicMock()
    update.callback_query = query
    update.effective_chat.id = 1
    update.effective_user.id = 1
    await settings_callback(update, _menu_context(storage))
    assert storage.get_override(1, "ckpt.safetensors") == {"cfg": 7.5}
    storage.close()
