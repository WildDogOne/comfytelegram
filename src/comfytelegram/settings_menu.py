"""The /settings menu — an in-place, edited inline-keyboard UI for viewing
and changing per-chat generation defaults. Replaces the earlier
`/override <field>=<value>` command, which worked but wasn't discoverable
or friendly.

Follows the standard Telegram settings-menu pattern: one message gets
edited as the user navigates (never spammed as new messages), a breadcrumb
in the header text, and a way back from every screen. Numeric fields get
stepper (+/-) buttons plus quick presets; enum fields (sampler, scheduler)
get a button grid built from ComfyUI's own live `/object_info` choices, so
the menu can never offer a value the server would reject. Both kinds fall
back to a "custom value" free-text prompt for anything the quick buttons
don't cover.

Free-text capture is a one-field flag in `context.chat_data` rather than a
full ConversationHandler — `handle_custom_value_message()` is checked at
the top of `handlers.generate_message` before that text is treated as a
generation prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any

from pydantic import ValidationError
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import KeyboardButtonStyle
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from comfytelegram.auth import reject_if_unauthorized, reject_if_unauthorized_callback
from comfytelegram.callback_data import STALE_KEYBOARD_TOAST, parse_callback_data
from comfytelegram.comfy_client import ComfyClient, ComfyUIError
from comfytelegram.message_text import message_text
from comfytelegram.profiles import (
    PROMPT_OVERRIDE_FIELDS,
    ModelProfile,
    ProfileDefaults,
    apply_profile_override,
    resolve_generation_params,
    resolve_profile,
)
from comfytelegram.safe_edit import edit_message_text_safely
from comfytelegram.settings import Settings
from comfytelegram.storage import IMAGE_FORMAT_JPEG, IMAGE_FORMAT_PNG, Storage
from comfytelegram.topics import pop_pending, set_pending


@dataclass(frozen=True)
class NumericFieldMeta:
    """A `GenerationParams` numeric field editable from `/settings`: stepper
    buttons of `step` size plus quick `presets`, optionally int-rounded
    and/or bounded by `min_value`/`max_value`. The bounds are enforced on
    every write path — the stepper clamps, `_coerce_field_value` rejects
    custom values outside them (otherwise "✏️ Custom value" could store
    `steps=0` or `width=8` straight into a chat override and queue it to
    ComfyUI, which `ProfileDefaults` itself doesn't constrain)."""

    key: str
    label: str
    step: float
    presets: tuple[float, ...]
    is_int: bool = False
    min_value: float | None = None
    max_value: float | None = None


@dataclass(frozen=True)
class EnumFieldMeta:
    """A `GenerationParams` field whose valid values come from ComfyUI's
    live `/object_info` (sampler/scheduler) — `preferred` names, if given,
    are shown first/exclusively when enough of them are actually present
    server-side (see `_curate`)."""

    key: str
    label: str
    preferred: tuple[str, ...] = dataclass_field(default_factory=tuple)


@dataclass(frozen=True)
class TextFieldMeta:
    """Free-text fields that live on the `ModelProfile` itself rather than
    `GenerationParams` (`positive_prompt_prefix`/`negative_prompt_prefix`)
    — no stepper/presets/enum grid make sense here, just edit-in-place and
    reset. See `PROMPT_OVERRIDE_FIELDS` in `profiles/loader.py` for how
    these get routed onto the profile instead of `.defaults` on override."""

    key: str
    label: str


FieldMeta = NumericFieldMeta | EnumFieldMeta | TextFieldMeta

#: This menu's callback-data namespace, registered in `main.py`.
SETTINGS_CALLBACK_PREFIX = "st:"

FIELDS: list[FieldMeta] = [
    NumericFieldMeta("cfg", "CFG", step=0.5, presets=(3.0, 4.0, 5.0, 6.0, 7.0, 8.0)),
    NumericFieldMeta(
        "steps", "Steps", step=5, presets=(15, 20, 25, 30, 40, 50), is_int=True, min_value=1
    ),
    EnumFieldMeta(
        "sampler_name",
        "Sampler",
        preferred=(
            "euler",
            "euler_ancestral",
            "heun",
            "dpm_2",
            "dpmpp_2m",
            "dpmpp_2m_sde",
            "dpmpp_3m_sde",
            "ddim",
            "uni_pc",
            "lcm",
        ),
    ),
    EnumFieldMeta("scheduler", "Scheduler"),
    NumericFieldMeta("clip_skip", "Clip Skip", step=1, presets=(-1, -2, -3), is_int=True),
    NumericFieldMeta(
        "width", "Width", step=64, presets=(512, 768, 1024, 1280), is_int=True, min_value=64
    ),
    NumericFieldMeta(
        "height", "Height", step=64, presets=(512, 768, 1024, 1280), is_int=True, min_value=64
    ),
    NumericFieldMeta("batch_size", "Batch", step=1, presets=(1, 2, 3, 4), is_int=True, min_value=1),
    TextFieldMeta("positive_prompt_prefix", "Default Positive"),
    TextFieldMeta("negative_prompt_prefix", "Default Negative"),
]
FIELDS_BY_KEY: dict[str, FieldMeta] = {f.key: f for f in FIELDS}


def _format_value(value: Any) -> str:
    """Render a field's current value for display on a button: `"(none)"`
    for an empty string, whole floats without a trailing `.0`, everything
    else via `str()`."""
    if isinstance(value, str):
        return value if value else "(none)"
    if isinstance(value, float) and value == int(value):
        return str(int(value))
    return str(value)


def _truncate(s: str, n: int = 22) -> str:
    """Shorten `s` to at most `n` characters, replacing the tail with `…`
    if it was longer — keeps home-screen button labels from overflowing."""
    return s if len(s) <= n else s[: n - 1] + "…"


def _chunk(buttons: list[InlineKeyboardButton], size: int) -> list[list[InlineKeyboardButton]]:
    """Split a flat button list into fixed-size rows for a keyboard grid —
    shared by the home/numeric-preset/enum-choice keyboards below, which
    only differ in row width."""
    return [buttons[i : i + size] for i in range(0, len(buttons), size)]


def _effective_params(checkpoint: str, profile: ModelProfile | None):
    """Same resolution path generation actually uses — read the numeric
    fields off the result instead of duplicating the merge/fallback logic."""
    return resolve_generation_params(checkpoint, "", profile)


def _field_value(
    meta: FieldMeta, checkpoint: str, profile: ModelProfile | None, effective: Any = None
) -> Any:
    """`positive_prompt_prefix`/`negative_prompt_prefix` aren't
    `GenerationParams` fields (see `TextFieldMeta`'s docstring) — their
    current value has to come straight off the profile, not off
    `_effective_params()`'s resolved output. `effective` lets a caller that's
    already resolved it once (e.g. `_home_keyboard`, looping over all
    `FIELDS`) pass it in instead of re-resolving per field."""
    if isinstance(meta, TextFieldMeta):
        return getattr(profile, meta.key) if profile is not None else ""
    if effective is None:
        effective = _effective_params(checkpoint, profile)
    return getattr(effective, meta.key)


def _coerce_field_value(field: str, raw_value: str) -> dict[str, Any]:
    """Turn a user-submitted string into a validated override dict for one
    field. Numeric/enum fields go through `ProfileDefaults` for type
    coercion and validation; prompt-prefix fields are free text, so any
    string (including empty, to blank out a prefix) is accepted as-is.
    `NumericFieldMeta.min_value`/`max_value` are enforced here rather than
    in `ProfileDefaults` (which has no constraints on those fields), so
    both custom-value write paths reject `steps=0`/`width=8`-style values
    the stepper would never produce."""
    if field in PROMPT_OVERRIDE_FIELDS:
        return {field: raw_value.strip()}
    coerced = ProfileDefaults.model_validate({field: raw_value}).model_dump(exclude_none=True)
    meta = FIELDS_BY_KEY.get(field)
    if isinstance(meta, NumericFieldMeta):
        value = coerced[field]
        if meta.min_value is not None and value < meta.min_value:
            raise ValueError(f"{meta.label} must be at least {_format_value(meta.min_value)}")
        if meta.max_value is not None and value > meta.max_value:
            raise ValueError(f"{meta.label} must be at most {_format_value(meta.max_value)}")
    return coerced


def _curate(choices: list[str], preferred: tuple[str, ...], max_items: int = 12) -> list[str]:
    """Narrow `choices` (ComfyUI's live enum list) down to `preferred`
    names actually present, in `preferred`'s order — unless fewer than 4 of
    them are actually present, in which case curation isn't trustworthy and
    the raw list is shown instead (capped to `max_items`)."""
    if not preferred:
        return choices[:max_items]
    curated = [c for c in preferred if c in choices]
    if (
        len(curated) < 4
    ):  # curation missed most of what the server actually has — show the raw list instead
        return choices[:max_items]
    return curated[:max_items]


def _home_text(checkpoint: str, profile: ModelProfile | None) -> str:
    """The `/settings` home screen's header text."""
    label = profile.display_name if profile else checkpoint
    return f"⚙️ Settings · {label}"


#: `_home_keyboard`'s "🖼️ Display" toggle button label per
#: `storage.get_image_format` value — tapping switches straight to the
#: *other* one (see `settings_callback`'s `imgfmt` action), so the label
#: shown is always the chat's *current* setting, not the one tapping would
#: switch to.
_IMAGE_FORMAT_LABELS = {
    IMAGE_FORMAT_JPEG: "🖼️ Display: Compressed (JPEG)",
    IMAGE_FORMAT_PNG: "🖼️ Display: Lossless (PNG)",
}

#: `_home_keyboard`'s "🎭 Region LoRAs" toggle label per
#: `storage.get_region_lora_auto` value — the current setting, like
#: `_IMAGE_FORMAT_LABELS`.
_REGION_LORA_AUTO_LABELS = {
    False: "🎭 Region LoRAs: Ask first",
    True: "🎭 Region LoRAs: Automatic",
}


def _home_keyboard(
    checkpoint: str,
    profile: ModelProfile | None,
    override_fields: dict[str, Any],
    image_format: str,
    region_lora_auto: bool = False,
) -> InlineKeyboardMarkup:
    """The `/settings` home screen: one button per `FIELDS` entry showing
    its current value (★-marked if overridden), the chat-wide (not
    checkpoint-scoped, unlike everything else here) "🖼️ Display" format
    and "🎭 Region LoRAs" toggles, then Reset-all and Close."""
    effective = _effective_params(checkpoint, profile)
    buttons = []
    for meta in FIELDS:
        value = _field_value(meta, checkpoint, profile, effective)
        marker = "★ " if meta.key in override_fields else ""
        label = f"{marker}{meta.label}: {_truncate(_format_value(value))}"
        buttons.append(InlineKeyboardButton(label, callback_data=f"st:f:{meta.key}"))
    rows = _chunk(buttons, 2)
    rows.append(
        [InlineKeyboardButton(_IMAGE_FORMAT_LABELS[image_format], callback_data="st:imgfmt")]
    )
    rows.append(
        [
            InlineKeyboardButton(
                _REGION_LORA_AUTO_LABELS[region_lora_auto], callback_data="st:rlauto"
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                "🔄 Reset all to model defaults",
                callback_data="st:ra",
                style=KeyboardButtonStyle.DANGER,
            )
        ]
    )
    rows.append([InlineKeyboardButton("✖ Close", callback_data="st:close")])
    return InlineKeyboardMarkup(rows)


def _nav_row(meta: FieldMeta) -> list[InlineKeyboardButton]:
    """The "↩ Back / 🔄 Reset" row every field submenu ends with."""
    return [
        InlineKeyboardButton("↩ Back", callback_data="st:home"),
        InlineKeyboardButton("🔄 Reset", callback_data=f"st:r:{meta.key}"),
    ]


def _numeric_submenu_keyboard(meta: NumericFieldMeta, value: Any) -> InlineKeyboardMarkup:
    """A numeric field's submenu: -/current/+ stepper row, preset-value
    rows, then Custom value and the Back/Reset nav row."""
    step = int(meta.step) if meta.is_int else meta.step
    preset_buttons = [
        InlineKeyboardButton(_format_value(preset), callback_data=f"st:v:{meta.key}:{preset}")
        for preset in meta.presets
    ]
    rows = [
        [
            InlineKeyboardButton("➖", callback_data=f"st:d:{meta.key}:{-step}"),
            InlineKeyboardButton(_format_value(value), callback_data="st:noop"),
            InlineKeyboardButton("➕", callback_data=f"st:d:{meta.key}:{step}"),
        ],
        *_chunk(preset_buttons, 3),
        [InlineKeyboardButton("✏️ Custom value", callback_data=f"st:c:{meta.key}")],
        _nav_row(meta),
    ]
    return InlineKeyboardMarkup(rows)


def _enum_submenu_keyboard(
    meta: EnumFieldMeta, current: Any, choices: list[str]
) -> InlineKeyboardMarkup:
    """An enum field's submenu: a grid of `choices` (curated via `_curate`,
    current value •-marked), then Custom value and the Back/Reset nav row."""
    choice_buttons = [
        InlineKeyboardButton(
            f"{'• ' if choice == current else ''}{choice}",
            callback_data=f"st:v:{meta.key}:{choice}",
            style=KeyboardButtonStyle.PRIMARY if choice == current else None,
        )
        for choice in _curate(choices, meta.preferred)
    ]
    rows = [
        *_chunk(choice_buttons, 2),
        [InlineKeyboardButton("✏️ Custom value", callback_data=f"st:c:{meta.key}")],
        _nav_row(meta),
    ]
    return InlineKeyboardMarkup(rows)


def _text_submenu_keyboard(meta: TextFieldMeta) -> InlineKeyboardMarkup:
    """A text field's submenu: just Edit plus the Back/Reset nav row (no
    stepper/preset/enum grid applies here)."""
    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton("✏️ Edit", callback_data=f"st:c:{meta.key}")],
            [
                InlineKeyboardButton("↩ Back", callback_data="st:home"),
                InlineKeyboardButton("🔄 Reset", callback_data=f"st:r:{meta.key}"),
            ],
        ]
    )


async def _enum_choices(client: ComfyClient, meta: EnumFieldMeta, fallback: Any) -> list[str]:
    """Live sampler/scheduler choices from ComfyUI for `meta`. If ComfyUI
    can't be reached, falls back to a single-item list of the field's
    current value (so the menu still shows *something* selectable) or `[]`
    if there isn't one."""
    try:
        if meta.key == "sampler_name":
            return await client.list_samplers()
        return await client.list_schedulers()
    except (ComfyUIError, OSError):
        return [fallback] if fallback else []


async def _render_field_submenu(
    query,
    context: ContextTypes.DEFAULT_TYPE,
    checkpoint: str,
    profile: ModelProfile | None,
    meta: FieldMeta,
) -> None:
    """Edit `query`'s message in place to show `meta`'s field submenu —
    numeric/enum/text keyboard depending on `meta`'s type (enum choices are
    fetched live from ComfyUI)."""
    value = _field_value(meta, checkpoint, profile)
    text = f"⚙️ Settings › {meta.label}"
    if isinstance(meta, NumericFieldMeta):
        keyboard = _numeric_submenu_keyboard(meta, value)
    elif isinstance(meta, EnumFieldMeta):
        client: ComfyClient = context.bot_data["comfy_client"]
        choices = await _enum_choices(client, meta, value)
        keyboard = _enum_submenu_keyboard(meta, value, choices)
    else:
        text = f"⚙️ Settings › {meta.label}\n\nCurrent: {_format_value(value)}"
        keyboard = _text_submenu_keyboard(meta)
    await edit_message_text_safely(query, text, keyboard)


def _resolve_effective_profile(
    context: ContextTypes.DEFAULT_TYPE, chat_id: int, checkpoint: str
) -> tuple[ModelProfile | None, dict[str, Any]]:
    """The shipped profile for `checkpoint` with this chat's stored
    `/settings` overrides layered on top, plus those raw override fields
    (the caller needs both — the merged profile to render values, the raw
    fields to know which ones to ★-mark as overridden)."""
    storage: Storage = context.bot_data["storage"]
    profiles: list[ModelProfile] = context.bot_data["profiles"]
    base_profile = resolve_profile(checkpoint, profiles)
    override_fields = storage.get_override(chat_id, checkpoint)
    return apply_profile_override(base_profile, checkpoint, override_fields), override_fields


async def _show_home(
    query, context: ContextTypes.DEFAULT_TYPE, chat_id: int, checkpoint: str
) -> None:
    """Re-resolve the effective profile and edit `query`'s message in place
    to show the `/settings` home screen."""
    storage: Storage = context.bot_data["storage"]
    profile, override_fields = _resolve_effective_profile(context, chat_id, checkpoint)
    await edit_message_text_safely(
        query,
        _home_text(checkpoint, profile),
        _home_keyboard(
            checkpoint,
            profile,
            override_fields,
            storage.get_image_format(chat_id),
            storage.get_region_lora_auto(chat_id),
        ),
    )


async def _show_field(
    query, context: ContextTypes.DEFAULT_TYPE, chat_id: int, checkpoint: str, meta: FieldMeta
) -> None:
    """Re-resolve the effective profile and edit `query`'s message in place
    to show `meta`'s field submenu."""
    profile, _ = _resolve_effective_profile(context, chat_id, checkpoint)
    await _render_field_submenu(query, context, checkpoint, profile, meta)


async def settings_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/settings` — send the home screen for the chat's currently-selected
    checkpoint, or tell the user to `/model` first if none is selected."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    chat_id = update.effective_chat.id
    storage: Storage = context.bot_data["storage"]
    checkpoint = storage.get_checkpoint(chat_id)
    if checkpoint is None:
        await update.effective_message.reply_text("No model selected yet — use /model first.")
        return

    profile, override_fields = _resolve_effective_profile(context, chat_id, checkpoint)
    await update.effective_message.reply_text(
        _home_text(checkpoint, profile),
        reply_markup=_home_keyboard(
            checkpoint,
            profile,
            override_fields,
            storage.get_image_format(chat_id),
            storage.get_region_lora_auto(chat_id),
        ),
    )


async def settings_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Dispatch a `st:<action>[:<field>[:<arg>]]` callback: navigate
    home/into a field (`home`/`f`), reset all or one field
    (`ra`/`r`), toggle the chat-wide (not checkpoint-scoped) display-format
    setting (`imgfmt` — see `storage.get_image_format`/`set_image_format`)
    or region-LoRA mode (`rlauto` — see `storage.get_region_lora_auto`),
    start custom-value entry (`c`), step or set a numeric value (`d`/`v`),
    close the menu, or no-op on the disabled current-value button."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    chat_id = update.effective_chat.id
    storage: Storage = context.bot_data["storage"]
    checkpoint = storage.get_checkpoint(chat_id)
    if checkpoint is None:
        await query.answer("No model selected — use /model first.", show_alert=True)
        return

    parts = parse_callback_data(query.data, SETTINGS_CALLBACK_PREFIX, 2)
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    action = parts[1]

    if action == "noop":
        await query.answer()
        return

    if action == "close":
        await query.answer()
        await query.message.delete()
        return

    if action == "home":
        await query.answer()
        await _show_home(query, context, chat_id, checkpoint)
        return

    if action == "ra":
        storage.clear_override(chat_id, checkpoint)
        await query.answer("Reset to model defaults.")
        await _show_home(query, context, chat_id, checkpoint)
        return

    if action == "rlauto":
        auto = not storage.get_region_lora_auto(chat_id)
        storage.set_region_lora_auto(chat_id, auto)
        await query.answer(
            "Region LoRAs: applied automatically."
            if auto
            else "Region LoRAs: you'll check the mask first."
        )
        await _show_home(query, context, chat_id, checkpoint)
        return

    if action == "imgfmt":
        current = storage.get_image_format(chat_id)
        new_format = IMAGE_FORMAT_PNG if current == IMAGE_FORMAT_JPEG else IMAGE_FORMAT_JPEG
        storage.set_image_format(chat_id, new_format)
        await query.answer(f"Display format: {new_format.upper()}.")
        await _show_home(query, context, chat_id, checkpoint)
        return

    # every remaining action is field-addressed — `st:` alone or a
    # truncated `st:<action>` from an older keyboard stops here
    if len(parts) < 3:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    field = parts[2]
    meta = FIELDS_BY_KEY.get(field)
    if meta is None:
        await query.answer("Unknown field.", show_alert=True)
        return

    if action == "f":
        await query.answer()
        await _show_field(query, context, chat_id, checkpoint, meta)
        return

    if action == "r":
        storage.clear_override_field(chat_id, checkpoint, field)
        await query.answer(f"Reset {meta.label}.")
        await _show_field(query, context, chat_id, checkpoint, meta)
        return

    if action == "c":
        # the anchor message's id rides along so the success path in
        # `handle_custom_value_message` can re-render *that* message in
        # place (the menu's "edit in place, never spam" rule) instead of
        # piling up fresh messages
        set_pending(
            context.chat_data,
            "awaiting_field",
            query.message,
            (field, query.message.message_id),
        )
        await query.answer()
        await edit_message_text_safely(
            query,
            f"⚙️ Settings › {meta.label}\n\nSend the new value as a message.",
            InlineKeyboardMarkup(
                [[InlineKeyboardButton("↩ Cancel", callback_data=f"st:f:{field}")]]
            ),
        )
        return

    if action == "d":
        # `isinstance` check rather than an `assert`: asserts vanish under
        # `python -O`, and a stale keyboard's `st:d:` tap on a non-numeric
        # field must not reach the arithmetic below
        if not isinstance(meta, NumericFieldMeta):
            await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
            return
        # the delta is a float ("st:d:cfg:0.5"), so no `int_fields` here —
        # only its presence is structural, the value is parsed below
        parts = parse_callback_data(query.data, SETTINGS_CALLBACK_PREFIX, 4)
        if parts is None:
            await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
            return
        try:
            delta = float(parts[3])
        except ValueError:
            await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
            return
        profile, _ = _resolve_effective_profile(context, chat_id, checkpoint)
        current = getattr(_effective_params(checkpoint, profile), field)
        new_value = current + delta
        if meta.is_int:
            new_value = round(new_value)
        if meta.min_value is not None:
            new_value = max(meta.min_value, new_value)
        if meta.max_value is not None:
            new_value = min(meta.max_value, new_value)
        storage.set_override_fields(chat_id, checkpoint, {field: new_value})
        await query.answer(f"{meta.label} set to {_format_value(new_value)}")
        await _show_field(query, context, chat_id, checkpoint, meta)
        return

    if action == "v":
        parts = parse_callback_data(query.data, SETTINGS_CALLBACK_PREFIX, 4)
        if parts is None:
            await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
            return
        raw_value = parts[3]
        try:
            coerced = _coerce_field_value(field, raw_value)
        except ValidationError:
            await query.answer("Invalid value.", show_alert=True)
            return
        except ValueError as exc:
            await query.answer(str(exc), show_alert=True)
            return
        storage.set_override_fields(chat_id, checkpoint, coerced)
        await query.answer(f"{meta.label} set to {_format_value(coerced[field])}")
        await _show_field(query, context, chat_id, checkpoint, meta)
        return

    await query.answer("Unknown action.", show_alert=True)


async def handle_custom_value_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """If this chat is mid-"custom value" entry, consume the incoming text
    message as that value and return True. Otherwise return False so the
    caller treats it as a normal generation prompt."""
    message = update.effective_message
    pending = pop_pending(context.chat_data, "awaiting_field", message)
    if pending is None:
        return False
    field, anchor_message_id = pending

    raw_value = (message_text(message) or "").strip()
    meta = FIELDS_BY_KEY.get(field)
    if meta is None or not raw_value:
        await message.reply_text("Cancelled.")
        return True

    try:
        coerced = _coerce_field_value(field, raw_value)
    except ValidationError as exc:
        await message.reply_text(f"Invalid value: {exc.errors()[0]['msg']}")
        return True
    except ValueError as exc:
        await message.reply_text(str(exc))
        return True

    chat_id = update.effective_chat.id
    storage: Storage = context.bot_data["storage"]
    checkpoint = storage.get_checkpoint(chat_id)
    if checkpoint is None:
        return True

    storage.set_override_fields(chat_id, checkpoint, coerced)
    profile, override_fields = _resolve_effective_profile(context, chat_id, checkpoint)
    # Edit the menu message that asked for the value in place into the home
    # screen with the new value confirmed at the top — the fresh-message
    # path this replaces spammed two new messages per accepted value.
    text = f"✅ {meta.label} set to {_format_value(coerced[field])}.\n\n" + _home_text(
        checkpoint, profile
    )
    keyboard = _home_keyboard(
        checkpoint,
        profile,
        override_fields,
        storage.get_image_format(chat_id),
        storage.get_region_lora_auto(chat_id),
    )
    try:
        await context.bot.edit_message_text(
            chat_id=chat_id, message_id=anchor_message_id, text=text, reply_markup=keyboard
        )
    except BadRequest:
        # the menu message is gone (deleted, or too old to edit) — the
        # home screen as a fresh reply is the only thing left
        await message.reply_text(text, reply_markup=keyboard)
    return True
