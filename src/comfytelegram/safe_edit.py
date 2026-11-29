"""Shared wrappers for in-place edits of an already-sent message.

Tapping a button that re-renders the *same* content (a preset matching the
value already shown, a keyboard page already flipped to, a double-tap)
makes Telegram's edit calls raise a "message is not modified" `BadRequest`.
That's not a real failure — the underlying state did change and the
callback's own `answer()` toast is the confirmation the user sees — so it
gets swallowed here rather than tripping the bot-wide error handler and
showing a scary "something went wrong" message for a successful action.

This module used to be four near-identical private `_safe_edit_message`
copies (in `settings_menu`, `lora_menu`, `fav_menu` and `handlers`, the
last one imported across module boundaries) plus two inline copies of the
reply-markup shape — all consolidated here.
"""

from __future__ import annotations

from telegram import InlineKeyboardMarkup
from telegram.error import BadRequest


def _is_not_modified(exc: BadRequest) -> bool:
    return "message is not modified" in str(exc).lower()


async def edit_message_text_safely(query, text: str, reply_markup: InlineKeyboardMarkup) -> None:
    """`query.edit_message_text` with the "message is not modified"
    BadRequest swallowed (see the module docstring)."""
    try:
        await query.edit_message_text(text, reply_markup=reply_markup)
    except BadRequest as exc:
        if not _is_not_modified(exc):
            raise


async def edit_reply_markup_safely(query, reply_markup: InlineKeyboardMarkup) -> None:
    """`query.edit_message_reply_markup` with the "message is not modified"
    BadRequest swallowed — for photo/document messages whose keyboard is
    flipped in place and whose text can't be edited at all."""
    try:
        await query.edit_message_reply_markup(reply_markup=reply_markup)
    except BadRequest as exc:
        if not _is_not_modified(exc):
            raise
