"""Shared parser for Telegram `callback_data` payloads.

Every interactive keyboard here encodes its state into colon-separated,
namespaced callback data (`pp:<kind>:<result_id>`, `st:d:<field>:<delta>`,
`lr:d:<code>:<index>:<delta>`, …). Keyboards outlive their shape: a bot
update re-renders new buttons, but old messages keep their old payloads,
and a hand-mangled payload is one `ValueError`/`IndexError` away from
tripping the bot-wide error handler. This parser turns "the payload
doesn't have the shape this handler expects" into `None`, so handlers can
answer the tap with a toast instead of crashing.
"""

from __future__ import annotations

from collections.abc import Sequence

#: The toast every menu handler shows for a payload this build can't parse
#: — a button from a keyboard rendered by an older build of the bot, or a
#: hand-mangled callback_data.
STALE_KEYBOARD_TOAST = "That button is from an older version of this bot."


def parse_callback_data(
    data: str, prefix: str, min_len: int, int_fields: Sequence[int] = ()
) -> list[str] | None:
    """Split `data` on ':' and validate it against one callback shape.

    `prefix` is the namespace the data must start with (`"pp:"`), `min_len`
    the minimum number of colon-separated parts (counting the prefix
    itself as part 0), and `int_fields` the part indices that must parse
    as integers — returned coerced. `None` means "wrong shape for this
    handler" (stale keyboard, junk payload, non-integer where an integer
    is required); the caller should answer the query with a toast rather
    than unpacking blindly."""
    if not data.startswith(prefix):
        return None
    parts = data.split(":")
    if len(parts) < min_len:
        return None
    for index in int_fields:
        try:
            parts[index] = int(parts[index])
        except ValueError:
            return None
    return parts
