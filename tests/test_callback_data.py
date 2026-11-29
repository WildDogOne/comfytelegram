"""Tests for `callback_data.parse_callback_data` — the shared stale/junk
payload guard every menu callback now runs its data through."""

from comfytelegram.callback_data import STALE_KEYBOARD_TOAST, parse_callback_data


def test_rejects_the_wrong_prefix():
    assert parse_callback_data("pp:face:abc", "st:", 3) is None


def test_rejects_truncated_payloads():
    assert parse_callback_data("st:d:steps", "st:", 4) is None
    assert parse_callback_data("st", "st:", 2) is None


def test_accepts_the_exact_minimum_shape():
    assert parse_callback_data("again:abc123", "again:", 2) == ["again", "abc123"]


def test_extra_parts_pass_through():
    assert parse_callback_data("swl:t:abc:ff:2", "swl:", 3) == ["swl", "t", "abc", "ff", "2"]


def test_int_fields_are_coerced_or_reject():
    assert parse_callback_data("hp:abc:6:1:2", "hp:", 5, int_fields=(2, 3, 4)) == [
        "hp",
        "abc",
        6,
        1,
        2,
    ]
    assert parse_callback_data("hp:abc:fine:1:2", "hp:", 5, int_fields=(2, 3, 4)) is None


def test_negative_indices_pass_int_coercion_but_are_range_checked_by_callers():
    # the parser only checks "is it an integer"; the `0 <= index < len`
    # range check lives in the handlers (e.g. lora_menu's LoRA index)
    assert parse_callback_data("lr:t:-1", "lr:", 3, int_fields=(2,)) == ["lr", "t", -1]


def test_stale_toast_text_exists():
    assert STALE_KEYBOARD_TOAST
