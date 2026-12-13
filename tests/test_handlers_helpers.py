import asyncio
import io
import random
import time
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from PIL import Image
from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import BadRequest, TelegramError

from comfytelegram.comfy_client import ComfyUIError, JobProgress, NodeNotInstalledError
from comfytelegram.generation import GeneratedImage
from comfytelegram.handlers import (
    _BG_REMOVAL_NODE_MISSING,
    _BG_REMOVAL_STAGED,
    _BG_REMOVAL_UNKNOWN,
    _BG_REMOVAL_UNSTAGED,
    _MAIN_KEYBOARD,
    ANALYZE_PROMPT_CALLBACK_KIND,
    BACK_CALLBACK_KIND,
    BG_REMOVE_CALLBACK_KIND,
    CHARACTER_HELP,
    COPY_POSE_CALLBACK_KIND,
    CROP_CALLBACK_KIND,
    DETAIL_PROMPT_CALLBACK_KIND,
    DRAWN_MASK_REDO4_COUNT,
    DRAWN_MASK_REDO_IN_FLIGHT,
    FIX_DRAW_CALLBACK_KIND,
    FIX_REDO4_CALLBACK_KIND,
    FIX_REDO_CALLBACK_KIND,
    HAND_AUTO_CALLBACK_KIND,
    HAND_DRAW_CALLBACK_KIND,
    HAND_MANUAL_CALLBACK_KIND,
    HAND_POINT_BOX_SIZE_FRAC_BASE,
    HAND_POINT_GRID_SIZE,
    HAND_POINT_GRID_SIZE_FINE,
    HAND_POINT_PREVIEW_MAX_DIM,
    HAND_REDO4_CALLBACK_KIND,
    HAND_REDO_CALLBACK_KIND,
    LORA_SWITCH_CALLBACK_KIND,
    LORA_SWITCH_TOGGLE_CALLBACK_PREFIX,
    MORE_CALLBACK_KIND,
    OUTLINE_CALLBACK_KIND,
    OUTLINE_WIDTH_CALLBACK_KINDS,
    PAINT_REGIONS_CALLBACK_KIND,
    SHOW_PROMPT_CALLBACK_KIND,
    SWITCH_MODEL_CALLBACK_KIND,
    SWITCH_MODEL_PICK_CALLBACK_PREFIX,
    TAGCHECK_TOKEN_LIMIT,
    TELEGRAM_ONLY_FILENAME_PREFIX,
    TELEGRAM_PHOTO_SIZE_LIMIT,
    TELEGRAM_STICKER_SIZE_LIMIT,
    UPSCALE_CUSTOM_CALLBACK_KIND,
    UPSCALE_DEFAULTS_CALLBACK_KIND,
    UPSCALE_PROMPT_CALLBACK_KIND,
    UPSCALE_PROMPT_ENTRY_TTL_SECONDS,
    _again_keyboard,
    _ask_kontext_painted_instruction,
    _build_upscale_prompt,
    _characters_keyboard,
    _checkpoint_labels,
    _consume_awaiting_character_edit,
    _consume_awaiting_character_rename,
    _consume_awaiting_kontext,
    _consume_awaiting_upscale_custom,
    _consume_awaiting_upscale_prompt,
    _deserialize_generation_params,
    _draw_hand_point_grid,
    _extract_file_id,
    _generate_from_prompt_keyboard,
    _hand_mode_keyboard,
    _hand_point_keyboard,
    _merge_tag_results,
    _parse_upscale_custom_input,
    _post_process_keyboard,
    _raw_prompt_copy_text,
    _resolve_effective_prompt,
    _resolve_tag_sources,
    _run_reporting_errors,
    _serialize_generation_params,
    _split_negative_prompt,
    _strip_prompt_weight,
    _tag_match_line,
    _tag_prompt_text,
    _tag_results_keyboard,
    _tagcheck_lines,
    _TagMatch,
    _upscale_confirm_keyboard,
    _upscale_mode_keyboard,
    character_command,
    expand_plus_weights,
    hand_point_callback,
    hand_point_density_callback,
    model_callback,
    postprocess_callback,
    reload_command,
    start,
    switch_loras_callback,
    switch_model_pick_callback,
)
from comfytelegram.profiles import LoraDefault, ModelProfile, ProfileDefaults
from comfytelegram.prompt_refs import ReferenceExpander
from comfytelegram.settings import Settings
from comfytelegram.storage import IMAGE_FORMAT_PNG
from comfytelegram.tags import TagResult, TagSource
from comfytelegram.topics import NO_TOPIC
from comfytelegram.workflows import GenerationParams, LoraSpec, RegionSpec


def _settings(**overrides) -> Settings:
    # _env_file=None: don't let the real repo-root .env (if present) leak
    # into these tests — Settings should only reflect what's passed here.
    return Settings(_env_file=None, telegram_bot_token="test-token", **overrides)


def test_split_negative_prompt_pulls_out_comma_separated_tags():
    positive, negative = _split_negative_prompt("1girl, outdoors, -blurry, -watermark")
    assert positive == "1girl, outdoors"
    assert negative == "blurry, watermark"


def test_split_negative_prompt_handles_space_separated_tokens():
    positive, negative = _split_negative_prompt("a cute cat -blurry -watermark")
    assert positive == "a cute cat"
    assert negative == "blurry, watermark"


def test_split_negative_prompt_leaves_mid_word_hyphens_alone():
    positive, negative = _split_negative_prompt("a well-lit room")
    assert positive == "a well-lit room"
    assert negative == ""


def test_split_negative_prompt_handles_leading_negative_token():
    positive, negative = _split_negative_prompt("-lonely, a cat")
    assert positive == "a cat"
    assert negative == "lonely"


def test_split_negative_prompt_with_no_negatives_is_unchanged():
    positive, negative = _split_negative_prompt("a cat in a garden")
    assert positive == "a cat in a garden"
    assert negative == ""


def test_split_negative_prompt_handles_a_dash_block_separator():
    positive, negative = _split_negative_prompt(
        "1girl, outdoors\n---\nblurry, watermark, bad anatomy"
    )
    assert positive == "1girl, outdoors"
    assert negative == "blurry, watermark, bad anatomy"


def test_split_negative_prompt_block_separator_normalizes_newline_separated_tags():
    positive, negative = _split_negative_prompt("1girl\noutdoors\n---\nblurry\nwatermark")
    assert positive == "1girl, outdoors"
    assert negative == "blurry, watermark"


def test_split_negative_prompt_block_separator_ignores_mid_word_hyphens():
    positive, negative = _split_negative_prompt("a well-lit room\n---\nblurry")
    assert positive == "a well-lit room"
    assert negative == "blurry"


def test_split_negative_prompt_treats_newlines_like_commas_without_a_block_separator():
    positive, negative = _split_negative_prompt("1girl\noutdoors\n-blurry\n-watermark")
    assert positive == "1girl, outdoors"
    assert negative == "blurry, watermark"


def test_build_upscale_prompt_does_not_duplicate_a_plus_prefixed_character():
    # the round-tripped copy arrives already expanded, so the "character prompt
    # is already in it" guard has to compare like with like
    storage = MagicMock()
    storage.get_override.return_value = None
    storage.get_active_character_name.return_value = "aria"
    storage.get_character.return_value = {
        "positive_prompt": "+red hair",
        "negative_prompt": "+bad anatomy",
    }
    profile = ModelProfile(match=["*"], display_name="p")
    params = GenerationParams(checkpoint="p", positive_prompt="", negative_prompt="")
    positive, negative = _build_upscale_prompt(
        storage,
        1,
        params,
        [profile],
        "(red hair:1.1), smile",
        "(bad anatomy:1.1)",
    )
    assert positive == "(red hair:1.1), smile"
    assert negative == "(bad anatomy:1.1)"


def test_build_upscale_prompt_expands_a_plus_in_the_active_character():
    storage = MagicMock()
    storage.get_override.return_value = None
    storage.get_active_character_name.return_value = "aria"
    storage.get_character.return_value = {
        "positive_prompt": "+red hair",
        "negative_prompt": "+bad anatomy",
    }
    profile = ModelProfile(match=["*"], display_name="p")
    params = GenerationParams(checkpoint="p", positive_prompt="", negative_prompt="")
    positive, negative = _build_upscale_prompt(storage, 1, params, [profile], "smile", "blurry")
    assert positive == "(red hair:1.1), smile"
    assert negative == "(bad anatomy:1.1), blurry"


def test_expand_plus_weights_maps_pluses_to_comfy_weights():
    assert expand_plus_weights("+smile") == "(smile:1.1)"
    assert expand_plus_weights("1girl, ++smile, outdoors") == "1girl, (smile:1.2), outdoors"
    assert expand_plus_weights("+" * 9 + "smile") == "(smile:1.9)"


def test_expand_plus_weights_weights_to_the_next_comma():
    # `+` weights everything up to the next comma, so a multi-word tag works
    # without brackets, but a comma-separated tag list doesn't get swallowed.
    assert expand_plus_weights("+brown hair, blue eyes") == "(brown hair:1.1), blue eyes"
    # a following "+token" always ends the weight, never gets swallowed by it
    assert expand_plus_weights("+a +b") == "(a:1.1) (b:1.1)"


def test_expand_plus_weights_leaves_other_text_alone():
    # mid-word pluses, a "+" glued to another token, more than nine pluses
    # (past 1.9 the shorthand stops making sense), and ComfyUI's own syntax.
    assert expand_plus_weights("c++") == "c++"
    assert expand_plus_weights("+" * 10 + "smile") == "+" * 10 + "smile"
    assert expand_plus_weights("(smile:1.5), [dog]") == "(smile:1.5), [dog]"
    # a "+" glued to something else, or to a bracket/colon, isn't a weight
    assert expand_plus_weights("+a+b") == "+a+b"
    assert expand_plus_weights("+a] b") == "+a] b"


def test_expand_plus_weights_keeps_a_parenthesised_tag_whole():
    # booru names carry parentheses, and ComfyUI's weight parser counts nesting,
    # so the group stays balanced.
    assert expand_plus_weights("+hammer_(sunset_beach)") == "(hammer_(sunset_beach):1.1)"


def test_expand_plus_weights_keeps_an_existing_explicit_weight():
    # `+smile:1.5` must not become the invalid `(smile:1.5:1.1)` — the pluses
    # are dropped and the user's own weight is wrapped. The phrase form works
    # too.
    assert expand_plus_weights("+smile:1.5") == "(smile:1.5)"
    assert expand_plus_weights("+brown hair:1.5") == "(brown hair:1.5)"


def test_expand_plus_weights_never_wraps_an_unbalanced_paren():
    # a typo'd tag with an unclosed parenthesis is left literal rather than
    # wrapped into a group ComfyUI's nesting count can't balance
    assert expand_plus_weights("+a(b:1.5") == "+a(b:1.5"
    assert expand_plus_weights("+a)b:1.5") == "+a)b:1.5"
    assert expand_plus_weights("+a(b") == "+a(b"
    assert expand_plus_weights("+a(") == "+a("


def test_expand_plus_weights_drops_a_plus_with_nothing_behind_it():
    # a lone "+" is never a tag; it would only reach CLIP as noise
    assert expand_plus_weights("1 + 2") == "1  2"
    assert expand_plus_weights("+") == ""


def test_expand_plus_weights_does_not_wrap_a_directive_tag():
    # `+<ra>` would become `(<ra>:1.1)`, and extracting the artist would leave a
    # junk `(…:1.1)` conditioning the run — the "+" is dropped instead.
    assert expand_plus_weights("1girl, +<ra>, forest") == "1girl, <ra>, forest"
    assert expand_plus_weights("+<lora:foo>") == "<lora:foo>"
    assert expand_plus_weights("+<ar:2:3>") == "<ar:2:3>"
    assert expand_plus_weights("+$alice") == "$alice"


def test_resolve_effective_prompt_expands_a_plus_inside_a_reference():
    # `$name` is expanded first, so a "+" saved in a character prompt behaves
    # like one typed at the start of a tag — and `+$name` weights the tag the
    # reference inserts rather than the whole reference.
    references = ReferenceExpander(
        [{"name": "aria", "positive_prompt": "+red hair", "negative_prompt": ""}], []
    )
    effective_prompt, _extra_negative, _raw_positive, _raw_negative = _resolve_effective_prompt(
        "$aria, outdoors", None, references
    )
    assert effective_prompt == "(red hair:1.1), outdoors"


def test_resolve_effective_prompt_expands_a_plus_in_the_active_character():
    # the active character is folded in before the weights are read, so a "+"
    # saved in its prompt means the same as one typed by hand
    character = {"positive_prompt": "+red hair", "negative_prompt": "+bad anatomy"}
    effective_prompt, extra_negative, _raw_positive, _raw_negative = _resolve_effective_prompt(
        "outdoors", character
    )
    assert effective_prompt == "(red hair:1.1), outdoors"
    assert extra_negative == "(bad anatomy:1.1)"


def test_tagcheck_strips_a_plus_prefix_before_lookup():
    assert _strip_prompt_weight("+smile") == "smile"
    assert _strip_prompt_weight("++smile") == "smile"
    assert _strip_prompt_weight("(smile:1.2)") == "smile"
    assert _strip_prompt_weight("c++") == "c++"


def test_resolve_effective_prompt_expands_plus_weights_on_both_sides():
    effective_prompt, extra_negative, raw_positive, raw_negative = _resolve_effective_prompt(
        "1girl, +smile, -+blurry", None
    )
    assert effective_prompt == "1girl, (smile:1.1)"
    assert extra_negative == "(blurry:1.1)"
    # "as typed" keeps the pluses, so "✏️ Prompt" round-trips and re-expands
    assert raw_positive == "1girl, +smile"
    assert raw_negative == "+blurry"


def test_resolve_effective_prompt_expands_plus_weights_across_a_block_separator():
    effective_prompt, extra_negative, raw_positive, raw_negative = _resolve_effective_prompt(
        "+1girl\n---\n++blurry", None
    )
    assert effective_prompt == "(1girl:1.1)"
    assert extra_negative == "(blurry:1.2)"
    assert raw_positive == "+1girl"
    assert raw_negative == "++blurry"


def test_resolve_effective_prompt_without_a_character():
    effective_prompt, extra_negative, raw_positive, raw_negative = _resolve_effective_prompt(
        "1girl, -blurry", None
    )
    assert effective_prompt == "1girl"
    assert extra_negative == "blurry"
    assert raw_positive == "1girl"
    assert raw_negative == "blurry"


def test_resolve_effective_prompt_folds_in_the_active_character():
    character = {"positive_prompt": "aria, red hair", "negative_prompt": "bad anatomy"}
    effective_prompt, extra_negative, raw_positive, raw_negative = _resolve_effective_prompt(
        "outdoors, -blurry", character
    )
    assert effective_prompt == "aria, red hair, outdoors"
    assert extra_negative == "bad anatomy, blurry"
    assert raw_positive == "outdoors"
    assert raw_negative == "blurry"


def test_raw_prompt_copy_text_joins_positive_and_negative_with_block_separator():
    assert _raw_prompt_copy_text("1girl, outdoors", "blurry") == "1girl, outdoors\n---\nblurry"


def test_raw_prompt_copy_text_is_positive_only_without_a_negative():
    assert _raw_prompt_copy_text("1girl, outdoors", "") == "1girl, outdoors"


def test_post_process_keyboard_scopes_every_button_to_result_id():
    """Across both pages — a button that lost its result_id would act on
    the wrong image, which no amount of page shuffling should make
    possible."""
    callback_data = [
        b.callback_data
        for page in (1, 2)
        for row in _post_process_keyboard("abc123", page).inline_keyboard
        for b in row
    ]
    assert "pp:upscale:abc123" in callback_data
    assert "pp:homogenize:abc123" in callback_data
    assert "pp:face:abc123" in callback_data
    assert "pp:hand:abc123" in callback_data
    assert "pp:fix_draw:abc123" in callback_data
    assert f"pp:{DETAIL_PROMPT_CALLBACK_KIND}:abc123" in callback_data
    assert "pp:archive:abc123" in callback_data
    assert "pp:analyze_only:abc123" in callback_data
    assert f"pp:{ANALYZE_PROMPT_CALLBACK_KIND}:abc123" in callback_data
    assert "pp:deep_analyze:abc123" in callback_data
    assert "pp:show_prompt:abc123" in callback_data


def test_post_process_keyboard_page_one_is_the_working_set():
    """Page 1 pairs like with like: the three whole-frame operations, then
    the two detailers, then the two read/export buttons, then the toggle.
    Everything on it either starts a ComfyUI run or hands back the image —
    see `_post_process_keyboard`."""
    rows = [
        [b.callback_data for b in row] for row in _post_process_keyboard("abc123").inline_keyboard
    ]
    assert rows == [
        ["pp:upscale:abc123", "pp:fix_draw:abc123", "pp:kontext:abc123"],
        # Three wide, uniquely: "✏️ Detail Prompt" retargets the two
        # detailers next to it, so it belongs on their row.
        ["pp:face:abc123", "pp:hand:abc123", f"pp:{DETAIL_PROMPT_CALLBACK_KIND}:abc123"],
        ["pp:archive:abc123", "pp:show_prompt:abc123"],
        [f"pp:{MORE_CALLBACK_KIND}:abc123"],
    ]


def test_post_process_keyboard_page_two_holds_the_rest_and_a_way_back():
    rows = [
        [b.callback_data for b in row]
        for row in _post_process_keyboard("abc123", page=2).inline_keyboard
    ]
    assert rows == [
        [f"pp:{PAINT_REGIONS_CALLBACK_KIND}:abc123", f"pp:{COPY_POSE_CALLBACK_KIND}:abc123"],
        ["pp:homogenize:abc123", "pp:analyze_only:abc123"],
        ["pp:deep_analyze:abc123", f"pp:{ANALYZE_PROMPT_CALLBACK_KIND}:abc123"],
        [
            f"pp:{BG_REMOVE_CALLBACK_KIND}:abc123",
            f"pp:{OUTLINE_CALLBACK_KIND}:abc123",
            f"pp:{CROP_CALLBACK_KIND}:abc123",
        ],
        [f"pp:{SWITCH_MODEL_CALLBACK_KIND}:abc123", f"pp:{LORA_SWITCH_CALLBACK_KIND}:abc123"],
        [f"pp:{BACK_CALLBACK_KIND}:abc123"],
    ]


def test_post_process_keyboard_pages_share_no_buttons():
    """A button on both pages would be a maintenance trap — the split has
    to be a partition, not an overlap."""
    page_one = {
        b.callback_data for row in _post_process_keyboard("abc123").inline_keyboard for b in row
    }
    page_two = {
        b.callback_data
        for row in _post_process_keyboard("abc123", page=2).inline_keyboard
        for b in row
    }
    shared = (page_one & page_two) - {
        f"pp:{MORE_CALLBACK_KIND}:abc123",
        f"pp:{BACK_CALLBACK_KIND}:abc123",
    }
    assert shared == set()


def test_upscale_confirm_keyboard_scopes_both_buttons_to_result_id():
    keyboard = _upscale_confirm_keyboard("abc123")
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert "pp:upscale_confirmed:abc123" in callback_data
    assert "pp:upscale_cancelled:abc123" in callback_data


def test_upscale_mode_keyboard_scopes_both_buttons_to_result_id():
    keyboard = _upscale_mode_keyboard("abc123")
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert f"pp:{UPSCALE_DEFAULTS_CALLBACK_KIND}:abc123" in callback_data
    assert f"pp:{UPSCALE_CUSTOM_CALLBACK_KIND}:abc123" in callback_data


def test_parse_upscale_custom_input_reads_two_numbers():
    assert _parse_upscale_custom_input("0.35 0.3", 0.2, 0.4) == (0.35, 0.3)


def test_parse_upscale_custom_input_accepts_a_comma():
    assert _parse_upscale_custom_input("0.35, 0.3", 0.2, 0.4) == (0.35, 0.3)


def test_parse_upscale_custom_input_dash_keeps_the_live_default():
    assert _parse_upscale_custom_input("- 0.3", 0.2, 0.4) == (0.2, 0.3)
    assert _parse_upscale_custom_input("0.35 -", 0.2, 0.4) == (0.35, 0.4)


def test_parse_upscale_custom_input_rejects_wrong_token_count():
    assert _parse_upscale_custom_input("0.35", 0.2, 0.4) is None
    assert _parse_upscale_custom_input("0.35 0.3 0.1", 0.2, 0.4) is None


def test_parse_upscale_custom_input_rejects_non_numeric_tokens():
    assert _parse_upscale_custom_input("high low", 0.2, 0.4) is None


def test_again_keyboard_scopes_button_to_snapshot_id():
    keyboard = _again_keyboard("snap123")
    button = keyboard.inline_keyboard[0][0]
    assert button.callback_data == "again:snap123"


def test_generate_from_prompt_keyboard_scopes_button_to_prompt_id():
    keyboard = _generate_from_prompt_keyboard("prompt123", "1girl, outdoors")
    generate_button, copy_button = keyboard.inline_keyboard[0]
    assert generate_button.callback_data == "genp:prompt123"
    assert copy_button.copy_text.text == "1girl, outdoors"


def test_generate_from_prompt_keyboard_omits_copy_button_past_telegram_limit():
    keyboard = _generate_from_prompt_keyboard("prompt123", "x" * 257)
    (row,) = keyboard.inline_keyboard
    assert len(row) == 1
    assert row[0].callback_data == "genp:prompt123"


def test_generate_from_prompt_keyboard_includes_copy_button_at_telegram_limit():
    keyboard = _generate_from_prompt_keyboard("prompt123", "x" * 256)
    _generate_button, copy_button = keyboard.inline_keyboard[0]
    assert copy_button.copy_text.text == "x" * 256


def test_tag_prompt_text_replaces_underscores_with_spaces():
    assert _tag_prompt_text("blue_eyes") == "blue eyes"


def test_tag_prompt_text_leaves_spaceless_tags_unchanged():
    assert _tag_prompt_text("smile") == "smile"


def test_tag_results_keyboard_copies_spaces_but_displays_underscores():
    result = TagResult(source=TagSource.DANBOORU, name="blue_eyes", category=0, post_count=1000)
    keyboard = _tag_results_keyboard([_TagMatch("blue_eyes", (result,))])
    (button,) = keyboard.inline_keyboard[0]
    assert button.text == "📋 blue_eyes"
    assert button.copy_text.text == "blue eyes"


def _tag_result(
    name: str,
    post_count: int,
    source: TagSource = TagSource.DANBOORU,
    category: int = 0,
    matched_alias: str | None = None,
) -> TagResult:
    return TagResult(
        source=source,
        name=name,
        category=category,
        post_count=post_count,
        matched_alias=matched_alias,
    )


def test_merge_tag_results_groups_a_tag_both_dictionaries_know():
    results = [
        _tag_result("1girl", 5_000_000),
        _tag_result("1girl", 4_000_000, source=TagSource.E621),
        _tag_result("1girl_solo", 1_000_000),
    ]
    matches = _merge_tag_results(results)
    assert [m.name for m in matches] == ["1girl", "1girl_solo"]
    assert [e.source for e in matches[0].entries] == [TagSource.DANBOORU, TagSource.E621]
    assert len(matches[1].entries) == 1


def test_merge_tag_results_orders_rows_by_combined_post_count_not_one_source_count():
    # "fox" is known to both dictionaries, so its combined count beats
    # "fox_ears" even though fox_ears is the bigger single-source row — the
    # combined count is the number the line displays, so it's the ranking.
    results = [
        _tag_result("fox_ears", 500_000, source=TagSource.E621),
        _tag_result("fox", 400_000),
        _tag_result("fox", 300_000, source=TagSource.E621),
    ]
    assert [m.name for m in _merge_tag_results(results)] == ["fox", "fox_ears"]


def test_merge_tag_results_keeps_search_order_for_equal_combined_counts():
    results = [
        _tag_result("fox_ears", 500_000, source=TagSource.E621),
        _tag_result("fox", 300_000, source=TagSource.E621),
        _tag_result("fox", 200_000),
    ]
    assert [m.name for m in _merge_tag_results(results)] == ["fox_ears", "fox"]


def test_merge_tag_results_keeps_fuzzy_order_when_nothing_merges():
    # `search`'s fuzzy fallback ranks by closeness of match first, and with
    # nothing to merge there is no combined count to re-rank by: a popular
    # near-miss must not jump ahead of the closest match just because
    # `/tags` searched a single dictionary.
    results = [
        _tag_result("girl", 100, source=TagSource.E621),
        _tag_result("grill", 500_000, source=TagSource.E621),
    ]
    assert [m.name for m in _merge_tag_results(results)] == ["girl", "grill"]


def test_merge_tag_results_orders_a_merged_group_by_source_not_post_count():
    # The line always reads "danbooru+e621", so the two dictionaries don't
    # swap places between searches as their post counts shift.
    results = [
        _tag_result("fox", 500_000, source=TagSource.E621, category=5),
        _tag_result("fox", 400_000),
    ]
    (match,) = _merge_tag_results(results)
    assert [e.source for e in match.entries] == [TagSource.DANBOORU, TagSource.E621]


def test_tag_match_line_shows_one_source_per_row_as_before():
    result = _tag_result("fox", 50_000, source=TagSource.E621, category=5)
    assert _tag_match_line(_TagMatch("fox", (result,))) == "fox (e621/species) — 50,000 posts"


def test_tag_match_line_merges_both_sources_into_one_combined_post_count():
    entries = (
        _tag_result("1girl", 5_000_000),
        _tag_result("1girl", 4_000_000, source=TagSource.E621),
    )
    assert (
        _tag_match_line(_TagMatch("1girl", entries))
        == "1girl (danbooru+e621/general) — 9,000,000 posts"
    )


def test_tag_match_line_spells_out_categories_when_the_two_dictionaries_disagree():
    entries = (
        _tag_result("fox", 400_000),
        _tag_result("fox", 500_000, source=TagSource.E621, category=5),
    )
    assert (
        _tag_match_line(_TagMatch("fox", entries))
        == "fox (danbooru/general, e621/species) — 900,000 posts"
    )


def test_tag_match_line_notes_a_shared_alias_once():
    entries = (
        _tag_result("anthro", 4_000_000, matched_alias="antro"),
        _tag_result("anthro", 3_000_000, source=TagSource.E621, matched_alias="antro"),
    )
    assert _tag_match_line(_TagMatch("anthro", entries)) == (
        'anthro (danbooru+e621/general) — 7,000,000 posts [via alias "antro"]'
    )


def test_tag_match_line_attributes_differing_aliases_to_their_own_source():
    entries = (
        _tag_result("anthro", 4_000_000, matched_alias="anthropomorphic"),
        _tag_result("anthro", 3_000_000, source=TagSource.E621, matched_alias="antro"),
    )
    assert _tag_match_line(_TagMatch("anthro", entries)) == (
        "anthro (danbooru+e621/general) — 7,000,000 posts "
        '[danbooru via alias "anthropomorphic", e621 via alias "antro"]'
    )


def test_tag_match_line_notes_an_alias_only_for_the_source_that_matched_through_one():
    # danbooru knows "anthro" as a tag name of its own; only e621 got there
    # through an alias, and the note must not claim both did.
    entries = (
        _tag_result("anthro", 4_000_000),
        _tag_result("anthro", 3_000_000, source=TagSource.E621, matched_alias="antro"),
    )
    assert _tag_match_line(_TagMatch("anthro", entries)) == (
        'anthro (danbooru+e621/general) — 7,000,000 posts [e621 via alias "antro"]'
    )


def test_tag_results_keyboard_gives_a_merged_tag_a_single_button():
    entries = (
        _tag_result("1girl", 5_000_000),
        _tag_result("1girl", 4_000_000, source=TagSource.E621),
    )
    keyboard = _tag_results_keyboard([_TagMatch("1girl", entries)])
    assert len(keyboard.inline_keyboard) == 1
    (button,) = keyboard.inline_keyboard[0]
    assert button.text == "📋 1girl"
    assert button.copy_text.text == "1girl"


def test_characters_keyboard_marks_active_character():
    characters = [{"name": "fox"}, {"name": "wolf"}]
    keyboard = _characters_keyboard(characters, active="fox")
    labels = {b.text: b.callback_data for row in keyboard.inline_keyboard for b in row}
    assert labels["✅ fox"] == "char:activate:fox"
    assert labels["wolf"] == "char:activate:wolf"
    assert "char:clear" in labels.values()


def test_characters_keyboard_colours_active_character_and_clear_button():
    keyboard = _characters_keyboard([{"name": "fox"}, {"name": "wolf"}], active="fox")
    styles = {b.text: b.style for row in keyboard.inline_keyboard for b in row}
    assert styles["✅ fox"] == "primary"
    assert styles["wolf"] is None
    assert styles["❌ Clear active character"] == "danger"


def test_again_keyboard_is_green():
    button = _again_keyboard("snap123").inline_keyboard[0][0]
    assert button.style == "success"


def test_characters_keyboard_has_no_clear_button_when_none_active():
    keyboard = _characters_keyboard([{"name": "fox"}], active=None)
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert "char:clear" not in callback_data


def test_characters_keyboard_includes_an_edit_button_per_character():
    characters = [{"name": "fox"}, {"name": "wolf"}]
    keyboard = _characters_keyboard(characters, active="fox")
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert "char:edit:fox" in callback_data
    assert "char:edit:wolf" in callback_data


def test_characters_keyboard_includes_a_rename_button_per_character():
    characters = [{"name": "fox"}, {"name": "wolf"}]
    keyboard = _characters_keyboard(characters, active="fox")
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert "char:rename:fox" in callback_data
    assert "char:rename:wolf" in callback_data


def _character_command_update(text: str) -> MagicMock:
    update = MagicMock()
    update.effective_user.id = 7
    update.effective_chat.id = 42
    update.effective_message.text = text
    update.effective_message.reply_text = AsyncMock()
    return update


def _character_command_context(storage) -> MagicMock:
    context = MagicMock()
    context.bot_data = {"settings": _settings(), "storage": storage}
    return context


@pytest.mark.asyncio
async def test_character_subcommands_match_on_word_boundaries():
    """ "/character savehouse x | y" must not save a character called
    "house" — the subcommand only counts as its own word (same pattern as
    `/fav`)."""
    for text in ("/character savehouse x | y", "/character deletehouse"):
        update = _character_command_update(text)
        storage = MagicMock()
        await character_command(update, _character_command_context(storage))
        storage.save_character.assert_not_called()
        storage.delete_character.assert_not_called()
        assert update.effective_message.reply_text.await_args.args[0] == CHARACTER_HELP


@pytest.mark.asyncio
async def test_character_save_and_delete_subcommands():
    update = _character_command_update("/character save fox | a fox | pointy ears")
    storage = MagicMock()
    await character_command(update, _character_command_context(storage))
    storage.save_character.assert_called_once_with(42, "fox", "a fox", "pointy ears")

    update = _character_command_update("/character delete fox")
    storage.get_character.return_value = {"name": "fox"}
    await character_command(update, _character_command_context(storage))
    storage.delete_character.assert_called_once_with(42, "fox")


@pytest.mark.asyncio
async def test_consume_awaiting_character_edit_returns_false_when_not_pending():
    update = MagicMock()
    context = MagicMock()
    context.chat_data = {}
    context.bot_data = {"storage": MagicMock()}

    assert await _consume_awaiting_character_edit(update, context) is False
    context.bot_data["storage"].save_character.assert_not_called()


@pytest.mark.asyncio
async def test_consume_awaiting_character_edit_saves_the_new_prompt():
    message = AsyncMock()
    message.text = "new positive | new negative"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 42

    storage = MagicMock()
    storage.get_character.return_value = {"positive_prompt": "old", "negative_prompt": ""}
    context = MagicMock()
    context.chat_data = {"awaiting_character_edit": {NO_TOPIC: "fox"}}
    context.bot_data = {"storage": storage}

    assert await _consume_awaiting_character_edit(update, context) is True

    storage.save_character.assert_called_once_with(42, "fox", "new positive", "new negative")
    assert "awaiting_character_edit" not in context.chat_data
    message.reply_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_consume_awaiting_character_edit_rejects_an_empty_positive_prompt():
    message = AsyncMock()
    message.text = "| just a negative"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 42

    storage = MagicMock()
    storage.get_character.return_value = {"positive_prompt": "old", "negative_prompt": ""}
    context = MagicMock()
    context.chat_data = {"awaiting_character_edit": {NO_TOPIC: "fox"}}
    context.bot_data = {"storage": storage}

    assert await _consume_awaiting_character_edit(update, context) is True

    storage.save_character.assert_not_called()


@pytest.mark.asyncio
async def test_consume_awaiting_character_rename_returns_false_when_not_pending():
    update = MagicMock()
    context = MagicMock()
    context.chat_data = {}
    context.bot_data = {"storage": MagicMock()}

    assert await _consume_awaiting_character_rename(update, context) is False
    context.bot_data["storage"].rename_character.assert_not_called()


@pytest.mark.asyncio
async def test_consume_awaiting_character_rename_renames():
    message = AsyncMock()
    message.text = "vixen"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 42

    storage = MagicMock()
    storage.get_character.side_effect = lambda chat_id, name: (
        {"positive_prompt": "old", "negative_prompt": ""} if name == "fox" else None
    )
    context = MagicMock()
    context.chat_data = {"awaiting_character_rename": {NO_TOPIC: "fox"}}
    context.bot_data = {"storage": storage}

    assert await _consume_awaiting_character_rename(update, context) is True

    storage.rename_character.assert_called_once_with(42, "fox", "vixen")
    assert "awaiting_character_rename" not in context.chat_data
    message.reply_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_consume_awaiting_character_rename_rejects_an_invalid_name():
    message = AsyncMock()
    message.text = "not a valid name!"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 42

    storage = MagicMock()
    storage.get_character.return_value = {"positive_prompt": "old", "negative_prompt": ""}
    context = MagicMock()
    context.chat_data = {"awaiting_character_rename": {NO_TOPIC: "fox"}}
    context.bot_data = {"storage": storage}

    assert await _consume_awaiting_character_rename(update, context) is True

    storage.rename_character.assert_not_called()


@pytest.mark.asyncio
async def test_consume_awaiting_character_rename_rejects_a_name_already_taken():
    message = AsyncMock()
    message.text = "wolf"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 42

    storage = MagicMock()
    storage.get_character.return_value = {"positive_prompt": "old", "negative_prompt": ""}
    context = MagicMock()
    context.chat_data = {"awaiting_character_rename": {NO_TOPIC: "fox"}}
    context.bot_data = {"storage": storage}

    assert await _consume_awaiting_character_rename(update, context) is True

    storage.rename_character.assert_not_called()


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_custom_returns_false_when_not_pending():
    update = MagicMock()
    context = MagicMock()
    context.chat_data = {}
    context.bot_data = {"storage": MagicMock()}

    assert await _consume_awaiting_upscale_custom(update, context) is False


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_custom_runs_with_the_parsed_override():
    message = AsyncMock()
    message.text = "0.35 0.3"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = MagicMock()
    context.chat_data = {"awaiting_upscale_custom": {NO_TOPIC: "abc123"}}
    context.bot_data = {
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
    }
    # The customize path measures the source image (already-large-image
    # gate) before post-processing it too — needs real PNG bytes, not
    # arbitrary placeholder bytes.
    source_png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(source_png, format="PNG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(source_png.getvalue()))
        )
    )

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_custom(update, context) is True

    assert "awaiting_upscale_custom" not in context.chat_data
    post_process_mock.assert_awaited_once()
    assert post_process_mock.await_args.args[1] == "upscale"
    assert post_process_mock.await_args.kwargs["upscale_denoise_override"] == 0.35
    assert post_process_mock.await_args.kwargs["tile_controlnet_strength_override"] == 0.3
    message.reply_photo.assert_awaited_once()
    storage.store_pending_result.assert_called_once()


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_custom_dash_keeps_the_live_default():
    message = AsyncMock()
    message.text = "0.35 -"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    # No tile_controlnet on this profile — its own field default (0.4) is
    # what "-" should resolve to (see resolve_live_upscale_defaults).
    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = MagicMock()
    context.chat_data = {"awaiting_upscale_custom": {NO_TOPIC: "abc123"}}
    context.bot_data = {
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
    }
    source_png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(source_png, format="PNG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(source_png.getvalue()))
        )
    )

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_custom(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_denoise_override"] == 0.35
    assert post_process_mock.await_args.kwargs["tile_controlnet_strength_override"] == 0.4


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_custom_rejects_unparseable_input():
    message = AsyncMock()
    message.text = "not numbers"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = MagicMock()
    context.chat_data = {"awaiting_upscale_custom": {NO_TOPIC: "abc123"}}
    context.bot_data = {
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
    }

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        assert await _consume_awaiting_upscale_custom(update, context) is True

    post_process_mock.assert_not_called()
    message.reply_text.assert_awaited_once()
    assert "Couldn't read that" in message.reply_text.await_args.args[0]


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_custom_handles_an_expired_result():
    message = AsyncMock()
    message.text = "0.35 0.3"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    storage = MagicMock()
    storage.get_pending_result.return_value = None
    context = MagicMock()
    context.chat_data = {"awaiting_upscale_custom": {NO_TOPIC: "abc123"}}
    context.bot_data = {"storage": storage}

    assert await _consume_awaiting_upscale_custom(update, context) is True

    message.reply_text.assert_awaited_once()
    assert "expired" in message.reply_text.await_args.args[0]


def test_extract_file_id_prefers_largest_photo_size():
    sent = MagicMock(document=None)
    sent.photo = [MagicMock(file_id="small"), MagicMock(file_id="large")]
    assert _extract_file_id(sent) == "large"


def test_extract_file_id_falls_back_to_document():
    sent = MagicMock(photo=[])
    sent.document = MagicMock(file_id="doc123")
    assert _extract_file_id(sent) == "doc123"


def test_extract_file_id_raises_without_photo_or_document():
    sent = MagicMock(photo=[], document=None)
    with pytest.raises(ValueError):
        _extract_file_id(sent)


@pytest.mark.asyncio
async def test_start_installs_the_main_keyboard():
    message = AsyncMock()
    update = MagicMock()
    update.effective_message = message
    context = MagicMock()
    context.bot_data = {"settings": MagicMock(allowed_user_ids=None)}

    await start(update, context)

    message.reply_text.assert_awaited_once()
    _, kwargs = message.reply_text.await_args
    assert kwargs["reply_markup"] is _MAIN_KEYBOARD


@pytest.mark.asyncio
async def test_run_reporting_errors_returns_result_on_success():
    status_message = AsyncMock()

    async def _ok():
        return "done"

    result = await _run_reporting_errors(status_message, "Generation", "generation", _ok())

    assert result == "done"
    status_message.edit_text.assert_not_called()


@pytest.mark.asyncio
async def test_run_reporting_errors_reports_comfyui_error_and_returns_none():
    status_message = AsyncMock()

    async def _fail():
        raise ComfyUIError("boom")

    result = await _run_reporting_errors(status_message, "Generation", "generation", _fail())

    assert result is None
    status_message.edit_text.assert_awaited_once_with("Generation failed: boom")


@pytest.mark.asyncio
async def test_run_reporting_errors_reports_unexpected_exception_generically():
    status_message = AsyncMock()

    async def _fail():
        raise RuntimeError("kaboom")

    result = await _run_reporting_errors(status_message, "Upscaling", "post-processing", _fail())

    assert result is None
    status_message.edit_text.assert_awaited_once_with("Upscaling failed with an unexpected error.")


def test_resolve_tag_sources_prefix_override_wins_over_profile():
    profile = ModelProfile(match=["*"], display_name="x", tag_dictionary="danbooru")
    sources, remainder = _resolve_tag_sources("e621:fox ears", "ckpt.safetensors", [profile])
    assert sources == [TagSource.E621]
    assert remainder == "fox ears"


def test_resolve_tag_sources_prefix_override_is_case_insensitive():
    sources, remainder = _resolve_tag_sources("DANBOORU:1girl", None, [])
    assert sources == [TagSource.DANBOORU]
    assert remainder == "1girl"


def test_checkpoint_labels_disambiguates_versions_sharing_one_profile():
    profile = ModelProfile(match=["furrytoonmix_*"], display_name="FurryToonMix XL")
    labels = _checkpoint_labels(
        ["furrytoonmix_v2.safetensors", "furrytoonmix_v3.safetensors"], [profile]
    )
    assert labels == [
        "FurryToonMix XL (furrytoonmix_v2)",
        "FurryToonMix XL (furrytoonmix_v3)",
    ]


def test_checkpoint_labels_leaves_unique_display_names_alone():
    profiles = [
        ModelProfile(match=["furry*"], display_name="FurryToonMix XL"),
        ModelProfile(match=["pony*"], display_name="PonyXL"),
    ]
    labels = _checkpoint_labels(["furrytoonmix_v3.safetensors", "ponyxl.safetensors"], profiles)
    assert labels == ["FurryToonMix XL", "PonyXL"]


def test_checkpoint_labels_falls_back_to_filename_without_a_matching_profile():
    labels = _checkpoint_labels(["unmatched.safetensors"], [])
    assert labels == ["unmatched.safetensors"]


@pytest.mark.asyncio
async def test_model_callback_close_action_deletes_the_message_without_touching_checkpoint():
    """The `/model` picker's own "✖ Close" button (`model:close`) — mirrors
    `/lora`'s and `/settings`' Close buttons. Must not fall through to the
    `int(index_str)` checkpoint-selection path."""
    query = AsyncMock()
    query.data = "model:close"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1
    context = MagicMock()
    context.bot_data = {"settings": MagicMock(allowed_user_ids=None), "available_checkpoints": []}

    await model_callback(update, context)

    query.answer.assert_awaited_once()
    query.message.delete.assert_awaited_once()
    query.edit_message_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_switch_model_button_opens_a_checkpoint_picker():
    query = AsyncMock()
    query.data = f"pp:{SWITCH_MODEL_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["fluffyfurry*"], display_name="FluffyFurry")
    other_profile = ModelProfile(match=["furrytoonmix_*"], display_name="FurryToonMix")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.bot_data["profiles"] = [profile, other_profile]
    context.bot_data["comfy_client"].list_checkpoints = AsyncMock(
        return_value=["fluffyfurry.safetensors", "furrytoonmix_v2.safetensors"]
    )

    await postprocess_callback(update, context)

    assert context.bot_data["available_checkpoints"] == [
        "fluffyfurry.safetensors",
        "furrytoonmix_v2.safetensors",
    ]
    query.message.reply_text.assert_awaited_once()
    markup = query.message.reply_text.await_args.kwargs["reply_markup"]
    buttons = [b for row in markup.inline_keyboard for b in row]
    labels = [b.text for b in buttons]
    assert "FluffyFurry" in labels
    assert "FurryToonMix" in labels
    assert "✖ Cancel" in labels
    pick = next(b for b in buttons if b.text == "FurryToonMix")
    assert pick.callback_data == f"{SWITCH_MODEL_PICK_CALLBACK_PREFIX}abc123:1"


@pytest.mark.asyncio
async def test_switch_model_pick_callback_close_deletes_the_picker_without_switching():
    query = AsyncMock()
    query.data = f"{SWITCH_MODEL_PICK_CALLBACK_PREFIX}abc123:close"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1
    context = MagicMock()
    context.bot_data = {"settings": MagicMock(allowed_user_ids=None)}

    await switch_model_pick_callback(update, context)

    query.answer.assert_awaited_once()
    query.message.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_switch_model_pick_callback_rejects_a_stale_index():
    query = AsyncMock()
    query.data = f"{SWITCH_MODEL_PICK_CALLBACK_PREFIX}abc123:5"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "available_checkpoints": ["a.safetensors"],
    }

    await switch_model_pick_callback(update, context)

    query.answer.assert_awaited_once()
    assert "stale" in query.answer.await_args.args[0]


@pytest.mark.asyncio
async def test_switch_model_pick_callback_alerts_on_an_expired_result():
    query = AsyncMock()
    query.data = f"{SWITCH_MODEL_PICK_CALLBACK_PREFIX}abc123:0"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1
    storage = MagicMock()
    storage.get_pending_result.return_value = None
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "available_checkpoints": ["a.safetensors"],
        "storage": storage,
    }

    await switch_model_pick_callback(update, context)

    query.answer.assert_awaited_once_with(
        "That result has expired — generate a new image.", show_alert=True
    )


@pytest.mark.asyncio
async def test_switch_model_pick_callback_switches_checkpoint_keeps_prompt_resets_loras():
    """The image's own resolved prompt/seed survive; checkpoint, tunables,
    and LoRAs all come from the *new* checkpoint's own profile (see
    `profiles.apply_checkpoint_switch`) — verified here through the actual
    `storage.store_pending_result` call, the mechanism every subsequent tap
    on this image relies on to see the switch."""
    query = AsyncMock()
    query.data = f"{SWITCH_MODEL_PICK_CALLBACK_PREFIX}abc123:1"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    old_profile = ModelProfile(match=["fluffyfurry*"], display_name="FluffyFurry")
    new_profile = ModelProfile(
        match=["furrytoonmix_*"],
        display_name="FurryToonMix",
        defaults=ProfileDefaults(cfg=5.0, clip_skip=-2),
        loras=[
            LoraDefault(name="ftm_on.safetensors", default_enabled=True),
            LoraDefault(name="ftm_off.safetensors", default_enabled=False),
        ],
    )
    storage = _pending_result_mock(old_profile, "masterpiece, a fox")
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "storage": storage,
        "profiles": [old_profile, new_profile],
        "available_checkpoints": ["fluffyfurry.safetensors", "furrytoonmix_v2.safetensors"],
    }

    await switch_model_pick_callback(update, context)

    storage.store_pending_result.assert_called_once()
    call_args = storage.store_pending_result.call_args.args
    assert call_args[0] == "abc123"
    assert call_args[1] == 1
    assert call_args[2] == "file123"
    assert call_args[3] == "source.png"
    switched = _deserialize_generation_params(call_args[4])
    assert switched.checkpoint == "furrytoonmix_v2.safetensors"
    assert switched.positive_prompt == "masterpiece, a fox"
    assert switched.cfg == 5.0
    assert switched.clip_skip == -2
    assert [lora.name for lora in switched.loras] == ["ftm_on.safetensors"]
    query.edit_message_text.assert_awaited_once()
    assert "FurryToonMix" in query.edit_message_text.await_args.args[0]


@pytest.mark.asyncio
async def test_lora_switch_button_shows_currently_active_loras_checked():
    query = AsyncMock()
    query.data = f"pp:{LORA_SWITCH_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(
        match=["fluffyfurry*"],
        display_name="FluffyFurry",
        loras=[
            LoraDefault(name="a.safetensors", default_enabled=False),
            LoraDefault(name="b.safetensors", default_enabled=True),
        ],
    )
    # The image's own params already carry "a" active (e.g. from a previous
    # switch), not just the profile's own default_enabled set — the
    # keyboard must reflect the image's actual current state.
    params = GenerationParams(
        checkpoint="fluffyfurry.safetensors",
        positive_prompt="a fox",
        negative_prompt="",
        loras=[LoraSpec(name="a.safetensors")],
    )
    storage = MagicMock()
    storage.get_pending_result.return_value = {
        "base_params": _serialize_generation_params(params),
        "chat_id": 1,
        "file_id": "file123",
        "filename": "source.png",
    }
    context = _postprocess_context(storage, profile)

    await postprocess_callback(update, context)

    query.message.reply_text.assert_awaited_once()
    markup = query.message.reply_text.await_args.kwargs["reply_markup"]
    toggle_labels = [b.text for row in markup.inline_keyboard[:-1] for b in row]
    assert toggle_labels == ["✅ a.safetensors", "◻️ b.safetensors"]


@pytest.mark.asyncio
async def test_lora_switch_button_reports_when_checkpoint_has_no_loras():
    query = AsyncMock()
    query.data = f"pp:{LORA_SWITCH_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["fluffyfurry*"], display_name="FluffyFurry")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)

    await postprocess_callback(update, context)

    query.message.reply_text.assert_awaited_once()
    assert "no LoRAs configured" in query.message.reply_text.await_args.args[0]


@pytest.mark.asyncio
async def test_switch_loras_callback_toggle_flips_the_bit_and_rerenders():
    query = AsyncMock()
    query.data = f"{LORA_SWITCH_TOGGLE_CALLBACK_PREFIX}t:abc123:0:1"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(
        match=["fluffyfurry*"],
        display_name="FluffyFurry",
        loras=[
            LoraDefault(name="a.safetensors", default_enabled=False),
            LoraDefault(name="b.safetensors", default_enabled=False),
        ],
    )
    storage = _pending_result_mock(profile, "a fox")
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "storage": storage,
        "profiles": [profile],
    }

    await switch_loras_callback(update, context)

    query.edit_message_reply_markup.assert_awaited_once()
    markup = query.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    toggle_labels = [b.text for row in markup.inline_keyboard[:-1] for b in row]
    assert toggle_labels == ["◻️ a.safetensors", "✅ b.safetensors"]
    storage.store_pending_result.assert_not_called()


@pytest.mark.asyncio
async def test_switch_loras_callback_apply_persists_the_selected_loras():
    query = AsyncMock()
    # mask 0b10 -> only index 1 ("b.safetensors") selected
    query.data = f"{LORA_SWITCH_TOGGLE_CALLBACK_PREFIX}a:abc123:2"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(
        match=["fluffyfurry*"],
        display_name="FluffyFurry",
        loras=[
            LoraDefault(name="a.safetensors", default_enabled=True),
            LoraDefault(name="b.safetensors", default_enabled=False),
        ],
    )
    storage = _pending_result_mock(profile, "a fox")
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "storage": storage,
        "profiles": [profile],
    }

    await switch_loras_callback(update, context)

    storage.store_pending_result.assert_called_once()
    call_args = storage.store_pending_result.call_args.args
    switched = _deserialize_generation_params(call_args[4])
    assert [lora.name for lora in switched.loras] == ["b.safetensors"]
    assert switched.positive_prompt == "a fox"
    query.edit_message_text.assert_awaited_once()
    assert "b.safetensors" in query.edit_message_text.await_args.args[0]


@pytest.mark.asyncio
async def test_switch_loras_callback_cancel_deletes_the_screen_without_changes():
    query = AsyncMock()
    query.data = f"{LORA_SWITCH_TOGGLE_CALLBACK_PREFIX}c:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1
    context = MagicMock()
    context.bot_data = {"settings": MagicMock(allowed_user_ids=None)}

    await switch_loras_callback(update, context)

    query.answer.assert_awaited_once()
    query.message.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_reload_command_reloads_profiles_and_reports_the_count():
    message = AsyncMock()
    status = AsyncMock()
    message.reply_text = AsyncMock(return_value=status)
    update = MagicMock()
    update.effective_message = message
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "storage": MagicMock(),
        "profiles": [],
    }

    profiles = [MagicMock(), MagicMock()]
    with patch(
        "comfytelegram.handlers.reload_profiles_and_discover",
        AsyncMock(return_value=(profiles, False)),
    ):
        await reload_command(update, context)

    assert context.bot_data["profiles"] == profiles
    status.edit_text.assert_awaited_once()
    text = status.edit_text.await_args.args[0]
    assert "Reloaded 2 model profile" in text
    assert "New LoRA" not in text


@pytest.mark.asyncio
async def test_reload_command_mentions_newly_discovered_loras():
    message = AsyncMock()
    status = AsyncMock()
    message.reply_text = AsyncMock(return_value=status)
    update = MagicMock()
    update.effective_message = message
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "storage": MagicMock(),
        "profiles": [],
    }

    with patch(
        "comfytelegram.handlers.reload_profiles_and_discover",
        AsyncMock(return_value=([], True)),
    ):
        await reload_command(update, context)

    text = status.edit_text.await_args.args[0]
    assert "New LoRA" in text


def test_resolve_tag_sources_uses_profile_tag_dictionary_when_no_override():
    profile = ModelProfile(match=["furry*"], display_name="x", tag_dictionary="e621")
    sources, remainder = _resolve_tag_sources("fox", "furrytoonmix.safetensors", [profile])
    assert sources == [TagSource.E621]
    assert remainder == "fox"


def test_resolve_tag_sources_searches_both_when_profile_leaves_it_unset():
    profile = ModelProfile(match=["*"], display_name="x")
    sources, remainder = _resolve_tag_sources("fox", "ckpt.safetensors", [profile])
    assert sources == [TagSource.DANBOORU, TagSource.E621]
    assert remainder == "fox"


def test_resolve_tag_sources_searches_both_when_no_checkpoint_selected():
    sources, remainder = _resolve_tag_sources("fox", None, [])
    assert sources == [TagSource.DANBOORU, TagSource.E621]
    assert remainder == "fox"


def test_tagcheck_lines_marks_a_known_common_tag():
    tags_db = MagicMock()
    tags_db.lookup_exact.return_value = _tag_result("1girl", 500_000)
    settings = MagicMock(tag_rare_threshold=100)

    lines = _tagcheck_lines("1girl", [TagSource.DANBOORU], tags_db, settings)

    assert lines == ["✅ 1girl — 500,000 posts (danbooru)"]


def test_tagcheck_lines_skips_lora_tags():
    tags_db = MagicMock()
    tags_db.lookup_exact.return_value = _tag_result("1girl", 500_000)
    settings = MagicMock(tag_rare_threshold=100)

    lines = _tagcheck_lines(
        "<lora:chars/alice_v2:0.8>, 1girl", [TagSource.DANBOORU], tags_db, settings
    )

    assert lines == ["✅ 1girl — 500,000 posts (danbooru)"]


def test_tagcheck_lines_flags_a_rare_tag():
    tags_db = MagicMock()
    tags_db.lookup_exact.return_value = _tag_result("obscure_tag", 5)
    settings = MagicMock(tag_rare_threshold=100)

    lines = _tagcheck_lines("obscure_tag", [TagSource.DANBOORU], tags_db, settings)

    assert lines == ["⚠️ obscure_tag — rare (5 posts, danbooru)"]


def test_tagcheck_lines_flags_an_unknown_tag_with_a_suggestion():
    tags_db = MagicMock()
    tags_db.lookup_exact.return_value = None
    tags_db.search.return_value = [_tag_result("1girl", 500_000)]
    settings = MagicMock(tag_rare_threshold=100)

    lines = _tagcheck_lines("1gril", [TagSource.DANBOORU], tags_db, settings)

    assert lines == ['❌ 1gril — not a known tag — did you mean "1girl"?']


def test_tagcheck_lines_splits_on_sentence_ending_periods():
    """A natural-language-style prompt separates tags with periods instead
    of commas — those used to be swallowed into one giant unmatched token
    instead of being checked individually."""
    tags_db = MagicMock()
    tags_db.lookup_exact.side_effect = lambda name, sources: _tag_result(name, 500_000)
    settings = MagicMock(tag_rare_threshold=100)

    lines = _tagcheck_lines("1girl. blue eyes. smiling.", [TagSource.DANBOORU], tags_db, settings)

    assert [call.args[0] for call in tags_db.lookup_exact.call_args_list] == [
        "1girl",
        "blue eyes",
        "smiling",
    ]
    assert lines == [
        "✅ 1girl — 500,000 posts (danbooru)",
        "✅ blue eyes — 500,000 posts (danbooru)",
        "✅ smiling — 500,000 posts (danbooru)",
    ]


@pytest.mark.parametrize(
    "tag",
    [
        "...",  # ellipsis — a real Danbooru/e621 tag, not three delimiters
        "0.05",  # a decimal-looking tag
        ".hack//",  # a franchise tag with a leading period
        "12.7cm_twin_gun_mount",  # digits either side of a mid-tag period
    ],
)
def test_tagcheck_lines_keeps_tags_containing_literal_periods_intact(tag):
    """Plenty of real tags contain periods that aren't delimiters at all —
    splitting on every period would wrongly break these into garbage
    tokens (see `_TAG_SPLIT_RE`)."""
    tags_db = MagicMock()
    tags_db.lookup_exact.return_value = _tag_result(tag, 500_000)
    settings = MagicMock(tag_rare_threshold=100)

    lines = _tagcheck_lines(f"1girl, {tag}", [TagSource.DANBOORU], tags_db, settings)

    tags_db.lookup_exact.assert_any_call(tag, [TagSource.DANBOORU])
    assert lines[-1] == f"✅ {tag} — 500,000 posts (danbooru)"


def test_tagcheck_lines_skips_prompt_directives():
    """`<lora:…>`, `<ra>` and `<ar:…>` are directives, not tags — checking
    them only ever produced a bogus "❌ … not a known tag" with a "did you
    mean" hint."""
    tags_db = MagicMock()
    tags_db.lookup_exact.return_value = None
    tags_db.search.return_value = []
    settings = MagicMock(tag_rare_threshold=100)

    lines = _tagcheck_lines(
        "1girl, <ra:0.8:e621>, <ar:2:3>, <lora:alice:0.7>", [TagSource.DANBOORU], tags_db, settings
    )

    assert lines == ["❌ 1girl — not a known tag"]


def test_strip_prompt_weight_unwraps_an_explicit_weight():
    assert _strip_prompt_weight("(yellow markings:1.2)") == "yellow markings"


def test_strip_prompt_weight_unwraps_plain_emphasis():
    assert _strip_prompt_weight("(masterpiece)") == "masterpiece"


def test_strip_prompt_weight_unwraps_nested_emphasis():
    assert _strip_prompt_weight("((masterpiece))") == "masterpiece"


def test_strip_prompt_weight_unwraps_bracket_de_emphasis():
    assert _strip_prompt_weight("[lowres:0.8]") == "lowres"


def test_strip_prompt_weight_leaves_a_plain_tag_alone():
    assert _strip_prompt_weight("1girl") == "1girl"


def test_strip_prompt_weight_leaves_a_tag_with_a_literal_paren_alone():
    assert _strip_prompt_weight("hat_(costume)") == "hat_(costume)"


def test_tagcheck_lines_looks_up_the_tag_inside_weight_syntax():
    tags_db = MagicMock()
    tags_db.lookup_exact.return_value = _tag_result("yellow markings", 5_000)
    settings = MagicMock(tag_rare_threshold=100)

    lines = _tagcheck_lines("(yellow markings:1.2)", [TagSource.DANBOORU], tags_db, settings)

    tags_db.lookup_exact.assert_called_once_with("yellow markings", [TagSource.DANBOORU])
    assert lines == ["✅ (yellow markings:1.2) — 5,000 posts (danbooru)"]


def test_tagcheck_lines_truncates_at_the_token_limit():
    tags_db = MagicMock()
    tags_db.lookup_exact.return_value = _tag_result("t", 500_000)
    settings = MagicMock(tag_rare_threshold=100)
    prompt = ", ".join(f"tag{i}" for i in range(TAGCHECK_TOKEN_LIMIT + 5))

    lines = _tagcheck_lines(prompt, [TagSource.DANBOORU], tags_db, settings)

    assert len(lines) == TAGCHECK_TOKEN_LIMIT + 1
    assert lines[-1] == f"…5 more token(s) omitted (limit {TAGCHECK_TOKEN_LIMIT})."


def _comfy_client_mock() -> MagicMock:
    """A `comfy_client` stand-in whose `get_image_bytes` raises `ComfyUIError`
    — `_fetch_source_image` treats that as "ComfyUI no longer has this
    file" and falls back to `_download_telegram_file`, which is the source
    every post-processing test here is actually set up to exercise (via
    `context.bot.get_file`/`download_as_bytearray`)."""
    return MagicMock(get_image_bytes=AsyncMock(side_effect=ComfyUIError("no such file")))


def _pending_result_mock(
    profile: ModelProfile,
    positive: str,
    negative: str = "",
    *,
    raw_positive: str = "",
    raw_negative: str = "",
    regions: list[RegionSpec] | None = None,
    loras: list[LoraSpec] | None = None,
    random_artists: list[str] | None = None,
) -> MagicMock:
    params = GenerationParams(
        checkpoint="fluffyfurry.safetensors",
        positive_prompt=positive,
        negative_prompt=negative,
        raw_positive_prompt=raw_positive,
        raw_negative_prompt=raw_negative,
        regions=regions or [],
        loras=loras or [],
        random_artists=random_artists or [],
    )
    storage = MagicMock()
    storage.get_pending_result.return_value = {
        "base_params": _serialize_generation_params(params),
        "chat_id": 1,
        "file_id": "file123",
        "filename": "source.png",
    }
    # No /settings override, no active character, nothing saved to expand `$`
    # against — the plain-chat case every one of these tests assumes unless it
    # says otherwise.
    storage.get_override.return_value = {}
    storage.get_active_character_name.return_value = None
    storage.list_characters.return_value = []
    storage.list_favorites.return_value = []
    return storage


@pytest.mark.asyncio
async def test_postprocess_callback_toasts_an_unknown_kind():
    """A `pp:` button from an older build of the bot must toast — without
    the kind whitelist it fell through to the generic tail and ended in a
    misleading red "post-processing failed"."""
    query = AsyncMock()
    query.data = "pp:some_old_kind:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["fluffyfurry*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        await postprocess_callback(update, context)

    query.answer.assert_awaited_once_with(
        "That button is from an older version of this bot.", show_alert=True
    )
    post_process_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_show_prompt_never_runs_a_tag_check():
    query = AsyncMock()
    query.data = f"pp:{SHOW_PROMPT_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(
        match=["fluffyfurry*"], display_name="x", prompt_style="tags", tag_dictionary="e621"
    )
    storage = _pending_result_mock(profile, "fox, blue_eyes", "blurry")
    tags_db = MagicMock()
    tags_db.stats.return_value = {"e621": 100}

    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None, tag_rare_threshold=100),
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
        "tags_db": tags_db,
    }

    await postprocess_callback(update, context)

    assert query.message.reply_text.await_count == 2
    prompt_message = query.message.reply_text.await_args_list[0].args[0]
    assert "fox, blue_eyes" in prompt_message
    raw_message = query.message.reply_text.await_args_list[1].args[0]
    assert "not available" in raw_message
    tags_db.lookup_exact.assert_not_called()


@pytest.mark.asyncio
async def test_show_prompt_names_the_random_artist_under_the_positive_prompt():
    """The tag is gone from the stored prompt, so Show Prompt is where an
    archived image's `<ra>` pick is still readable."""
    query = AsyncMock()
    query.data = f"pp:{SHOW_PROMPT_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["fluffyfurry*"], display_name="x")
    storage = _pending_result_mock(
        profile, "fox, (wlop:0.8)", "blurry, fuf", random_artists=["wlop", "fuf"]
    )
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None, tag_rare_threshold=100),
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
        "tags_db": MagicMock(),
    }

    await postprocess_callback(update, context)

    prompt_message = query.message.reply_text.await_args_list[0].args[0]
    assert "Artists: wlop, fuf" in prompt_message
    assert prompt_message.index("Artists:") < prompt_message.index("Negative:")


@pytest.mark.asyncio
async def test_show_prompt_second_output_strips_profile_and_character_prompt():
    query = AsyncMock()
    query.data = f"pp:{SHOW_PROMPT_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(
        match=["fluffyfurry*"], display_name="x", prompt_style="tags", tag_dictionary="e621"
    )
    storage = _pending_result_mock(
        profile,
        "masterpiece, aria, red hair, fox, blue_eyes",
        "low quality, bad anatomy, blurry",
        raw_positive="fox, blue_eyes",
        raw_negative="blurry",
    )
    tags_db = MagicMock()
    tags_db.stats.return_value = {"e621": 100}

    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None, tag_rare_threshold=100),
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
        "tags_db": tags_db,
    }

    await postprocess_callback(update, context)

    assert query.message.reply_text.await_count == 2
    raw_call = query.message.reply_text.await_args_list[1]
    raw_message = raw_call.args[0]
    assert "fox, blue_eyes\n---\nblurry" in raw_message
    assert "masterpiece" not in raw_message
    assert "aria" not in raw_message
    assert "Positive:" not in raw_message
    assert "Negative:" not in raw_message

    keyboard = raw_call.kwargs["reply_markup"]
    copy_button = keyboard.inline_keyboard[0][0]
    assert copy_button.copy_text.text == "fox, blue_eyes\n---\nblurry"


@pytest.mark.asyncio
async def test_show_prompt_omits_copy_button_past_telegram_limit():
    query = AsyncMock()
    query.data = f"pp:{SHOW_PROMPT_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["fluffyfurry*"], display_name="x")
    long_prompt = "tag, " * 100  # well past MAX_COPY_TEXT (256 chars)
    storage = _pending_result_mock(
        profile, long_prompt, "", raw_positive=long_prompt, raw_negative=""
    )

    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None, tag_rare_threshold=100),
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
        "tags_db": MagicMock(),
    }

    await postprocess_callback(update, context)

    raw_call = query.message.reply_text.await_args_list[1]
    assert long_prompt.strip() in raw_call.args[0]
    assert raw_call.kwargs["reply_markup"] is None


@pytest.mark.asyncio
async def test_analyze_prompt_runs_a_tag_check_for_a_tag_style_profile():
    query = AsyncMock()
    query.data = f"pp:{ANALYZE_PROMPT_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(
        match=["fluffyfurry*"], display_name="x", prompt_style="tags", tag_dictionary="e621"
    )
    storage = _pending_result_mock(profile, "fox, blue_eyes", "blurry")
    tags_db = MagicMock()
    tags_db.stats.return_value = {"e621": 100}
    tags_db.lookup_exact.return_value = _tag_result("fox", 500_000, TagSource.E621)

    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None, tag_rare_threshold=100),
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
        "tags_db": tags_db,
    }

    await postprocess_callback(update, context)

    assert query.message.reply_text.await_count == 1
    tagcheck_message = query.message.reply_text.await_args_list[0].args[0]
    assert "Tag check (positive)" in tagcheck_message
    assert "Tag check (negative)" in tagcheck_message
    assert "fox" in tagcheck_message
    assert "blurry" in tagcheck_message


@pytest.mark.asyncio
async def test_analyze_prompt_reports_unavailable_for_a_natural_language_profile():
    query = AsyncMock()
    query.data = f"pp:{ANALYZE_PROMPT_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["anima*"], display_name="x", prompt_style="natural")
    storage = _pending_result_mock(profile, "a fox in the snow")
    tags_db = MagicMock()
    tags_db.stats.return_value = {"e621": 100}

    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None, tag_rare_threshold=100),
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
        "tags_db": tags_db,
    }

    await postprocess_callback(update, context)

    assert query.message.reply_text.await_count == 1
    message = query.message.reply_text.await_args_list[0].args[0]
    assert "No tag check available" in message
    tags_db.lookup_exact.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_prompt_reports_unavailable_when_no_tag_data_imported():
    query = AsyncMock()
    query.data = f"pp:{ANALYZE_PROMPT_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(
        match=["fluffyfurry*"], display_name="x", prompt_style="tags", tag_dictionary="e621"
    )
    storage = _pending_result_mock(profile, "fox")
    tags_db = MagicMock()
    tags_db.stats.return_value = {"e621": 0, "danbooru": 0}

    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None, tag_rare_threshold=100),
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
        "tags_db": tags_db,
    }

    await postprocess_callback(update, context)

    assert query.message.reply_text.await_count == 1
    message = query.message.reply_text.await_args_list[0].args[0]
    assert "No tag check available" in message


def _postprocess_context(storage: MagicMock, profile: ModelProfile) -> MagicMock:
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
    }
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(download_as_bytearray=AsyncMock(return_value=bytearray(b"orig")))
    )
    return context


@pytest.mark.asyncio
async def test_face_detail_with_no_detection_sends_a_warning_instead_of_the_image():
    query = AsyncMock()
    query.data = "pp:face:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)

    unchanged_result = GeneratedImage(
        data=b"orig",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=True,
    )
    with patch("comfytelegram.handlers.post_process", new=AsyncMock(return_value=unchanged_result)):
        await postprocess_callback(update, context)

    assert query.message.reply_text.await_args_list[-1].args[0] == (
        "⚠️ No face detected — image unchanged."
    )
    query.message.reply_photo.assert_not_called()
    storage.store_pending_result.assert_not_called()


@pytest.mark.asyncio
async def test_hand_tap_offers_an_auto_or_manual_choice_without_post_processing():
    query = AsyncMock()
    query.data = "pp:hand:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_not_called()
    query.message.reply_text.assert_awaited_once()
    keyboard = query.message.reply_text.await_args.kwargs["reply_markup"]
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert f"pp:{HAND_AUTO_CALLBACK_KIND}:abc123" in callback_data
    assert f"pp:{HAND_MANUAL_CALLBACK_KIND}:abc123" in callback_data


@pytest.mark.asyncio
async def test_hand_auto_with_a_real_change_sends_the_image_normally():
    query = AsyncMock()
    query.data = f"pp:{HAND_AUTO_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"refined",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_awaited_once()
    assert post_process_mock.await_args.args[1] == "hand"
    query.message.reply_photo.assert_awaited_once()
    storage.store_pending_result.assert_called_once()
    assert not any("unchanged" in call.args[0] for call in query.message.reply_text.await_args_list)


@pytest.mark.asyncio
async def test_upscale_tap_offers_defaults_or_customize_choice():
    query = AsyncMock()
    query.data = "pp:upscale:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.chat_data = {}

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_not_called()
    query.message.reply_text.assert_awaited_once()
    message_text = query.message.reply_text.await_args.args[0]
    # This profile has no tile_controlnet configured — the numbers shown
    # should be the field's own default (0.4) and UpscaleParams' own
    # denoise default (0.2), from resolve_live_upscale_defaults.
    assert "denoise 0.2" in message_text
    assert "tile ControlNet strength 0.4" in message_text
    keyboard = query.message.reply_text.await_args.kwargs["reply_markup"]
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert f"pp:{UPSCALE_DEFAULTS_CALLBACK_KIND}:abc123" in callback_data
    assert f"pp:{UPSCALE_CUSTOM_CALLBACK_KIND}:abc123" in callback_data


@pytest.mark.asyncio
async def test_upscale_customize_choice_sets_the_awaiting_flag():
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_CUSTOM_CALLBACK_KIND}:abc123"
    query.message.message_thread_id = None
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.chat_data = {}
    context.bot.delete_message = AsyncMock()

    await postprocess_callback(update, context)

    assert context.chat_data["awaiting_upscale_custom"][NO_TOPIC] == "abc123"
    # The "use defaults or customize?" dialog is removed once a choice is made.
    context.bot.delete_message.assert_awaited_once_with(
        chat_id=query.message.chat_id, message_id=query.message.message_id
    )
    query.message.reply_text.assert_awaited_once()
    assert "denoise" in query.message.reply_text.await_args.args[0].lower()


@pytest.mark.asyncio
async def test_upscale_defaults_choice_runs_like_a_bare_upscale_tap():
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_DEFAULTS_CALLBACK_KIND}:abc123"
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.chat_data = {}
    context.bot.delete_message = AsyncMock()
    # The "upscale" path measures the source image (already-large-image
    # gate) before post-processing it — needs real PNG bytes, unlike the
    # face/hand tests this fixture otherwise serves.
    source_png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(source_png, format="PNG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(source_png.getvalue()))
        )
    )

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_awaited_once()
    assert post_process_mock.await_args.args[1] == "upscale"
    assert post_process_mock.await_args.kwargs["upscale_denoise_override"] is None
    assert post_process_mock.await_args.kwargs["tile_controlnet_strength_override"] is None
    query.message.reply_photo.assert_awaited_once()
    context.bot.delete_message.assert_awaited_once_with(
        chat_id=query.message.chat_id, message_id=query.message.message_id
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_custom_gates_on_already_large_image():
    """The "⚙️ Customize" typed-override path used to skip the
    already-large-image confirmation gate entirely, since it's a separate
    hand-rolled pipeline from `postprocess_callback`'s shared "upscale"
    block. It should apply the exact same gate."""
    message = AsyncMock()
    message.text = "0.35 0.3"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = MagicMock()
    context.chat_data = {"awaiting_upscale_custom": {NO_TOPIC: "abc123"}}
    context.bot_data = {
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [profile],
    }
    source_png = io.BytesIO()
    Image.new("RGB", (2048, 2048)).save(source_png, format="PNG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(source_png.getvalue()))
        )
    )

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        assert await _consume_awaiting_upscale_custom(update, context) is True

    post_process_mock.assert_not_called()
    # `_comfy_client_mock` always raises, so `_fetch_source_image` falls
    # back to Telegram and sends `_SOURCE_FALLBACK_NOTICE` first — the
    # "Upscale anyway?" prompt is the last reply, not the only one.
    last_call = message.reply_text.await_args_list[-1]
    reply_text = last_call.args[0]
    assert "already" in reply_text
    assert "Upscale anyway?" in reply_text
    keyboard = last_call.kwargs["reply_markup"]
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert "pp:upscale_confirmed:abc123" in callback_data
    assert context.chat_data["awaiting_upscale_custom_confirm"][NO_TOPIC] == {
        "result_id": "abc123",
        "denoise": 0.35,
        "tile_strength": 0.3,
        "prompt": None,
        "negative": None,
    }
    # Consumed off the flag it was read from, same as the plain path.
    assert "awaiting_upscale_custom" not in context.chat_data


@pytest.mark.asyncio
async def test_upscale_confirm_applies_a_stashed_custom_override():
    """The "✅ Upscale anyway" tap that follows the gate above should still
    apply the denoise/tile-strength the user typed, not silently fall back
    to profile defaults."""
    query = AsyncMock()
    query.data = "pp:upscale_confirmed:abc123"
    query.message.message_thread_id = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.chat_data = {
        "awaiting_upscale_custom_confirm": {
            NO_TOPIC: {
                "result_id": "abc123",
                "denoise": 0.35,
                "tile_strength": 0.3,
                "prompt": "highly detailed fur",
                "negative": "blurry",
            }
        }
    }

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_awaited_once()
    assert post_process_mock.await_args.kwargs["upscale_denoise_override"] == 0.35
    assert post_process_mock.await_args.kwargs["tile_controlnet_strength_override"] == 0.3
    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == "highly detailed fur"
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] == "blurry"
    assert "awaiting_upscale_custom_confirm" not in context.chat_data


@pytest.mark.asyncio
async def test_upscale_prompt_tap_arms_the_entry_and_replies_with_the_current_prompt():
    """ "✏️ Prompt" must show the prompt *as the user typed it* — no profile
    prefix or character prompt folded in — label-free and copyable, so
    editing it means changing a few tags instead of typing the whole
    thing out."""
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_PROMPT_CALLBACK_KIND}:abc123"
    query.message.message_thread_id = None
    # The dialog this tap came from gets deleted before the replies go out;
    # with nothing above it to quote, the deleted dialog is still the anchor.
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(
        profile,
        "best quality, fox, blue_eyes",
        "blurry, lowres",
        raw_positive="fox, blue_eyes",
        raw_negative="blurry",
    )
    context = _postprocess_context(storage, profile)
    context.bot.delete_message = AsyncMock()
    context.chat_data = {}

    await postprocess_callback(update, context)

    assert context.chat_data["awaiting_upscale_prompt"][NO_TOPIC][0] == "abc123"
    # First reply is the instruction + "↩ Cancel", second is the bare prompt.
    prompt_reply = query.message.reply_text.await_args_list[-1]
    assert prompt_reply.args[0] == "fox, blue_eyes\n---\nblurry"
    copy_button = prompt_reply.kwargs["reply_markup"].inline_keyboard[0][0]
    assert copy_button.copy_text.text == "fox, blue_eyes\n---\nblurry"


@pytest.mark.asyncio
async def test_upscale_prompt_tap_omits_the_negative_when_the_user_typed_none():
    """The common case: a profile supplies a `negative_prompt_prefix` but the
    user never typed a negative. Showing the effective negative per side would
    put those quality tags back into a reply that is meant to be only what
    they wrote."""
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_PROMPT_CALLBACK_KIND}:abc123"
    query.message.message_thread_id = None
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(
        profile, "best quality, fox", "worst quality", raw_positive="fox"
    )
    context = _postprocess_context(storage, profile)
    context.bot.delete_message = AsyncMock()
    context.chat_data = {}

    await postprocess_callback(update, context)

    prompt_reply = query.message.reply_text.await_args_list[-1]
    assert prompt_reply.args[0] == "fox"


@pytest.mark.asyncio
async def test_upscale_prompt_tap_keeps_the_separator_for_a_negative_only_prompt():
    """An image typed as `---\nblurry` has an empty raw positive; the copy must
    keep the separator (dropping it would paste back in as a positive) without
    a blank line in front."""
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_PROMPT_CALLBACK_KIND}:abc123"
    query.message.message_thread_id = None
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(
        profile, "best quality", "worst quality, blurry", raw_negative="blurry"
    )
    context = _postprocess_context(storage, profile)
    context.bot.delete_message = AsyncMock()
    context.chat_data = {}

    await postprocess_callback(update, context)

    prompt_reply = query.message.reply_text.await_args_list[-1]
    assert prompt_reply.args[0] == "---\nblurry"


@pytest.mark.asyncio
async def test_upscale_prompt_tap_shows_the_built_prompt_for_a_regional_image():
    """A `/rp` row's raw prompt is the whole `/rp` layout, whose region prompts
    don't live in the built positive at all — offering it as the upscale prompt
    would round-trip into tag soup, so the built global prompt is shown."""
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_PROMPT_CALLBACK_KIND}:abc123"
    query.message.message_thread_id = None
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(
        profile,
        "best quality, a fox",
        raw_positive="a fox\n[left] one fox\n[right] two foxes",
        regions=[
            RegionSpec(label="left", prompt="one fox", x=0.0, y=0.0, w=0.5, h=1.0),
            RegionSpec(label="right", prompt="two foxes", x=0.5, y=0.0, w=0.5, h=1.0),
        ],
    )
    context = _postprocess_context(storage, profile)
    context.bot.delete_message = AsyncMock()
    context.chat_data = {}

    await postprocess_callback(update, context)

    prompt_reply = query.message.reply_text.await_args_list[-1]
    assert prompt_reply.args[0] == "best quality, a fox"


@pytest.mark.asyncio
async def test_upscale_prompt_tap_falls_back_to_the_effective_prompt_without_raw_fields():
    """A pending_result row serialized before `raw_*_prompt` existed has
    nothing unprefixed to show — the effective prompt is the best available
    copy rather than "no prompt to show"."""
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_PROMPT_CALLBACK_KIND}:abc123"
    query.message.message_thread_id = None
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "best quality, fox", "blurry")
    context = _postprocess_context(storage, profile)
    context.bot.delete_message = AsyncMock()
    context.chat_data = {}

    await postprocess_callback(update, context)

    prompt_reply = query.message.reply_text.await_args_list[-1]
    assert prompt_reply.args[0] == "best quality, fox\n---\nblurry"


@pytest.mark.asyncio
async def test_upscale_prompt_tap_omits_the_copy_button_for_an_over_long_prompt():
    """Telegram hard-caps `copy_text` at 256 chars with no partial fallback —
    a truncated copy would be a wrong prompt, so the button is left off."""
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_PROMPT_CALLBACK_KIND}:abc123"
    query.message.message_thread_id = None
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "long " * 100)
    context = _postprocess_context(storage, profile)
    context.bot.delete_message = AsyncMock()
    context.chat_data = {}

    await postprocess_callback(update, context)

    prompt_reply = query.message.reply_text.await_args_list[-1]
    assert prompt_reply.kwargs.get("reply_markup") is None


def test_upscale_mode_keyboard_offers_a_prompt_override():
    keyboard = _upscale_mode_keyboard("abc123")
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert f"pp:{UPSCALE_PROMPT_CALLBACK_KIND}:abc123" in callback_data


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_returns_false_when_not_pending():
    update = MagicMock()
    context = MagicMock()
    context.chat_data = {}
    context.bot_data = {"storage": MagicMock()}

    assert await _consume_awaiting_upscale_prompt(update, context) is False


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_replaces_the_positive_prompt():
    message = AsyncMock()
    message.text = "highly detailed fur, sharp eyes"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox", "blurry")
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert "awaiting_upscale_prompt" not in context.chat_data
    post_process_mock.assert_awaited_once()
    assert post_process_mock.await_args.args[1] == "upscale"
    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == (
        "highly detailed fur, sharp eyes"
    )
    # No "---" in what was sent: the image's own negative stays as-is.
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] is None
    message.reply_photo.assert_awaited_once()
    storage.store_pending_result.assert_called_once()


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_drops_a_random_artist_tag():
    """An upscale refines the image in front of the user, so `<ra>` is neither
    rolled nor left to reach CLIP as text — and it's said out loud, since the
    tag was typed on purpose."""
    message = AsyncMock()
    message.text = "a fox, <ra:0.8>"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox", "blurry")
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    override = post_process_mock.await_args.kwargs["upscale_prompt_override"]
    assert "<ra" not in override
    assert "a fox" in override
    replies = [call.args[0] for call in message.reply_text.await_args_list]
    assert any("ignored <ra>" in reply for reply in replies)


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_splits_a_negative_block():
    """The copiable reply round-trips: pasting "positive --- negative" back
    in replaces both sides, same split a generation prompt gets."""
    message = AsyncMock()
    message.text = "detailed fur\n---\nlowres, blurry"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == "detailed fur"
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] == (
        "lowres, blurry"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_refolds_the_profile_additions():
    """The copy shown is only what the user typed, but the pass must still run
    on the full prompt: the profile prefixes and the image's own LoRA trigger
    words go back in front, exactly as `resolve_generation_params` would put
    them for a fresh typed prompt."""
    message = AsyncMock()
    message.text = "a cat"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(
        match=["*"],
        display_name="x",
        positive_prompt_prefix="best quality",
        negative_prompt_prefix="worst quality",
        loras=[LoraDefault(name="blueberry.safetensors", trigger_words="blueberry style")],
    )
    storage = _pending_result_mock(
        profile,
        "best quality, blueberry style, a fox",
        "worst quality, blurry",
        raw_positive="a fox",
        raw_negative="blurry",
        loras=[LoraSpec(name="blueberry.safetensors")],
    )
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a cat", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == (
        "best quality, blueberry style, a cat"
    )
    # No "---" in what was sent: the image's own full negative stays as-is.
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] is None


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_refolds_both_sides_of_a_negative_block():
    """A `---` block replaces the user's negative too, and the profile's
    negative prefix goes back in front of the new one."""
    message = AsyncMock()
    message.text = "a cat\n---\nwatermark"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(
        match=["*"],
        display_name="x",
        positive_prompt_prefix="best quality",
        negative_prompt_prefix="worst quality",
    )
    storage = _pending_result_mock(
        profile,
        "best quality, a fox",
        "worst quality, blurry",
        raw_positive="a fox",
        raw_negative="blurry",
    )
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a cat", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == "best quality, a cat"
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] == (
        "worst quality, watermark"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_refolds_a_dollar_name_prompt():
    """The case substring matching can't handle: the stored raw prompt still
    has the `$name` as typed while the built one has it expanded, so the
    additions have to come from the profile rather than from the built text."""
    message = AsyncMock()
    message.text = "$sara"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(
        match=["*"],
        display_name="x",
        positive_prompt_prefix="best quality",
        negative_prompt_prefix="worst quality",
    )
    storage = _pending_result_mock(
        profile,
        "best quality, 1girl, white hair",
        "worst quality, lowres",
        raw_positive="$sara",
    )
    storage.list_characters.return_value = [
        {
            "name": "sara",
            "positive_prompt": "1girl, white hair",
            "negative_prompt": "lowres",
            "text": "",
        }
    ]
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a cat", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == (
        "best quality, 1girl, white hair"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_refolds_the_active_character():
    """An image generated with a character active folds that character's own
    positive and negative back in, not just the profile's prefixes."""
    message = AsyncMock()
    message.text = "a cat\n---\nblurry"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(
        match=["*"],
        display_name="x",
        positive_prompt_prefix="best quality",
        negative_prompt_prefix="worst quality",
    )
    storage = _pending_result_mock(
        profile,
        "best quality, 1girl, white hair, a fox",
        "worst quality, dark skin, blurry",
        raw_positive="a fox",
        raw_negative="blurry",
    )
    storage.get_active_character_name.return_value = "Sara"
    storage.get_character.return_value = {
        "name": "Sara",
        "positive_prompt": "1girl, white hair",
        "negative_prompt": "dark skin",
    }
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a cat", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == (
        "best quality, 1girl, white hair, a cat"
    )
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] == (
        "worst quality, dark skin, blurry"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_skips_additions_already_in_the_text():
    """A replacement that already carries the LoRA's trigger word and the
    character's prompt doesn't get them prepended a second time — same guard
    `generation._apply_detail_loras` uses."""
    message = AsyncMock()
    message.text = "blueberry style, 1girl, white hair, a cat"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(
        match=["*"],
        display_name="x",
        positive_prompt_prefix="best quality",
        loras=[LoraDefault(name="blueberry.safetensors", trigger_words="blueberry style")],
    )
    storage = _pending_result_mock(
        profile,
        "best quality, blueberry style, 1girl, white hair, a fox",
        raw_positive="a fox",
        loras=[LoraSpec(name="blueberry.safetensors")],
    )
    storage.get_active_character_name.return_value = "Sara"
    storage.get_character.return_value = {
        "name": "Sara",
        "positive_prompt": "1girl, white hair",
        "negative_prompt": "",
    }
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a cat", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == (
        "best quality, blueberry style, 1girl, white hair, a cat"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_appends_token_negatives_without_refolding():
    """Bare "-tag" negatives append to the image's own negative, which already
    carries the profile prefix — refolding that side too would double it."""
    message = AsyncMock()
    message.text = "a cat, -watermark"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x", negative_prompt_prefix="worst quality")
    storage = _pending_result_mock(
        profile, "best quality, a fox", "worst quality, blurry", raw_positive="a fox"
    )
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a cat", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] == (
        "worst quality, blurry, watermark"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_refolds_a_negative_only_entry():
    """A leading `---` replaces just the negative, and its prefix goes back on
    the front; the image's own positive is kept whole."""
    message = AsyncMock()
    message.text = "---\nwatermark"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x", negative_prompt_prefix="worst quality")
    storage = _pending_result_mock(
        profile, "best quality, a fox", "worst quality, blurry", raw_positive="a fox"
    )
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] is None
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] == (
        "worst quality, watermark"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_empty_negative_block_keeps_the_original():
    """`a cat` plus an empty `---` block must not leave a dangling separator or
    blank the negative — the image's own negative stays."""
    message = AsyncMock()
    message.text = "a cat\n---\n"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x", positive_prompt_prefix="best quality")
    storage = _pending_result_mock(
        profile, "best quality, a fox", "worst quality, blurry", raw_positive="a fox"
    )
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a cat", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == "best quality, a cat"
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] is None


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_dash_keeps_the_original_prompt():
    message = AsyncMock()
    message.text = "-"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    post_process_mock.assert_awaited_once()
    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] is None
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] is None


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_rearms_on_a_captionless_message():
    """A photo or sticker arrives as an empty message — running the upscale
    conditioned on nothing would be silently wrong, so ask again instead."""
    message = AsyncMock()
    message.text = None
    message.api_kwargs = {}
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    post_process_mock.assert_not_called()
    assert context.chat_data["awaiting_upscale_prompt"][NO_TOPIC][0] == "abc123"
    assert "Send the prompt" in message.reply_text.await_args.args[0]


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_keeps_positive_for_a_negative_only_entry():
    """A leading `---` means "only replace the negative" — the alternative
    reading would blank the positive prompt entirely."""
    message = AsyncMock()
    message.text = "---\nlowres, blurry"
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] is None
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] == (
        "lowres, blurry"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_drops_lora_tags_from_the_text():
    """`<lora:…>` has no meaning for an upscale pass (it reuses the image's
    own LoRAs) — the tag must not survive into the CLIPTextEncode as text."""
    message = AsyncMock()
    message.text = "fine fur <lora:detail:0.6>"
    message.api_kwargs = {}
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == "fine fur"
    notices = [call.args[0] for call in message.reply_text.await_args_list]
    assert any("ignored" in notice and "<lora:detail>" in notice for notice in notices)


@pytest.mark.asyncio
async def test_upscale_prompt_entry_expires_and_lets_the_next_prompt_generate():
    """A whole-prompt entry invites a long pause — but a prompt typed an hour
    later is a generation prompt, not an upscale of whichever image the entry
    happens to point at."""
    message = AsyncMock()
    message.text = "a fox sitting on a wall"
    message.api_kwargs = {}
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(
        storage, profile, armed_at=time.time() - UPSCALE_PROMPT_ENTRY_TTL_SECONDS - 1
    )

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is False

    post_process_mock.assert_not_called()
    assert "awaiting_upscale_prompt" not in context.chat_data
    assert "expired" in message.reply_text.await_args.args[0]


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_appends_dash_token_negatives():
    """ "-tag" shorthand is appended to the image's own negative prompt, the
    same way it is when generating — it must not throw the profile's and the
    character's negatives away."""
    message = AsyncMock()
    message.text = "fine fur, -watermark"
    message.api_kwargs = {}
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox", "blurry, lowres")
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == "fine fur"
    assert post_process_mock.await_args.kwargs["upscale_negative_prompt_override"] == (
        "blurry, lowres, watermark"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_strips_an_ar_tag_and_expands_references():
    """`<ar:…>` decides generation size, which an upscale has already settled;
    a saved `$name` means the same thing here as in a generation prompt."""
    message = AsyncMock()
    message.text = "<ar:16:9> $fox, sitting"
    message.api_kwargs = {}
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.list_characters.return_value = [
        {"name": "fox", "positive_prompt": "rusty, red fur", "negative_prompt": ""}
    ]
    storage.list_favorites.return_value = []
    context = _upscale_prompt_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] == (
        "rusty, red fur, sitting"
    )


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_asks_again_for_an_unknown_reference():
    message = AsyncMock()
    message.text = "$notsaved, sitting"
    message.api_kwargs = {}
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.list_characters.return_value = []
    storage.list_favorites.return_value = []
    context = _upscale_prompt_context(storage, profile)

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    post_process_mock.assert_not_called()
    assert context.chat_data["awaiting_upscale_prompt"][NO_TOPIC][0] == "abc123"


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_asks_again_when_only_tags_were_sent():
    """A message that is nothing but a `<lora:…>` tag leaves an empty prompt
    once the tag is dropped — re-ask rather than upscale unconditioned."""
    message = AsyncMock()
    message.text = "<lora:detail:0.6>"
    message.api_kwargs = {}
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    post_process_mock.assert_not_called()
    assert context.chat_data["awaiting_upscale_prompt"][NO_TOPIC][0] == "abc123"


@pytest.mark.asyncio
async def test_upscale_prompt_tap_on_an_image_with_no_prompt_sends_no_empty_message():
    """Telegram rejects an empty message, and the flag is already armed by
    then — "🐛 Show Prompt"'s guard, same case."""
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_PROMPT_CALLBACK_KIND}:abc123"
    query.message.message_thread_id = None
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "")
    context = _postprocess_context(storage, profile)
    context.bot.delete_message = AsyncMock()
    context.chat_data = {}

    await postprocess_callback(update, context)

    replies = [call.args[0] for call in query.message.reply_text.await_args_list]
    assert "" not in replies
    assert any("no prompt" in reply for reply in replies)


@pytest.mark.asyncio
async def test_upscale_defaults_drops_a_stale_confirm_override():
    """An override typed for an "already large — continue?" prompt that was
    never confirmed must not ride into the next "✅ Use Defaults" upscale of
    the same image."""
    query = AsyncMock()
    query.data = f"pp:{UPSCALE_DEFAULTS_CALLBACK_KIND}:abc123"
    query.message.message_thread_id = None
    query.message.reply_to_message = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)
    context.bot.delete_message = AsyncMock()
    context.chat_data = {
        "awaiting_upscale_custom_confirm": {
            NO_TOPIC: {
                "result_id": "abc123",
                "denoise": 0.9,
                "tile_strength": 0.9,
                "prompt": "forgotten override",
                "negative": None,
            }
        }
    }

    changed_result = GeneratedImage(
        data=b"upscaled",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_awaited_once()
    assert post_process_mock.await_args.kwargs["upscale_prompt_override"] is None
    assert post_process_mock.await_args.kwargs["upscale_denoise_override"] is None
    assert "awaiting_upscale_custom_confirm" not in context.chat_data


@pytest.mark.asyncio
async def test_bare_upscale_tap_clears_a_stale_confirm_override():
    query = AsyncMock()
    query.data = "pp:upscale:abc123"
    query.message.message_thread_id = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)
    context.chat_data = {
        "awaiting_upscale_custom_confirm": {
            NO_TOPIC: {
                "result_id": "abc123",
                "denoise": 0.9,
                "tile_strength": 0.9,
                "prompt": "forgotten override",
                "negative": None,
            }
        }
    }

    await postprocess_callback(update, context)

    assert "awaiting_upscale_custom_confirm" not in context.chat_data


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_gates_on_an_already_large_image():
    """The "✏️ Prompt" path shares `_run_upscale_with_overrides` with
    ⚙️ Customize, so the same "already large — continue?" gate applies — and
    the typed prompt has to survive that round trip."""
    message = AsyncMock()
    message.text = "fine fur detail"
    message.api_kwargs = {}
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)
    large_png = io.BytesIO()
    Image.new("RGB", (2048, 2048)).save(large_png, format="PNG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(large_png.getvalue()))
        )
    )

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is True

    post_process_mock.assert_not_called()
    last = message.reply_text.await_args_list[-1]
    assert "already" in last.args[0] and "Upscale anyway?" in last.args[0]
    assert context.chat_data["awaiting_upscale_custom_confirm"][NO_TOPIC] == {
        "result_id": "abc123",
        "denoise": None,
        "tile_strength": None,
        "prompt": "fine fur detail",
        "negative": None,
    }


@pytest.mark.asyncio
async def test_consume_awaiting_upscale_prompt_is_topic_scoped():
    """A forum topic's entry must not swallow a message typed in another
    topic of the same chat (see `topics.py`)."""
    message = AsyncMock()
    message.text = "fine fur detail"
    message.api_kwargs = {}
    message.message_thread_id = 77
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _upscale_prompt_context(storage, profile)

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        assert await _consume_awaiting_upscale_prompt(update, context) is False

    post_process_mock.assert_not_called()


def _upscale_prompt_context(
    storage: MagicMock, profile: ModelProfile, *, armed_at: float | None = None
) -> MagicMock:
    """Chat data pre-armed with a pending "✏️ Prompt" entry for `abc123`, plus
    a small (gate-clearing) source image. `armed_at` lets a test age the entry
    past `UPSCALE_PROMPT_ENTRY_TTL_SECONDS`."""
    context = _postprocess_context(storage, profile)
    context.chat_data = {
        "awaiting_upscale_prompt": {
            NO_TOPIC: ("abc123", time.time() if armed_at is None else armed_at)
        }
    }
    source_png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(source_png, format="PNG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(source_png.getvalue()))
        )
    )
    return context


@pytest.mark.asyncio
async def test_bare_upscale_tap_notifies_about_a_different_pending_customize_request():
    """Tapping "🔍 Upscale 4x" on a different image while another image's
    "⚙️ Customize" prompt is still pending clears that stale entry — it
    should say so rather than silently dropping it."""
    query = AsyncMock()
    query.data = "pp:upscale:xyz789"
    query.message.message_thread_id = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.chat_data = {"awaiting_upscale_custom": {NO_TOPIC: "abc123"}}

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_not_called()
    assert "awaiting_upscale_custom" not in context.chat_data
    replies = [call.args[0] for call in query.message.reply_text.await_args_list]
    assert any("other image" in reply for reply in replies)


@pytest.mark.asyncio
async def test_bare_upscale_tap_on_the_same_image_has_no_stray_notice():
    """The customize prompt's own "↩ Cancel" button re-taps this same
    result_id — that's an expected, unremarkable cancellation and shouldn't
    get the "other image" notice."""
    query = AsyncMock()
    query.data = "pp:upscale:abc123"
    query.message.message_thread_id = None
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.chat_data = {"awaiting_upscale_custom": {NO_TOPIC: "abc123"}}

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()):
        await postprocess_callback(update, context)

    assert "awaiting_upscale_custom" not in context.chat_data
    query.message.reply_text.assert_awaited_once()
    assert "other image" not in query.message.reply_text.await_args.args[0]


@pytest.mark.asyncio
async def test_png_display_preference_skips_jpeg_encoding():
    """The `/settings` "🖼️ Display" toggle (`storage.get_image_format`) set
    to `IMAGE_FORMAT_PNG` should send the original bytes untouched, never
    going through `_to_display_jpeg` at all — see
    `_send_and_store_result`/`_send_photo_or_document`."""
    query = AsyncMock()
    query.data = f"pp:{HAND_AUTO_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_image_format.return_value = IMAGE_FORMAT_PNG
    context = _postprocess_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"refined-png-bytes",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with (
        patch("comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)),
        patch("comfytelegram.handlers._to_display_jpeg") as jpeg_mock,
    ):
        await postprocess_callback(update, context)

    jpeg_mock.assert_not_called()
    query.message.reply_photo.assert_awaited_once()
    assert query.message.reply_photo.await_args.kwargs["photo"].getvalue() == b"refined-png-bytes"


@pytest.mark.asyncio
async def test_source_fallback_to_telegram_notifies_the_chat():
    """When ComfyUI no longer has the original file, `_fetch_source_image`
    falls back to Telegram's (possibly JPEG-recompressed) copy — the chat
    should be told, so a quieter-than-usual result doesn't look like an
    unexplained regression."""
    query = AsyncMock()
    query.data = f"pp:{HAND_AUTO_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)  # comfy_client always raises ComfyUIError

    changed_result = GeneratedImage(
        data=b"refined",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch("comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)):
        await postprocess_callback(update, context)

    notices = [
        call.args[0]
        for call in query.message.reply_text.await_args_list
        if "ComfyUI no longer has" in call.args[0]
    ]
    assert len(notices) == 1


@pytest.mark.asyncio
async def test_no_source_fallback_notice_when_comfyui_still_has_the_file():
    query = AsyncMock()
    query.data = f"pp:{HAND_AUTO_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.bot_data["comfy_client"].get_image_bytes = AsyncMock(return_value=b"orig-from-comfyui")

    changed_result = GeneratedImage(
        data=b"refined",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        await postprocess_callback(update, context)

    assert post_process_mock.await_args.args[2] == b"orig-from-comfyui"
    assert not any(
        "ComfyUI no longer has" in call.args[0] for call in query.message.reply_text.await_args_list
    )


@pytest.mark.asyncio
async def test_hand_manual_sends_a_gridded_photo_with_point_buttons():
    query = AsyncMock()
    query.data = f"pp:{HAND_MANUAL_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    source_png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(source_png, format="PNG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(source_png.getvalue()))
        )
    )

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_not_called()
    query.message.reply_photo.assert_awaited_once()
    keyboard = query.message.reply_photo.await_args.kwargs["reply_markup"]
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert len(callback_data) == HAND_POINT_GRID_SIZE**2 + 1
    assert f"hp:abc123:{HAND_POINT_GRID_SIZE}:0:0" in callback_data


@pytest.mark.asyncio
async def test_hand_draw_shows_an_uploading_status_before_the_editor_button():
    query = AsyncMock()
    query.data = f"pp:{HAND_DRAW_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.bot_data["settings"] = _settings(inpaint_relay_url="https://inpaint.example.com")

    status_message = AsyncMock()
    query.message.reply_text.return_value = status_message

    with patch("comfytelegram.handlers._relay_create_job", new=AsyncMock(return_value="tok1")):
        await postprocess_callback(update, context)

    # 2 calls: the "Uploading…" status message, then `_fetch_source_image`'s
    # fallback notice (`_comfy_client_mock` always raises ComfyUIError,
    # simulating "ComfyUI no longer has this file").
    assert query.message.reply_text.await_count == 2
    first_call = query.message.reply_text.await_args_list[0]
    assert first_call.args == ("Uploading image to the mask editor…",)
    assert first_call.kwargs == {"disable_notification": True}
    assert "ComfyUI no longer has" in query.message.reply_text.await_args_list[1].args[0]
    status_message.edit_text.assert_awaited_once()
    edit_call = status_message.edit_text.await_args
    assert "Draw over the area" in edit_call.args[0]
    button = edit_call.kwargs["reply_markup"].inline_keyboard[0][0]
    assert button.web_app.url == "https://inpaint.example.com/jobs/tok1"
    storage.store_inpaint_job.assert_called_once_with(
        "tok1",
        "abc123",
        1,
        query.message.message_thread_id,
        kind="hand",
        editor_message_id=status_message.message_id,
    )


@pytest.mark.asyncio
async def test_fix_draw_offers_smart_select_when_an_encoder_is_staged(tmp_path):
    """With a SAM encoder on disk, the job meta tells the editor to offer
    "✨ Smart" select (even "🩹 Fix Artifact", which otherwise sends no meta
    at all), and the embedding upload is kicked off in the background
    rather than holding up the editor button."""
    query = AsyncMock()
    query.data = f"pp:{FIX_DRAW_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    encoder = tmp_path / "enc.onnx"
    encoder.write_bytes(b"model")
    context.bot_data["settings"] = _settings(
        inpaint_relay_url="https://inpaint.example.com", sam_encoder_path=encoder
    )
    query.message.reply_text.return_value = AsyncMock()
    source_png = io.BytesIO()
    Image.new("RGB", (64, 32)).save(source_png, format="PNG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(source_png.getvalue()))
        )
    )

    create_job = AsyncMock(return_value="tok1")
    upload = AsyncMock()
    with (
        patch("comfytelegram.handlers._relay_create_job", new=create_job),
        patch("comfytelegram.handlers._relay_upload_embedding", new=upload),
    ):
        await postprocess_callback(update, context)
        await asyncio.gather(*context.bot_data["background_tasks"])

    segmentation = create_job.await_args.kwargs["meta"]["segmentation"]
    assert (segmentation["width"], segmentation["height"]) == (1024, 512)
    upload.assert_awaited_once()
    assert upload.await_args.args[1] == "tok1"


@pytest.mark.asyncio
async def test_fix_draw_stores_the_job_with_fix_kind():
    """ "🩹 Fix Artifact" shares `HAND_DRAW_CALLBACK_KIND`'s upload/relay
    machinery — the only difference is `inpaint_job.kind`, which
    `_process_one_inpaint_job` later reads to run `post_process
    (kind="fix_drawn")` instead of `"hand_drawn")`."""
    query = AsyncMock()
    query.data = f"pp:{FIX_DRAW_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.bot_data["settings"] = _settings(inpaint_relay_url="https://inpaint.example.com")

    status_message = AsyncMock()
    query.message.reply_text.return_value = status_message

    with patch("comfytelegram.handlers._relay_create_job", new=AsyncMock(return_value="tok1")):
        await postprocess_callback(update, context)

    storage.store_inpaint_job.assert_called_once_with(
        "tok1",
        "abc123",
        1,
        query.message.message_thread_id,
        kind="fix",
        editor_message_id=status_message.message_id,
    )


@pytest.mark.asyncio
async def test_hand_draw_relay_failure_edits_the_status_message_not_a_new_reply():
    query = AsyncMock()
    query.data = f"pp:{HAND_DRAW_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.bot_data["settings"] = _settings(inpaint_relay_url="https://inpaint.example.com")

    status_message = AsyncMock()
    query.message.reply_text.return_value = status_message

    with patch(
        "comfytelegram.handlers._relay_create_job", new=AsyncMock(side_effect=RuntimeError("boom"))
    ):
        await postprocess_callback(update, context)

    # 2 calls: the "Uploading…" status message, then `_fetch_source_image`'s
    # fallback notice — not a 3rd new reply for the relay failure itself,
    # which is reported via editing status_message instead.
    assert query.message.reply_text.await_count == 2
    status_message.edit_text.assert_awaited_once_with(
        "Couldn't reach the mask editor server — try again later."
    )
    storage.store_inpaint_job.assert_not_called()


@pytest.mark.asyncio
async def test_hand_draw_a_second_tap_while_uploading_does_not_start_a_second_job():
    query = AsyncMock()
    query.data = f"pp:{HAND_DRAW_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.bot_data["settings"] = _settings(inpaint_relay_url="https://inpaint.example.com")
    query.message.reply_text.return_value = AsyncMock()

    upload_started = asyncio.Event()
    release_upload = asyncio.Event()

    async def _slow_relay_create_job(*_args, **_kwargs) -> str:
        upload_started.set()
        await release_upload.wait()
        return "tok1"

    relay_create_job_mock = AsyncMock(side_effect=_slow_relay_create_job)
    with patch("comfytelegram.handlers._relay_create_job", new=relay_create_job_mock):
        first_tap = asyncio.create_task(postprocess_callback(update, context))
        await upload_started.wait()

        await postprocess_callback(update, context)

        release_upload.set()
        await first_tap

    assert relay_create_job_mock.await_count == 1
    storage.store_inpaint_job.assert_called_once()
    assert query.message.reply_text.await_args_list[-1].args[0] == (
        "Still uploading that image to the mask editor — hang tight."
    )


@pytest.mark.asyncio
async def test_hand_redo_reruns_post_process_with_the_stored_source_and_mask():
    query = AsyncMock()
    query.data = f"pp:{HAND_REDO_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = {
        "source_file_id": "presource123",
        "source_filename": "presource.png",
        "mask_png": b"stored-mask-bytes",
    }
    context = _postprocess_context(storage, profile)

    redone = GeneratedImage(
        data=b"redone",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=redone)
    ) as post_process_mock:
        await postprocess_callback(update, context)

    context.bot.get_file.assert_awaited_once_with("presource123")
    post_process_mock.assert_awaited_once()
    args, kwargs = post_process_mock.await_args
    assert args[1] == "hand_drawn"
    assert args[2] == b"orig"  # from _postprocess_context's get_file stub
    assert args[3] == "presource.png"
    assert kwargs["mask_bytes"] == b"stored-mask-bytes"

    query.message.reply_photo.assert_awaited_once()
    # The new result gets its own redoable row, chained off the same
    # source/mask — so "🔁 Redo (same mask)" keeps working indefinitely.
    storage.store_inpaint_redo.assert_called_once()
    new_result_id_args = storage.store_inpaint_redo.call_args.args
    assert new_result_id_args[0] != "abc123"
    assert new_result_id_args[1:] == ("presource123", "presource.png", b"stored-mask-bytes")

    keyboard = query.message.reply_photo.await_args.kwargs["reply_markup"]
    redo_buttons = [
        b
        for row in keyboard.inline_keyboard
        for b in row
        if b.callback_data.startswith(f"pp:{HAND_REDO_CALLBACK_KIND}:")
    ]
    assert len(redo_buttons) == 1
    assert redo_buttons[0].callback_data == f"pp:{HAND_REDO_CALLBACK_KIND}:{new_result_id_args[0]}"
    # "🔁 x4" rides along in the same row as every redo result, including
    # ones produced by a single "🔁 Redo (same mask)" tap.
    redo4_buttons = [
        b
        for row in keyboard.inline_keyboard
        for b in row
        if b.callback_data.startswith(f"pp:{HAND_REDO4_CALLBACK_KIND}:")
    ]
    assert len(redo4_buttons) == 1
    assert (
        redo4_buttons[0].callback_data == f"pp:{HAND_REDO4_CALLBACK_KIND}:{new_result_id_args[0]}"
    )


@pytest.mark.asyncio
async def test_fix_redo_reruns_post_process_with_fix_drawn_kind():
    query = AsyncMock()
    query.data = f"pp:{FIX_REDO_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = {
        "source_file_id": "presource123",
        "source_filename": "presource.png",
        "mask_png": b"stored-mask-bytes",
    }
    context = _postprocess_context(storage, profile)

    redone = GeneratedImage(
        data=b"redone",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch("comfytelegram.handlers.post_process", new=AsyncMock(return_value=redone)) as mock:
        await postprocess_callback(update, context)

    args, kwargs = mock.await_args
    assert args[1] == "fix_drawn"
    assert kwargs["mask_bytes"] == b"stored-mask-bytes"

    keyboard = query.message.reply_photo.await_args.kwargs["reply_markup"]
    redo_buttons = [
        b
        for row in keyboard.inline_keyboard
        for b in row
        if b.callback_data.startswith(f"pp:{FIX_REDO_CALLBACK_KIND}:")
    ]
    assert len(redo_buttons) == 1
    redo4_buttons = [
        b
        for row in keyboard.inline_keyboard
        for b in row
        if b.callback_data.startswith(f"pp:{FIX_REDO4_CALLBACK_KIND}:")
    ]
    assert len(redo4_buttons) == 1


@pytest.mark.asyncio
async def test_hand_redo4_runs_post_process_four_times_reusing_one_source_download():
    query = AsyncMock()
    query.data = f"pp:{HAND_REDO4_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = {
        "source_file_id": "presource123",
        "source_filename": "presource.png",
        "mask_png": b"stored-mask-bytes",
    }
    context = _postprocess_context(storage, profile)

    def _redone(i: int) -> GeneratedImage:
        return GeneratedImage(
            data=f"redone{i}".encode(),
            filename="out.png",
            full_params=GenerationParams(
                checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
            ),
            unchanged=False,
        )

    with patch(
        "comfytelegram.handlers.post_process",
        new=AsyncMock(side_effect=[_redone(i) for i in range(DRAWN_MASK_REDO4_COUNT)]),
    ) as post_process_mock:
        await postprocess_callback(update, context)

    assert post_process_mock.await_count == DRAWN_MASK_REDO4_COUNT
    # the source image is downloaded once and reused across all four runs,
    # not re-fetched per iteration.
    context.bot.get_file.assert_awaited_once_with("presource123")
    assert query.message.reply_photo.await_count == DRAWN_MASK_REDO4_COUNT
    assert storage.store_inpaint_redo.call_count == DRAWN_MASK_REDO4_COUNT


@pytest.mark.asyncio
async def test_fix_redo4_uses_fix_drawn_kind_four_times():
    query = AsyncMock()
    query.data = f"pp:{FIX_REDO4_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = {
        "source_file_id": "presource123",
        "source_filename": "presource.png",
        "mask_png": b"stored-mask-bytes",
    }
    context = _postprocess_context(storage, profile)

    redone = GeneratedImage(
        data=b"redone",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=redone)
    ) as post_process_mock:
        await postprocess_callback(update, context)

    assert post_process_mock.await_count == DRAWN_MASK_REDO4_COUNT
    assert all(call.args[1] == "fix_drawn" for call in post_process_mock.await_args_list)


@pytest.mark.asyncio
async def test_redo4_stops_after_first_failure_instead_of_running_the_rest():
    query = AsyncMock()
    query.data = f"pp:{HAND_REDO4_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = {
        "source_file_id": "presource123",
        "source_filename": "presource.png",
        "mask_png": b"stored-mask-bytes",
    }
    context = _postprocess_context(storage, profile)

    redone = GeneratedImage(
        data=b"redone",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    # Run 1 fails while run 2 (the other worker's) is still in flight: run 2
    # still finishes and is sent, but no 3rd/4th run may start after the
    # failure. Run 1 only fails once run 2 has started, and run 2 holds
    # until run 1's failure has been recorded.
    calls = 0
    second_started = asyncio.Event()
    first_failed = asyncio.Event()

    async def fake_post_process(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            await second_started.wait()
            first_failed.set()
            raise ComfyUIError("boom")
        second_started.set()
        await first_failed.wait()
        for _ in range(5):
            await asyncio.sleep(0)
        return redone

    with patch(
        "comfytelegram.handlers.post_process",
        new=AsyncMock(side_effect=fake_post_process),
    ) as post_process_mock:
        await postprocess_callback(update, context)

    assert post_process_mock.await_count == 2
    assert query.message.reply_photo.await_count == 1
    # The shared status keeps the error: not deleted by the run that
    # succeeded after it.
    status = query.message.reply_text.return_value
    status.edit_text.assert_awaited_with("Refining hand failed: boom")
    status.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_redo4_moves_the_shared_draft_below_each_result():
    # One status spans all four runs, so after each result goes out its
    # draft needs a fresh id — else it keeps updating above the first image.
    query = AsyncMock()
    query.data = f"pp:{HAND_REDO4_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = {
        "source_file_id": "presource123",
        "source_filename": "presource.png",
        "mask_png": b"stored-mask-bytes",
    }
    context = _postprocess_context(storage, profile)
    status = MagicMock(update=AsyncMock(), edit_text=AsyncMock(), delete=AsyncMock())

    redone = GeneratedImage(
        data=b"redone",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with (
        patch("comfytelegram.handlers.start_reply_status", new=AsyncMock(return_value=status)),
        patch("comfytelegram.handlers.post_process", new=AsyncMock(return_value=redone)),
    ):
        await postprocess_callback(update, context)

    assert status.message_sent.call_count == DRAWN_MASK_REDO4_COUNT
    status.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_redo4_keeps_two_runs_in_flight_at_most():
    query = AsyncMock()
    query.data = f"pp:{HAND_REDO4_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = {
        "source_file_id": "presource123",
        "source_filename": "presource.png",
        "mask_png": b"stored-mask-bytes",
    }
    context = _postprocess_context(storage, profile)

    in_flight = peak = 0

    async def fake_post_process(*args, **kwargs):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        for _ in range(5):
            await asyncio.sleep(0)
        in_flight -= 1
        return GeneratedImage(
            data=b"redone",
            filename="out.png",
            full_params=GenerationParams(
                checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
            ),
            unchanged=False,
        )

    with patch(
        "comfytelegram.handlers.post_process",
        new=AsyncMock(side_effect=fake_post_process),
    ) as post_process_mock:
        await postprocess_callback(update, context)

    assert post_process_mock.await_count == DRAWN_MASK_REDO4_COUNT
    assert peak == DRAWN_MASK_REDO_IN_FLIGHT
    assert query.message.reply_photo.await_count == DRAWN_MASK_REDO4_COUNT
    # One status for the whole tap, removed once every run is out.
    status_replies = [
        c for c in query.message.reply_text.await_args_list if "drawn mask" in c.args[0]
    ]
    assert len(status_replies) == 1
    query.message.reply_text.return_value.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_hand_redo_reports_expired_mask_instead_of_running_post_process():
    query = AsyncMock()
    query.data = f"pp:{HAND_REDO_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = None
    context = _postprocess_context(storage, profile)

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_not_called()
    # Names only the hand flow's own button, not both — a fix-kind redo
    # (FIX_REDO_CALLBACK_KIND) hits the same code path and must name
    # "🩹 Fix Artifact" instead; see the sibling test below.
    query.message.reply_text.assert_awaited_once_with(
        "That mask has expired — draw a new one with 🖌️ Draw Mask."
    )


@pytest.mark.asyncio
async def test_fix_redo_reports_expired_mask_instead_of_running_post_process():
    query = AsyncMock()
    query.data = f"pp:{FIX_REDO_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = None
    context = _postprocess_context(storage, profile)

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_not_called()
    query.message.reply_text.assert_awaited_once_with(
        "That mask has expired — draw a new one with 🩹 Fix Artifact."
    )


@pytest.mark.asyncio
async def test_hand_redo4_reports_expired_mask_instead_of_running_post_process():
    # Also confirms the "hand" vs "fix" label lookup still resolves
    # correctly for a *_redo4 kind, not just the single-redo ones.
    query = AsyncMock()
    query.data = f"pp:{HAND_REDO4_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_inpaint_redo.return_value = None
    context = _postprocess_context(storage, profile)

    with patch("comfytelegram.handlers.post_process", new=AsyncMock()) as post_process_mock:
        await postprocess_callback(update, context)

    post_process_mock.assert_not_called()
    query.message.reply_text.assert_awaited_once_with(
        "That mask has expired — draw a new one with 🖌️ Draw Mask."
    )


@pytest.mark.asyncio
async def test_process_one_inpaint_job_stores_a_redoable_row_and_attaches_redo_button():
    from comfytelegram.handlers import _process_one_inpaint_job

    storage = MagicMock()
    storage.get_pending_result.return_value = {
        "chat_id": 42,
        "file_id": "presource123",
        "filename": "presource.png",
        "base_params": _serialize_generation_params(
            GenerationParams(
                checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
            )
        ),
    }

    status_message = AsyncMock()
    application = MagicMock()
    application.bot.send_message = AsyncMock(return_value=status_message)
    application.bot.get_file = AsyncMock(
        return_value=MagicMock(download_as_bytearray=AsyncMock(return_value=bytearray(b"orig")))
    )
    application.bot.send_photo = AsyncMock(return_value=MagicMock())

    settings = _settings(
        inpaint_relay_url="https://inpaint.example.com", inpaint_relay_shared_secret="shh"
    )
    client = _comfy_client_mock()
    job = {
        "token": "tok1",
        "chat_id": 42,
        "message_thread_id": None,
        "result_id": "abc123",
        "kind": "hand",
    }

    refined = GeneratedImage(
        data=b"refined",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )

    async def report_progress_then_finish(*args, on_progress, **kwargs):
        await on_progress(JobProgress(node_id="3", value=5, max=20))
        return refined

    with (
        patch(
            "comfytelegram.handlers._relay_poll_result",
            new=AsyncMock(return_value={"mask": b"drawn-mask-bytes", "init_data": "raw-init-data"}),
        ),
        patch(
            "comfytelegram.handlers.validate_webapp_init_data", return_value={"user": '{"id": 42}'}
        ),
        patch("comfytelegram.handlers._relay_delete_job", new=AsyncMock()),
        patch(
            "comfytelegram.handlers.post_process",
            new=AsyncMock(side_effect=report_progress_then_finish),
        ),
    ):
        await _process_one_inpaint_job(application, settings, storage, client, job)

    # The first run reports sampling progress on its status, like a redo.
    status_message.edit_text.assert_any_await("Refining hand… 25% (step 5/20)")

    application.bot.send_photo.assert_awaited_once()
    storage.store_inpaint_redo.assert_called_once()
    result_id, source_file_id, source_filename, mask_png = storage.store_inpaint_redo.call_args.args
    assert (source_file_id, source_filename, mask_png) == (
        "presource123",
        "presource.png",
        b"drawn-mask-bytes",
    )

    keyboard = application.bot.send_photo.await_args.kwargs["reply_markup"]
    redo_buttons = [
        b
        for row in keyboard.inline_keyboard
        for b in row
        if b.callback_data.startswith(f"pp:{HAND_REDO_CALLBACK_KIND}:")
    ]
    assert len(redo_buttons) == 1
    assert redo_buttons[0].callback_data == f"pp:{HAND_REDO_CALLBACK_KIND}:{result_id}"


@pytest.mark.asyncio
async def test_process_one_inpaint_job_fix_kind_runs_fix_drawn_post_process():
    from comfytelegram.handlers import _process_one_inpaint_job

    storage = MagicMock()
    storage.get_pending_result.return_value = {
        "chat_id": 42,
        "file_id": "presource123",
        "filename": "presource.png",
        "base_params": _serialize_generation_params(
            GenerationParams(
                checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
            )
        ),
    }

    status_message = AsyncMock()
    application = MagicMock()
    application.bot.send_message = AsyncMock(return_value=status_message)
    application.bot.get_file = AsyncMock(
        return_value=MagicMock(download_as_bytearray=AsyncMock(return_value=bytearray(b"orig")))
    )
    application.bot.send_photo = AsyncMock(return_value=MagicMock())
    application.bot.delete_message = AsyncMock()

    settings = _settings(
        inpaint_relay_url="https://inpaint.example.com", inpaint_relay_shared_secret="shh"
    )
    client = _comfy_client_mock()
    job = {
        "token": "tok1",
        "chat_id": 42,
        "message_thread_id": None,
        "result_id": "abc123",
        "kind": "fix",
        "editor_message_id": 555,
    }

    refined = GeneratedImage(
        data=b"refined",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )

    with (
        patch(
            "comfytelegram.handlers._relay_poll_result",
            new=AsyncMock(return_value={"mask": b"drawn-mask-bytes", "init_data": "raw-init-data"}),
        ),
        patch(
            "comfytelegram.handlers.validate_webapp_init_data", return_value={"user": '{"id": 42}'}
        ),
        patch("comfytelegram.handlers._relay_delete_job", new=AsyncMock()),
        patch("comfytelegram.handlers.post_process", new=AsyncMock(return_value=refined)) as mock,
    ):
        await _process_one_inpaint_job(application, settings, storage, client, job)

    assert mock.await_args.args[1] == "fix_drawn"
    # The spent "Draw over the area…" editor-button message is cleaned up.
    application.bot.delete_message.assert_awaited_once_with(42, 555)
    # 2 calls: the "Fixing artifact…" status message, then
    # `_fetch_source_image`'s fallback notice (`_comfy_client_mock` always
    # raises ComfyUIError, simulating "ComfyUI no longer has this file").
    assert application.bot.send_message.await_count == 2
    assert "Fixing artifact" in application.bot.send_message.await_args_list[0].args[1]

    keyboard = application.bot.send_photo.await_args.kwargs["reply_markup"]
    redo_buttons = [
        b
        for row in keyboard.inline_keyboard
        for b in row
        if b.callback_data.startswith(f"pp:{FIX_REDO_CALLBACK_KIND}:")
    ]
    assert len(redo_buttons) == 1


def test_hand_mode_keyboard_scopes_both_buttons_to_result_id():
    keyboard = _hand_mode_keyboard("abc123", _settings())
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert f"pp:{HAND_AUTO_CALLBACK_KIND}:abc123" in callback_data
    assert f"pp:{HAND_MANUAL_CALLBACK_KIND}:abc123" in callback_data
    assert f"pp:{HAND_DRAW_CALLBACK_KIND}:abc123" not in callback_data


def test_hand_mode_keyboard_offers_draw_mask_only_when_relay_configured():
    keyboard = _hand_mode_keyboard(
        "abc123", _settings(inpaint_relay_url="https://inpaint.example.com")
    )
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert f"pp:{HAND_DRAW_CALLBACK_KIND}:abc123" in callback_data


def test_hand_point_keyboard_labels_cells_by_row_letter_and_column_number():
    keyboard = _hand_point_keyboard("abc123")
    labels = [b.text for row in keyboard.inline_keyboard for b in row]
    assert labels[0] == "A1"
    last_cell_label = labels[HAND_POINT_GRID_SIZE**2 - 1]
    assert last_cell_label == f"{chr(ord('A') + HAND_POINT_GRID_SIZE - 1)}{HAND_POINT_GRID_SIZE}"


def test_hand_point_keyboard_offers_a_finer_grid_button_below_default_density():
    keyboard = _hand_point_keyboard("abc123")
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert f"hpz:abc123:{HAND_POINT_GRID_SIZE_FINE}" in callback_data


def test_hand_point_keyboard_omits_the_finer_grid_button_once_already_fine():
    keyboard = _hand_point_keyboard("abc123", grid_size=HAND_POINT_GRID_SIZE_FINE)
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert not any(data.startswith("hpz:") for data in callback_data)
    assert len(callback_data) == HAND_POINT_GRID_SIZE_FINE**2


@pytest.mark.parametrize("size", [(64, 64), (17, 401)])
def test_draw_hand_point_grid_returns_a_same_size_png(size):
    source = io.BytesIO()
    Image.new("RGB", size, (100, 150, 200)).save(source, format="PNG")

    gridded = _draw_hand_point_grid(source.getvalue())

    out = Image.open(io.BytesIO(gridded))
    assert out.format == "PNG"
    assert out.size == size


def test_draw_hand_point_grid_downscales_a_large_source():
    source = io.BytesIO()
    Image.new("RGB", (4000, 2000), (100, 150, 200)).save(source, format="PNG")

    gridded = _draw_hand_point_grid(source.getvalue())

    out = Image.open(io.BytesIO(gridded))
    assert max(out.size) == HAND_POINT_PREVIEW_MAX_DIM
    assert out.size[0] / out.size[1] == pytest.approx(2.0, rel=0.01)
    assert len(gridded) < TELEGRAM_PHOTO_SIZE_LIMIT


@pytest.mark.asyncio
async def test_hand_point_callback_runs_manual_post_process_with_the_tapped_point():
    query = AsyncMock()
    query.data = f"hp:abc123:{HAND_POINT_GRID_SIZE}:1:2"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"refined",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        await hand_point_callback(update, context)

    post_process_mock.assert_awaited_once()
    assert post_process_mock.await_args.args[1] == "hand_manual"
    expected_point_frac = ((2 + 0.5) / HAND_POINT_GRID_SIZE, (1 + 0.5) / HAND_POINT_GRID_SIZE)
    assert post_process_mock.await_args.kwargs["point_frac"] == expected_point_frac
    assert post_process_mock.await_args.kwargs["box_size_frac"] == pytest.approx(
        HAND_POINT_BOX_SIZE_FRAC_BASE / HAND_POINT_GRID_SIZE
    )
    query.message.reply_photo.assert_awaited_once()
    storage.store_pending_result.assert_called_once()


@pytest.mark.asyncio
async def test_hand_point_callback_shrinks_the_marked_box_for_a_finer_grid():
    query = AsyncMock()
    query.data = f"hp:abc123:{HAND_POINT_GRID_SIZE_FINE}:1:2"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)

    changed_result = GeneratedImage(
        data=b"refined",
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="fluffyfurry.safetensors", positive_prompt="a fox", negative_prompt=""
        ),
        unchanged=False,
    )
    with patch(
        "comfytelegram.handlers.post_process", new=AsyncMock(return_value=changed_result)
    ) as post_process_mock:
        await hand_point_callback(update, context)

    assert post_process_mock.await_args.kwargs["box_size_frac"] == pytest.approx(
        HAND_POINT_BOX_SIZE_FRAC_BASE / HAND_POINT_GRID_SIZE_FINE
    )


@pytest.mark.asyncio
async def test_hand_point_callback_alerts_on_an_expired_result():
    query = AsyncMock()
    query.data = f"hp:abc123:{HAND_POINT_GRID_SIZE}:0:0"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    storage = MagicMock()
    storage.get_pending_result.return_value = None
    context = MagicMock()
    context.bot_data = {"settings": MagicMock(allowed_user_ids=None), "storage": storage}

    await hand_point_callback(update, context)

    query.answer.assert_awaited_once_with(
        "That result has expired — generate a new image.", show_alert=True
    )


@pytest.mark.asyncio
async def test_hand_point_density_callback_rerenders_at_the_finer_grid():
    query = AsyncMock()
    query.data = f"hpz:abc123:{HAND_POINT_GRID_SIZE_FINE}"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    source_png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(source_png, format="PNG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(source_png.getvalue()))
        )
    )

    await hand_point_density_callback(update, context)

    query.message.reply_photo.assert_awaited_once()
    keyboard = query.message.reply_photo.await_args.kwargs["reply_markup"]
    callback_data = [b.callback_data for row in keyboard.inline_keyboard for b in row]
    assert len(callback_data) == HAND_POINT_GRID_SIZE_FINE**2
    assert f"hp:abc123:{HAND_POINT_GRID_SIZE_FINE}:0:0" in callback_data


@pytest.mark.asyncio
async def test_hand_point_density_callback_alerts_on_an_expired_result():
    query = AsyncMock()
    query.data = f"hpz:abc123:{HAND_POINT_GRID_SIZE_FINE}"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    storage = MagicMock()
    storage.get_pending_result.return_value = None
    context = MagicMock()
    context.bot_data = {"settings": MagicMock(allowed_user_ids=None), "storage": storage}

    await hand_point_density_callback(update, context)

    query.answer.assert_awaited_once_with(
        "That result has expired — generate a new image.", show_alert=True
    )


def _page_toggle_context():
    storage = MagicMock()
    storage.get_pending_result.return_value = {
        "base_params": _serialize_generation_params(
            GenerationParams(checkpoint="ckpt", positive_prompt="a fox", negative_prompt="")
        ),
        "chat_id": 1,
        "file_id": "file123",
        "filename": "source.png",
        "detail_prompt": None,
        "detail_negative_prompt": None,
    }
    context = MagicMock()
    context.bot_data = {
        "settings": MagicMock(allowed_user_ids=None),
        "storage": storage,
        "comfy_client": _comfy_client_mock(),
        "profiles": [],
    }
    return context


@pytest.mark.asyncio
async def test_more_button_flips_the_keyboard_in_place():
    """The page toggle edits reply markup only — most of these messages are
    photos, whose *text* Telegram won't let us edit at all."""
    query = AsyncMock()
    query.data = f"pp:{MORE_CALLBACK_KIND}:abc123"
    query.message.reply_markup = _post_process_keyboard("abc123")
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    await postprocess_callback(update, _page_toggle_context())

    query.edit_message_text.assert_not_awaited()
    markup = query.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    rows = [[b.callback_data for b in row] for row in markup.inline_keyboard]
    assert rows == [
        [b.callback_data for b in row]
        for row in _post_process_keyboard("abc123", page=2).inline_keyboard
    ]


@pytest.mark.asyncio
async def test_page_flip_keeps_the_drawn_mask_redo_buttons():
    """A drawn-mask result's redo row can't be rebuilt from storage — the
    `inpaint_redo` row doesn't record which kind produced it — so the flip
    has to carry it across from the keyboard on screen."""
    redo_row = [
        InlineKeyboardButton(
            "🔁 Redo (same mask)", callback_data=f"pp:{HAND_REDO_CALLBACK_KIND}:abc123"
        ),
        InlineKeyboardButton("🔁 x4", callback_data=f"pp:{HAND_REDO4_CALLBACK_KIND}:abc123"),
    ]
    query = AsyncMock()
    query.data = f"pp:{MORE_CALLBACK_KIND}:abc123"
    query.message.reply_markup = InlineKeyboardMarkup(
        list(_post_process_keyboard("abc123").inline_keyboard) + [redo_row]
    )
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    await postprocess_callback(update, _page_toggle_context())

    markup = query.edit_message_reply_markup.await_args.kwargs["reply_markup"]
    assert [b.callback_data for b in markup.inline_keyboard[-1]] == [
        f"pp:{HAND_REDO_CALLBACK_KIND}:abc123",
        f"pp:{HAND_REDO4_CALLBACK_KIND}:abc123",
    ]
    # ...and nothing from page 1 tagged along with it.
    assert f"pp:{MORE_CALLBACK_KIND}:abc123" not in [
        b.callback_data for row in markup.inline_keyboard for b in row
    ]


@pytest.mark.asyncio
async def test_page_flip_swallows_an_unmodified_double_tap():
    """Two taps on ⋯ More produce a byte-identical keyboard the second
    time, which Telegram rejects as BadRequest — not a real failure, and
    not worth routing to the bot-wide error handler."""
    query = AsyncMock()
    query.data = f"pp:{BACK_CALLBACK_KIND}:abc123"
    query.message.reply_markup = _post_process_keyboard("abc123")
    query.edit_message_reply_markup.side_effect = BadRequest("Message is not modified")
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    await postprocess_callback(update, _page_toggle_context())  # must not raise


@pytest.mark.asyncio
async def test_consume_awaiting_kontext_blank_instruction_keeps_waiting():
    """A whitespace-only reply must not silently drop the pending edit —
    the next real instruction would otherwise be generated as a prompt."""
    message = AsyncMock()
    message.text = "   "
    message.message_thread_id = None
    message.chat_id = 1
    message.reply_text = AsyncMock(return_value=MagicMock(message_id=78))
    update = MagicMock()
    update.effective_message = message
    context = MagicMock()
    context.bot = AsyncMock()
    context.chat_data = {"awaiting_kontext": {NO_TOPIC: ("abc123", 77, False, None)}}
    context.bot_data = {"storage": MagicMock()}

    assert await _consume_awaiting_kontext(update, context) is True

    # The re-prompt replaces the original prompt, and is what's tracked now.
    assert context.chat_data["awaiting_kontext"] == {NO_TOPIC: ("abc123", 78, False, None)}
    context.bot.delete_message.assert_awaited_once_with(1, 77)
    message.reply_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_consume_awaiting_kontext_reports_a_failed_source_fetch_on_its_status():
    message = AsyncMock()
    message.text = "make the sky purple"
    message.message_thread_id = None
    message.chat_id = 1
    status_message = AsyncMock()
    message.reply_text = AsyncMock(return_value=status_message)
    update = MagicMock()
    update.effective_message = message

    profile = ModelProfile(match=["*"], display_name="x")
    context = MagicMock()
    context.bot = AsyncMock()
    context.chat_data = {"awaiting_kontext": {NO_TOPIC: ("abc123", 77, False, None)}}
    context.bot_data = {
        "storage": _pending_result_mock(profile, "a fox"),
        "comfy_client": _comfy_client_mock(),
        "settings": MagicMock(),
    }

    with (
        patch(
            "comfytelegram.handlers._fetch_source_image",
            new=AsyncMock(side_effect=RuntimeError("file gone")),
        ),
        patch("comfytelegram.handlers.kontext_edit", new=AsyncMock()) as kontext_mock,
    ):
        assert await _consume_awaiting_kontext(update, context) is True

    kontext_mock.assert_not_awaited()
    # The "describe the change" prompt is gone as soon as the job starts,
    # whether or not the job then succeeds.
    context.bot.delete_message.assert_awaited_once_with(1, 77)
    status_message.edit_text.assert_awaited_once()
    assert "Kontext edit failed" in status_message.edit_text.await_args.args[0]


@pytest.mark.asyncio
async def test_kontext_redo_reruns_the_original_source_and_chains():
    """ "🔁 Redo Kontext" must edit the *pre-edit* source again (not the
    edited result it sits under), and its own result gets a redo too."""
    context = _page_toggle_context()
    storage = context.bot_data["storage"]
    storage.get_kontext_redo.return_value = {
        "source_file_id": "orig_file",
        "source_filename": "orig.png",
        "instruction": "make it night",
        "mask_png": None,
    }
    status_message = AsyncMock()
    query = AsyncMock()
    query.data = "pp:kontext_redo:abc123"
    query.message.reply_text = AsyncMock(return_value=status_message)
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1
    edited = GeneratedImage(data=b"png", filename="out.png", full_params=MagicMock())

    with (
        patch(
            "comfytelegram.handlers._fetch_source_image", new=AsyncMock(return_value=b"src")
        ) as fetch_mock,
        patch("comfytelegram.handlers.kontext_edit", new=AsyncMock(return_value=edited)) as edit,
        patch("comfytelegram.handlers._send_and_store_result", new=AsyncMock()) as send_mock,
    ):
        await postprocess_callback(update, context)

    assert fetch_mock.await_args.args[2:] == ("orig.png", "orig_file")
    assert edit.await_args.args[4] == "make it night"
    new_id = send_mock.await_args.kwargs["result_id"]
    redo_button = send_mock.await_args.kwargs["extra_keyboard_rows"][0][0]
    assert redo_button.callback_data == f"pp:kontext_redo:{new_id}"
    storage.store_kontext_redo.assert_called_once_with(
        new_id, "orig_file", "orig.png", "make it night", None
    )
    assert [b.callback_data for b in send_mock.await_args.kwargs["extra_keyboard_rows"][0]] == [
        f"pp:kontext_redo:{new_id}",
        f"pp:kontext_redo_new:{new_id}",
    ]


@pytest.mark.asyncio
async def test_kontext_redo_new_prompt_edits_the_original_source():
    """ "✏️ New prompt" asks for an instruction, then applies it to the
    pre-edit source rather than the edited image the button sat under."""
    context = _page_toggle_context()
    context.chat_data = {}
    storage = context.bot_data["storage"]
    storage.get_kontext_redo.return_value = {
        "source_file_id": "orig_file",
        "source_filename": "orig.png",
        "instruction": "make it night",
        "mask_png": None,
    }
    query = AsyncMock()
    query.data = "pp:kontext_redo_new:abc123"
    query.message.message_thread_id = None
    query.message.reply_text = AsyncMock(return_value=MagicMock(message_id=77))
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    await postprocess_callback(update, context)

    assert context.chat_data["awaiting_kontext"] == {NO_TOPIC: ("abc123", 77, True, None)}
    assert "make it night" in query.message.reply_text.await_args.args[0]

    message = AsyncMock()
    message.text = "make it snow"
    message.message_thread_id = None
    message.chat_id = 1
    follow_up = MagicMock()
    follow_up.effective_message = message
    context.bot = AsyncMock()
    with patch("comfytelegram.handlers._run_kontext_and_send", new=AsyncMock()) as run_mock:
        assert await _consume_awaiting_kontext(follow_up, context) is True

    args = run_mock.await_args.args
    assert args[3:5] == ("orig_file", "orig.png")
    assert args[6] == "make it snow"


@pytest.mark.asyncio
async def test_kontext_tap_asks_whole_image_or_paint():
    """With the relay configured, "🪄 Kontext Edit" now splits into the old
    whole-image flow and the painted-region one."""
    context = _page_toggle_context()
    query = AsyncMock()
    query.data = "pp:kontext:abc123"
    query.message.reply_text = AsyncMock(return_value=MagicMock(message_id=77))
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    await postprocess_callback(update, context)

    markup = query.message.reply_text.await_args.kwargs["reply_markup"]
    assert [[b.callback_data for b in row] for row in markup.inline_keyboard] == [
        ["pp:kontext_whole:abc123"],
        ["pp:kontext_paint:abc123"],
    ]


@pytest.mark.asyncio
async def test_kontext_whole_tap_asks_the_instruction_directly():
    context = _page_toggle_context()
    context.chat_data = {}
    query = AsyncMock()
    query.data = "pp:kontext_whole:abc123"
    query.message.message_thread_id = None
    query.message.reply_text = AsyncMock(return_value=MagicMock(message_id=77))
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    await postprocess_callback(update, context)

    assert context.chat_data["awaiting_kontext"] == {NO_TOPIC: ("abc123", 77, False, None)}


@pytest.mark.asyncio
async def test_kontext_paint_tap_opens_the_mask_editor():
    context = _page_toggle_context()
    query = AsyncMock()
    query.data = "pp:kontext_paint:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    with patch("comfytelegram.handlers._open_mask_editor", new=AsyncMock()) as editor_mock:
        await postprocess_callback(update, context)

    assert editor_mock.await_args.kwargs["job_kind"] == "kontext"
    # The "✏️ Detail Prompt" editor reused as-is — no new inpaint_relay mode.
    assert editor_mock.await_args.kwargs["meta_overrides"] == {"mode": "mask_prompt"}


@pytest.mark.asyncio
async def test_ask_kontext_painted_instruction_parks_the_mask():
    """The poller has no `ContextTypes.DEFAULT_TYPE`, so the mask rides into
    the same `awaiting_kontext` chat_data slot `_consume_awaiting_kontext`
    pops — as its 4th item. `application.chat_data` is a MappingProxyType
    over a defaultdict, mirrored here, and indexing through the proxy is
    what triggers the factory — it has no `setdefault`."""
    from collections import defaultdict

    application = MagicMock()
    application.chat_data = defaultdict(dict)
    prompt_message = MagicMock(message_id=77, message_thread_id=None)
    application.bot.send_message = AsyncMock(return_value=prompt_message)

    await _ask_kontext_painted_instruction(application, 1, None, "abc123", b"maskbytes")

    # PTB keys `chat_data` by chat id — the entry lands in chat 1's dict.
    assert application.chat_data[1]["awaiting_kontext"] == {
        NO_TOPIC: ("abc123", 77, False, b"maskbytes")
    }


@pytest.mark.asyncio
async def test_painted_kontext_instruction_edits_with_the_parked_mask():
    message = AsyncMock()
    message.text = "red jacket"
    message.message_thread_id = None
    message.chat_id = 1
    message.reply_text = AsyncMock(return_value=AsyncMock())
    update = MagicMock()
    update.effective_message = message

    profile = ModelProfile(match=["*"], display_name="x")
    context = MagicMock()
    context.bot = AsyncMock()
    context.chat_data = {"awaiting_kontext": {NO_TOPIC: ("abc123", 77, False, b"maskbytes")}}
    context.bot_data = {
        "storage": _pending_result_mock(profile, "a fox"),
        "comfy_client": _comfy_client_mock(),
        "settings": MagicMock(),
    }

    edited = GeneratedImage(data=b"png", filename="out.png", full_params=MagicMock())
    with (
        patch("comfytelegram.handlers._fetch_source_image", new=AsyncMock(return_value=b"src")),
        patch("comfytelegram.handlers.kontext_edit", new=AsyncMock(return_value=edited)) as edit,
        patch("comfytelegram.handlers._send_and_store_result", new=AsyncMock()) as send_mock,
    ):
        assert await _consume_awaiting_kontext(update, context) is True

    assert edit.await_args.kwargs["mask_png"] == b"maskbytes"
    # The stitched result is stored under a TELEGRAM_ONLY name: ComfyUI's
    # output dir only holds the ~1MP crop, so a later `_fetch_source_image`
    # must go straight to Telegram's full-image copy.
    sent_image = send_mock.await_args.args[3]
    assert sent_image.filename.startswith("tgonly_")
    # The mask is stored on the redo row too, so both redo buttons replay
    # the same region without redrawing it.
    storage = context.bot_data["storage"]
    assert storage.store_kontext_redo.call_args.args[4] == b"maskbytes"
    new_id = send_mock.await_args.kwargs["result_id"]
    assert [b.callback_data for b in send_mock.await_args.kwargs["extra_keyboard_rows"][0]] == [
        f"pp:kontext_redo:{new_id}",
        f"pp:kontext_redo_new:{new_id}",
    ]


def _kontext_poller_mocks():
    """Storage/application mocks for a `_process_one_inpaint_job` kontext
    tick, shaped like the drawn-mask poller tests above."""
    storage = MagicMock()
    storage.get_pending_result.return_value = {
        "chat_id": 42,
        "file_id": "presource123",
        "filename": "presource.png",
        "base_params": _serialize_generation_params(
            GenerationParams(checkpoint="ckpt", positive_prompt="a fox", negative_prompt="")
        ),
    }
    application = MagicMock()
    application.bot.send_message = AsyncMock(return_value=AsyncMock())
    application.bot.delete_message = AsyncMock()
    settings = _settings(
        inpaint_relay_url="https://inpaint.example.com", inpaint_relay_shared_secret="shh"
    )
    return storage, application, settings


@pytest.mark.asyncio
async def test_process_one_inpaint_job_kontext_kind_runs_the_edit_from_the_editor_prompt():
    """The reused "✏️ Detail Prompt" editor submits mask + instruction in
    one tap — the poller runs the edit straight away, no chat follow-up."""
    from comfytelegram.handlers import _process_one_inpaint_job

    storage, application, settings = _kontext_poller_mocks()
    job = {
        "token": "tok1",
        "chat_id": 42,
        "message_thread_id": None,
        "result_id": "abc123",
        "kind": "kontext",
    }

    with (
        patch(
            "comfytelegram.handlers._relay_poll_result",
            new=AsyncMock(
                return_value={
                    "mask": b"drawn-mask-bytes",
                    "positive": "red jacket",
                    "init_data": "raw-init-data",
                }
            ),
        ),
        patch(
            "comfytelegram.handlers.validate_webapp_init_data", return_value={"user": '{"id": 42}'}
        ),
        patch("comfytelegram.handlers._relay_delete_job", new=AsyncMock()),
        patch("comfytelegram.handlers._run_kontext_and_send_bot", new=AsyncMock()) as run_mock,
        patch("comfytelegram.handlers._ask_kontext_painted_instruction", new=AsyncMock()) as ask,
    ):
        await _process_one_inpaint_job(application, settings, storage, MagicMock(), job)

    ask.assert_not_awaited()
    args = run_mock.await_args.args
    assert args[1:4] == (42, None, "presource123")
    assert args[6] == "red jacket"
    assert args[7] == b"drawn-mask-bytes"


@pytest.mark.asyncio
async def test_process_one_inpaint_job_kontext_kind_blank_prompt_falls_back_to_chat():
    from comfytelegram.handlers import _process_one_inpaint_job

    storage, application, settings = _kontext_poller_mocks()
    job = {
        "token": "tok1",
        "chat_id": 42,
        "message_thread_id": None,
        "result_id": "abc123",
        "kind": "kontext",
    }

    with (
        patch(
            "comfytelegram.handlers._relay_poll_result",
            new=AsyncMock(return_value={"mask": b"m", "positive": "   ", "init_data": "raw"}),
        ),
        patch(
            "comfytelegram.handlers.validate_webapp_init_data", return_value={"user": '{"id": 42}'}
        ),
        patch("comfytelegram.handlers._relay_delete_job", new=AsyncMock()),
        patch("comfytelegram.handlers._run_kontext_and_send_bot", new=AsyncMock()) as run_mock,
        patch("comfytelegram.handlers._ask_kontext_painted_instruction", new=AsyncMock()) as ask,
    ):
        await _process_one_inpaint_job(application, settings, storage, MagicMock(), job)

    run_mock.assert_not_awaited()
    assert ask.await_args.args[3:] == ("abc123", b"m")


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [10, TELEGRAM_PHOTO_SIZE_LIMIT + 1])
async def test_result_images_still_notify(size):
    """The bot is quiet by default (`main.build_application`'s `Defaults`);
    a finished image — photo or oversized document — opts back in."""
    from comfytelegram.handlers import _send_photo_or_document

    send_photo, send_document = AsyncMock(), AsyncMock()
    await _send_photo_or_document(
        send_photo, send_document, b"x" * size, "out.png", MagicMock(), use_jpeg=False
    )

    (sent,) = [m for m in (send_photo, send_document) if m.await_count]
    assert sent.await_args.kwargs["disable_notification"] is False


def test_outline_width_keyboard_kinds_match_the_dispatch_table():
    """Every width button's callback kind is one `postprocess_callback`
    dispatches on (`OUTLINE_WIDTH_CALLBACK_KINDS`), and Cancel is a plain
    `BACK_CALLBACK_KIND` tap — the keyboard and the dispatcher can't drift
    apart silently."""
    from comfytelegram.handlers import OUTLINE_WIDTH_CALLBACK_KINDS, _outline_width_keyboard

    rows = [
        [b.callback_data for b in row] for row in _outline_width_keyboard("abc123").inline_keyboard
    ]
    kinds = [data.split(":")[1] for data in rows[0]]
    assert kinds == list(OUTLINE_WIDTH_CALLBACK_KINDS)
    assert rows[1] == [f"pp:{BACK_CALLBACK_KIND}:abc123"]


def test_to_telegram_sticker_squares_webp_under_the_cap():
    """A non-square transparent PNG becomes a 512x512 WebP with alpha,
    centred, under Telegram's 100KB sticker cap. The opaque band sits flush
    against the source's left edge, so the output's alpha bbox shows the
    pad-to-square centring directly; its noise pushes WebP's file size
    enough that the quality ladder actually has work to do."""
    from comfytelegram.handlers import _to_telegram_sticker

    rng = random.Random(7)
    src = Image.new("RGBA", (400, 150), (0, 0, 0, 0))
    band = Image.new("RGBA", (120, 150))
    pixels = [
        (rng.randrange(256), rng.randrange(256), rng.randrange(256), 255) for _ in range(120 * 150)
    ]
    band.putdata(pixels)
    src.paste(band, (0, 0))
    png = io.BytesIO()
    src.save(png, format="PNG")

    webp = _to_telegram_sticker(png.getvalue())
    assert webp is not None
    assert len(webp) <= TELEGRAM_STICKER_SIZE_LIMIT
    with Image.open(io.BytesIO(webp)) as out:
        assert out.format == "WEBP"
        assert out.size == (512, 512)
        assert out.mode == "RGBA"
        left, top, right, bottom = out.getchannel("A").getbbox()
        # band padded to the middle of a transparent square: centred
        # vertically, flush left — lossy WebP edges get a small tolerance
        assert abs((top + bottom) - 512) < 24
        assert left < 8 and right < 400


def test_to_telegram_sticker_returns_none_on_undecodable_bytes():
    from comfytelegram.handlers import _to_telegram_sticker

    assert _to_telegram_sticker(b"not an image") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options, state",
    [
        (["birefnet.safetensors"], _BG_REMOVAL_STAGED),
        ([], _BG_REMOVAL_UNSTAGED),
        (["something_else.safetensors"], _BG_REMOVAL_UNSTAGED),
    ],
)
async def test_bg_removal_model_gate_reads_the_combo_options(options, state):
    """ "✂️ Remove BG" is gated on `LoadBackgroundRemovalModel` actually
    offering the BiRefNet weights — the combo is built from
    `models/background_removal/`, so an empty/foreign list means unstaged.
    (The combo *format* parsing lives with `ComfyClient`, see
    `tests/test_comfy_client.py`.)"""
    from comfytelegram.handlers import _bg_removal_model_state

    client = MagicMock()
    client.list_background_removal_models = AsyncMock(return_value=options)
    assert await _bg_removal_model_state(client) == state


@pytest.mark.asyncio
async def test_bg_removal_model_gate_treats_query_failure_as_unknown():
    """Can't tell ≠ unstaged: a /object_info hiccup shouldn't block the
    feature — ComfyUI's own queue-time validation reports the real thing."""
    from comfytelegram.handlers import _bg_removal_model_state

    client = MagicMock()
    client.list_background_removal_models = AsyncMock(side_effect=ComfyUIError("offline"))
    assert await _bg_removal_model_state(client) == _BG_REMOVAL_UNKNOWN


@pytest.mark.asyncio
async def test_bg_removal_model_gate_separates_a_missing_node():
    """A ComfyUI without the node type at all is *not* "unstaged": staging
    a file won't help, so the tap needs its own hint instead of queueing a
    graph ComfyUI will reject with a raw validation error."""
    from comfytelegram.handlers import _bg_removal_model_state

    client = MagicMock()
    client.list_background_removal_models = AsyncMock(side_effect=NodeNotInstalledError("nope"))
    assert await _bg_removal_model_state(client) == _BG_REMOVAL_NODE_MISSING


@pytest.mark.asyncio
async def test_remove_bg_tap_hints_about_an_outdated_comfyui():
    """The missing-node state reaches the user as the ComfyUI-update hint,
    not the staging hint, and nothing is queued."""
    query = AsyncMock()
    query.data = f"pp:{BG_REMOVE_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.bot_data["comfy_client"].list_background_removal_models = AsyncMock(
        side_effect=NodeNotInstalledError("no such node")
    )

    with patch("comfytelegram.handlers.remove_background", new=AsyncMock()) as remove_mock:
        await postprocess_callback(update, context)

    remove_mock.assert_not_awaited()
    hint = query.message.reply_text.await_args_list[-1].args[0]
    assert "updating ComfyUI" in hint and "models/background_removal" not in hint


@pytest.mark.parametrize(
    "mode, transparent, expected",
    [
        ("RGBA", True, True),
        ("LA", True, True),
        ("RGB", False, False),
        ("P", False, False),
        # an uploaded screenshot is RGBA and perfectly opaque: an alpha
        # channel alone must not be enough to offer Outline
        ("RGBA", False, False),
    ],
)
def test_has_alpha(mode, transparent, expected):
    from comfytelegram.handlers import _has_alpha

    buf = io.BytesIO()
    alpha = 0 if transparent else 255
    Image.new("RGBA", (8, 8), (255, 0, 0, alpha)).convert(mode).save(buf, format="PNG")
    assert _has_alpha(buf.getvalue()) is expected


def test_has_alpha_true_for_transparent_palette_png():
    from comfytelegram.handlers import _has_alpha

    buf = io.BytesIO()
    im = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    im.convert("P", palette=Image.ADAPTIVE).save(buf, format="PNG", transparency=0)
    assert _has_alpha(buf.getvalue()) is True


@pytest.mark.asyncio
async def test_send_photo_or_document_force_document_skips_the_photo_path():
    """The cutout passes' transparent PNG must never touch sendPhoto —
    Telegram flattens alpha there even with use_jpeg=False."""
    from comfytelegram.handlers import _send_photo_or_document

    send_photo, send_document = AsyncMock(), AsyncMock()
    await _send_photo_or_document(
        send_photo,
        send_document,
        b"x" * 10,
        "sticker.png",
        MagicMock(),
        use_jpeg=False,
        force_document=True,
    )
    send_photo.assert_not_awaited()
    assert send_document.await_args.kwargs["filename"] == "sticker.png"


@pytest.mark.asyncio
async def test_send_cutout_pair_sends_sticker_before_png_document():
    """The UX order the user asked for: sticker preview first, then the
    full-res transparent PNG document (with its keyboard) — and the
    pending_result row still lands."""
    from comfytelegram.handlers import _send_cutout_pair

    order: list[str] = []
    anchor = MagicMock()
    anchor.reply_sticker = AsyncMock(side_effect=lambda **_: order.append("sticker"))
    anchor.reply_text = AsyncMock(side_effect=lambda **_: order.append("text"))
    anchor.reply_document = AsyncMock(
        side_effect=lambda **_: (
            order.append("document") or MagicMock(document=MagicMock(file_id="f"))
        )
    )
    anchor.reply_photo = AsyncMock(side_effect=lambda **_: order.append("photo"))
    storage = MagicMock()
    storage.get_image_format.return_value = "png"
    png = io.BytesIO()
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(png, format="PNG")
    result = GeneratedImage(
        data=png.getvalue(),
        filename="cut.png",
        full_params=GenerationParams(
            checkpoint="c.safetensors", positive_prompt="p", negative_prompt=""
        ),
    )

    await _send_cutout_pair(anchor, {"chat_id": 7}, storage, result)

    assert order == ["sticker", "document"]
    storage.store_pending_result.assert_called_once()


@pytest.mark.asyncio
async def test_send_cutout_pair_sticker_failure_still_delivers_png():
    """A Telegram-rejected sticker (100KB cap, invalid file, flood) is a
    note, not a failure: the PNG document and its `pending_result` row go
    out regardless."""
    from comfytelegram.handlers import _send_cutout_pair

    anchor = MagicMock()
    anchor.reply_sticker = AsyncMock(side_effect=TelegramError("sticker too big"))
    anchor.reply_text = AsyncMock()
    anchor.reply_document = AsyncMock(return_value=MagicMock(document=MagicMock(file_id="f")))
    storage = MagicMock()
    storage.get_image_format.return_value = "png"
    png = io.BytesIO()
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(png, format="PNG")
    result = GeneratedImage(
        data=png.getvalue(),
        filename="cut.png",
        full_params=GenerationParams(
            checkpoint="c.safetensors", positive_prompt="p", negative_prompt=""
        ),
    )

    await _send_cutout_pair(anchor, {"chat_id": 7}, storage, result)

    anchor.reply_text.assert_awaited_once()
    anchor.reply_document.assert_awaited_once()
    storage.store_pending_result.assert_called_once()


@pytest.mark.asyncio
async def test_cutout_pair_failed_sticker_note_never_eats_the_png():
    """The failure note itself can hit Telegram trouble (FloodWait right
    after the rejected sticker is the classic case) — even then the PNG
    document and its `pending_result` row must go out."""
    from comfytelegram.handlers import _send_cutout_pair

    anchor = MagicMock()
    anchor.reply_sticker = AsyncMock(side_effect=TelegramError("sticker too big"))
    anchor.reply_text = AsyncMock(side_effect=TelegramError("flood"))
    anchor.reply_document = AsyncMock(return_value=MagicMock(document=MagicMock(file_id="f")))
    storage = MagicMock()
    storage.get_image_format.return_value = "png"
    png = io.BytesIO()
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(png, format="PNG")
    result = GeneratedImage(
        data=png.getvalue(),
        filename="cut.png",
        full_params=GenerationParams(
            checkpoint="c.safetensors", positive_prompt="p", negative_prompt=""
        ),
    )

    await _send_cutout_pair(anchor, {"chat_id": 7}, storage, result)

    anchor.reply_document.assert_awaited_once()
    storage.store_pending_result.assert_called_once()


def _png_bytes(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (width, height), (255, 0, 0, 128)).save(buf, format="PNG")
    return buf.getvalue()


def test_to_telegram_sticker_keeps_semi_transparent_pixels_intact():
    """A cutout's soft edge must survive the sticker conversion. The
    centring `paste` used to pass the image as its own mask, which blends
    *through* the alpha for RGB and alpha alike: `(200,120,40,128)` came
    out `(100,60,20,64)` — RGB premultiplied (the dark halo around the
    sticker) and alpha squared (the soft edge halved twice). The paste is
    mask-less now, and `resize` needs no manual premultiply because
    Pillow resizes RGBA through `RGBa` internally — measured: the block
    below comes back at ~(201,120,40,128)."""
    from comfytelegram.handlers import _to_telegram_sticker

    # 512x512 source: the resize is an identity, so the only thing that can
    # move these values is the paste (WebP q90 perturbs a solid block by ~1)
    block = Image.fromarray(np.full((160, 160, 4), [200, 120, 40, 128], np.uint8), "RGBA")
    im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    im.paste(block, (176, 176))
    buf = io.BytesIO()
    im.save(buf, format="PNG")

    sticker = Image.open(io.BytesIO(_to_telegram_sticker(buf.getvalue()))).convert("RGBA")
    centre = np.asarray(sticker)[200:310, 200:310].reshape(-1, 4).mean(axis=0)
    assert abs(centre[0] - 200) < 25 and abs(centre[1] - 120) < 25 and abs(centre[2] - 40) < 25
    assert abs(centre[3] - 128) < 20  # the squared-alpha bug lands at 64


@pytest.mark.asyncio
async def test_outline_width_scales_off_the_shorter_side():
    """The handler-side width math: `outline_fraction` × the shorter image
    side, rounded — the builder just receives the pixel count, so this is
    where the Thin/Medium/Thick fractions actually become geometry."""
    query = AsyncMock()
    query.data = "pp:outline_medium:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    # 1000x800 source: shorter side 800 * 0.015 (Medium) = 12px
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(_png_bytes(1000, 800)))
        )
    )

    outline_result = GeneratedImage(
        data=_png_bytes(1000, 800),
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="c.safetensors", positive_prompt="p", negative_prompt=""
        ),
    )
    with patch(
        "comfytelegram.handlers.add_sticker_outline", new=AsyncMock(return_value=outline_result)
    ) as outline_mock:
        await postprocess_callback(update, context)

    assert outline_mock.await_args.args[4] == 12
    fraction = OUTLINE_WIDTH_CALLBACK_KINDS["outline_medium"][0]
    assert round(fraction * 800) == 12  # the table and the math agree


@pytest.mark.asyncio
async def test_outline_width_caps_at_the_max():
    """Huge upscales: the fraction would ask for hundreds of GrowMask
    iterations, so the width is capped at `_OUTLINE_MAX_PX`."""
    from comfytelegram.handlers import _OUTLINE_MAX_PX

    query = AsyncMock()
    query.data = "pp:outline_thick:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            # 4400px: just past the point where Thick (0.03) exceeds the cap,
            # so the cap is what's under test — a 9000px image would spend
            # most of the test decoding pixels
            download_as_bytearray=AsyncMock(return_value=bytearray(_png_bytes(4400, 4400)))
        )
    )

    outline_result = GeneratedImage(
        data=_png_bytes(64, 64),
        filename="out.png",
        full_params=GenerationParams(
            checkpoint="c.safetensors", positive_prompt="p", negative_prompt=""
        ),
    )
    with patch(
        "comfytelegram.handlers.add_sticker_outline", new=AsyncMock(return_value=outline_result)
    ) as outline_mock:
        await postprocess_callback(update, context)

    assert outline_mock.await_args.args[4] == _OUTLINE_MAX_PX


@pytest.mark.asyncio
async def test_outline_tap_on_an_opaque_image_hints_instead_of_queuing():
    """No alpha → the alpha gate explains (Remove BG first) and never
    reaches the width keyboard — outlining an opaque source would white
    out the whole canvas."""
    query = AsyncMock()
    query.data = f"pp:{OUTLINE_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    context = _postprocess_context(storage, profile)
    jpeg = io.BytesIO()
    Image.new("RGB", (64, 64)).save(jpeg, format="JPEG")
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(
            download_as_bytearray=AsyncMock(return_value=bytearray(jpeg.getvalue()))
        )
    )

    await postprocess_callback(update, context)

    hint = query.message.reply_text.await_args_list[-1].args[0]
    assert "Remove BG" in hint
    for call in query.message.reply_text.await_args_list:
        assert "reply_markup" not in call.kwargs  # no width keyboard shown


def _cutout_source_png(width: int, height: int, box: tuple[int, int, int, int]) -> bytes:
    """A transparent PNG with one opaque rectangle (`box`) — what a ✂️ Remove
    BG result looks like, and the source every "🔲 Crop" tap below feeds in."""
    from PIL import ImageDraw

    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle(box, fill=(255, 0, 0, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _crop_tap_context(source: bytes) -> tuple[MagicMock, MagicMock]:
    """A `pp:crop` tap whose pending result downloads as `source` (through the
    Telegram fallback, as in every other post-processing test here)."""
    query = AsyncMock()
    query.data = f"pp:{CROP_CALLBACK_KIND}:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1
    profile = ModelProfile(match=["*"], display_name="x")
    storage = _pending_result_mock(profile, "a fox")
    storage.get_image_format.return_value = "png"
    context = _postprocess_context(storage, profile)
    context.bot.get_file = AsyncMock(
        return_value=MagicMock(download_as_bytearray=AsyncMock(return_value=bytearray(source)))
    )
    return update, context


@pytest.mark.asyncio
async def test_crop_tap_on_an_opaque_image_hints_instead_of_cropping():
    """Same alpha gate as ⭕ Outline: without transparency there is no empty
    space to find, and cropping an opaque frame is just cutting the picture."""
    jpeg = io.BytesIO()
    Image.new("RGB", (600, 400)).save(jpeg, format="JPEG")
    update, context = _crop_tap_context(jpeg.getvalue())

    await postprocess_callback(update, context)

    hint = update.callback_query.message.reply_text.await_args_list[-1].args[0]
    assert "Remove BG" in hint
    update.callback_query.message.reply_sticker.assert_not_awaited()
    context.bot_data["storage"].store_pending_result.assert_not_called()


@pytest.mark.asyncio
async def test_crop_tap_crops_locally_and_its_row_points_at_telegrams_copy():
    """The crop is geometry, not a ComfyUI pass: nothing is queued, and the
    result goes out as the usual sticker + transparent-PNG pair, cropped to
    556x313 from a 1600x900 source at the same 16:9 ratio.

    The stored `filename` matters more here than in the other two cutout
    passes: ComfyUI never wrote this file, so the row has to carry
    `TELEGRAM_ONLY_FILENAME_PREFIX` — otherwise the next tap on the result
    (`⭕ Outline`, "📥 Download file") walks into a doomed `/view` lookup and
    its fallback notice, the trap `_kontext_painted_result` exists for."""
    update, context = _crop_tap_context(_cutout_source_png(1600, 900, (400, 300, 700, 600)))
    client = context.bot_data["comfy_client"]

    await postprocess_callback(update, context)

    client.queue_prompt.assert_not_called()
    query = update.callback_query
    query.message.reply_sticker.assert_awaited_once()
    query.message.reply_document.assert_awaited_once()
    document = query.message.reply_document.await_args.kwargs["document"]
    assert Image.open(io.BytesIO(document.getvalue())).size == (535, 301)
    stored_filename = context.bot_data["storage"].store_pending_result.call_args.args[3]
    assert stored_filename.startswith(TELEGRAM_ONLY_FILENAME_PREFIX)


@pytest.mark.asyncio
async def test_crop_tap_says_so_when_the_subject_already_fills_the_frame():
    """Alpha, so the gate passes — but the subject spans the canvas' full
    height, and an aspect-locked crop cannot trim the sides without changing
    the ratio. A "nothing to crop" note beats sending the same image twice."""
    update, context = _crop_tap_context(_cutout_source_png(1600, 900, (600, 0, 1000, 899)))

    await postprocess_callback(update, context)

    query = update.callback_query
    query.message.reply_sticker.assert_not_awaited()
    query.message.reply_document.assert_not_awaited()
    context.bot_data["storage"].store_pending_result.assert_not_called()


@pytest.mark.asyncio
async def test_crop_tap_reports_an_unexpected_error_without_sending_anything():
    """The branch that justifies not reusing `_run_reporting_errors`: a real
    failure has to stay distinguishable from "nothing to crop", and the status
    message has to resolve either way rather than sit there saying "Cropping…"
    forever."""
    from comfytelegram.handlers import start_reply_status  # noqa: F401  (patch target exists)

    update, context = _crop_tap_context(_cutout_source_png(1600, 900, (400, 300, 700, 600)))
    status = MagicMock()
    status.edit_text = AsyncMock()
    status.delete = AsyncMock()
    with (
        patch("comfytelegram.handlers.start_reply_status", new=AsyncMock(return_value=status)),
        patch("comfytelegram.handlers.crop_transparent_margins", side_effect=ValueError("bad png")),
    ):
        await postprocess_callback(update, context)

    assert "unexpected error" in status.edit_text.await_args.args[0]
    status.delete.assert_not_awaited()
    query = update.callback_query
    query.message.reply_sticker.assert_not_awaited()
    query.message.reply_document.assert_not_awaited()
    context.bot_data["storage"].store_pending_result.assert_not_called()


@pytest.mark.asyncio
async def test_crop_tap_on_a_telegram_only_row_stays_a_single_prefixed_name():
    """Cropping an uploaded edit (`tgonly_edited_…`) must not stack prefixes:
    the source name is stripped before `cropped_` is applied, so the Telegram
    document the user downloads is `tgonly_cropped_edited_…`, not
    `tgonly_cropped_tgonly_edited_…`."""
    update, context = _crop_tap_context(_cutout_source_png(1600, 900, (400, 300, 700, 600)))
    storage = context.bot_data["storage"]
    storage.get_pending_result.return_value["filename"] = "tgonly_edited_abc123.png"

    await postprocess_callback(update, context)

    stored_filename = storage.store_pending_result.call_args.args[3]
    assert stored_filename == f"{TELEGRAM_ONLY_FILENAME_PREFIX}cropped_edited_abc123.png"


@pytest.mark.asyncio
async def test_hand_point_callback_toasts_malformed_callback_data():
    """A truncated `hp:` payload (stale keyboard) used to raise
    ValueError on the 5-way unpack / the `int()` conversions."""
    query = AsyncMock()
    query.data = "hp:abc123"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    storage = MagicMock()
    context = MagicMock()
    context.bot_data = {"settings": MagicMock(allowed_user_ids=None), "storage": storage}

    await hand_point_callback(update, context)

    query.answer.assert_awaited_once_with(
        "That button is from an older version of this bot.", show_alert=True
    )
    storage.get_pending_result.assert_not_called()


@pytest.mark.asyncio
async def test_hand_point_density_callback_toasts_a_non_numeric_grid():
    query = AsyncMock()
    query.data = "hpz:abc123:fine"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    storage = MagicMock()
    context = MagicMock()
    context.bot_data = {"settings": MagicMock(allowed_user_ids=None), "storage": storage}

    await hand_point_density_callback(update, context)

    query.answer.assert_awaited_once_with(
        "That button is from an older version of this bot.", show_alert=True
    )
    storage.get_pending_result.assert_not_called()


@pytest.mark.asyncio
async def test_switch_loras_callback_toasts_a_truncated_toggle_payload():
    """A `swl:` payload shorter than action+result_id used to raise on the
    hard unpack; the toggle's mask/index halves are length-checked too."""
    query = AsyncMock()
    query.data = "swl:t"
    update = MagicMock()
    update.callback_query = query
    update.effective_user.id = 1

    storage = MagicMock()
    storage.get_pending_result.return_value = None
    context = MagicMock()
    context.bot_data = {"settings": MagicMock(allowed_user_ids=None), "storage": storage}

    await switch_loras_callback(update, context)

    query.answer.assert_awaited_once_with(
        "That button is from an older version of this bot.", show_alert=True
    )
