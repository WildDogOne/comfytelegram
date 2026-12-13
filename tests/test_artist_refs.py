"""`<ra>` random-artist tags (`artist_refs`): parsing every slot form, the
prompt weight it renders as, drawing from the tag database without repeats,
the handler glue that rolls one per generation and reports who was picked, and
swapping in a different one afterwards ("🎨 New Artist")."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from comfytelegram.artist_refs import (
    DEFAULT_MIN_POSTS,
    InvalidArtistTagError,
    NoArtistCandidatesError,
    artist_prompt_name,
    artist_tag_text,
    bake_artist_tags,
    default_tag_sources,
    drop_artist_names,
    extract_artist_tags,
    has_artist_tags,
    prompt_artist_names,
    reroll_artist_tags,
    roll_artist_tags,
    strip_artist_tags,
)
from comfytelegram.handlers import (
    AGAIN_ARTIST_CALLBACK_PREFIX,
    _again_keyboard,
    _apply_artist_tags,
    _artist_report,
    _can_reroll_artists,
    _detail_prompt_prefill,
    _expand_detail_prompt_references,
    _resolve_profile_and_prompt,
    generate_message,
    reroll_artist_callback,
)
from comfytelegram.params_serde import (
    deserialize_generation_params,
    serialize_generation_params,
)
from comfytelegram.profiles import ModelProfile, ProfileDefaults
from comfytelegram.prompt_refs import UnknownReferenceError
from comfytelegram.storage import Storage
from comfytelegram.tags import TagDatabase, TagRow, TagSource
from comfytelegram.workflows import GenerationParams, RegionSpec


def _profile(**kwargs) -> ModelProfile:
    return ModelProfile(
        match=["*"],
        display_name="p",
        defaults=ProfileDefaults(width=1024, height=1024),
        **kwargs,
    )


def _row(name: str, category: int, post_count: int) -> TagRow:
    """A `TagRow` without the alias slot these tests don't need."""
    return TagRow(name, category, post_count, ())


@pytest.fixture
def storage(tmp_path: Path) -> Storage:
    s = Storage(tmp_path / "state.sqlite3")
    yield s
    s.close()


@pytest.fixture
def tags_db(tmp_path: Path) -> TagDatabase:
    database = TagDatabase(tmp_path / "tags.sqlite3")
    database.replace_source(
        TagSource.DANBOORU,
        [
            _row("wlop", 1, 30000),
            _row("kurose_makoto", 1, 12000),
            _row("tsukudani_(coke-buta)", 1, 4000),
            _row("one_post_wonder", 1, 3),
            _row("1girl", 0, 9000000),
        ],
    )
    database.replace_source(
        TagSource.E621,
        [_row("manmosu_marimo", 1, 7000), _row("fuf", 1, 6300)],
    )
    yield database
    database.close()


# --- parsing --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "strength", "sources", "min_posts"),
    [
        ("<ra>", None, None, None),
        ("<ra:0.8>", 0.8, None, None),
        ("<RA: 0.8 >", 0.8, None, None),
        ("<random_artist:0.8>", 0.8, None, None),
        ("<randomartist>", None, None, None),
        ("<ra:1:e621>", 1.0, (TagSource.E621,), None),
        ("<ra:0.8:danbooru:2000>", 0.8, (TagSource.DANBOORU,), 2000),
        ("<ra:0.8:e:2000>", 0.8, (TagSource.E621,), 2000),
        ("<ra:::2000>", None, None, 2000),
        ("<ra::both>", None, None, None),
        ("<ra:2>", 2.0, None, None),
    ],
)
def test_every_slot_form(text, strength, sources, min_posts):
    cleaned, (tag,) = extract_artist_tags(f"1girl, {text}, forest")

    assert (tag.strength, tag.sources, tag.min_posts) == (strength, sources, min_posts)
    assert cleaned == "1girl, forest"


def test_tags_are_removed_and_the_commas_tidied():
    cleaned, tags = extract_artist_tags("1girl, <ra>, <ra:0.8:e621>, forest")

    assert cleaned == "1girl, forest"
    assert len(tags) == 2


def test_other_angle_bracket_tags_are_left_alone():
    for text in ("1girl, <ar:2:3>", "<lora:alice:0.7>, 1girl", "a < b"):
        assert extract_artist_tags(text) == (text, [])
        assert not has_artist_tags(text)


@pytest.mark.parametrize(
    "text",
    [
        "<ra:0>",  # would drop the artist the tag just asked for
        "<ra:0.001>",  # a weight this far down is one the checkpoint can't hear
        "<ra:2.5>",  # past where the checkpoint draws the artist's habits
        "<ra:strong>",
        "<ra:0.8:gelbooru>",  # not one of the two dictionaries we have
        "<ra:0.8:e621:lots>",
        "<ra:0.8:e621:1000:extra>",
    ],
)
def test_unusable_tags_are_rejected(text):
    with pytest.raises(InvalidArtistTagError) as excinfo:
        extract_artist_tags(text)
    assert isinstance(excinfo.value, UnknownReferenceError)
    assert text in str(excinfo.value)


def test_a_stray_space_still_matches():
    """Otherwise `<ra >` leaks into the prompt as literal text instead of
    being the tag the user meant."""
    for text in ("<ra >", "<ra :0.8>", "<RA:0.8>"):
        _, tags = extract_artist_tags(f"1girl, {text}")
        assert len(tags) == 1, text


def test_a_tiny_strength_never_renders_in_scientific_notation():
    """ComfyUI's weight syntax reads digits; `(wlop:1e-05)` would be parsed as
    the word `1e-05`."""
    assert artist_tag_text("wlop", 0.00001) == "(wlop:0.00001)"
    assert artist_tag_text("wlop", 0.75) == "(wlop:0.75)"


def test_strip_drops_tags_even_invalid_ones():
    assert strip_artist_tags("a, <ra:0.8:e621:2000>, b") == "a, b"
    assert strip_artist_tags("a, <ra:0>, b") == "a, b"
    assert strip_artist_tags(None) is None


# --- rendering ------------------------------------------------------------------


def test_strength_becomes_a_prompt_weight():
    assert artist_tag_text("wlop", None) == "wlop"
    assert artist_tag_text("wlop", 1.0) == "wlop"
    assert artist_tag_text("wlop", 0.8) == "(wlop:0.8)"
    # A name with parentheses of its own would nest inside the paren spelling,
    # so it gets the bracket one.
    assert artist_tag_text("tsukudani_(coke-buta)", 0.6) == "[tsukudani (coke-buta):0.6]"


def test_an_artist_loses_its_underscores_unless_the_profile_asks():
    # The tag database's spelling is what `random_artists` records and what
    # `tags_db` matches, but the prompt is trained text: spaces.
    assert artist_tag_text("haruyama_kazunari", None) == "haruyama kazunari"
    assert artist_tag_text("hammer_(sunset_beach)", 0.6) == "[hammer (sunset beach):0.6]"
    # `artist_tag_underscores` on a profile opts a tag-trained checkpoint back
    # into the booru spelling.
    assert artist_tag_text("haruyama_kazunari", None, underscores=True) == "haruyama_kazunari"
    assert artist_tag_text("wlop", 0.8, underscores=True) == "(wlop:0.8)"
    # A spaced name still reads back as the stored one, so the re-roll and the
    # exclusion logic don't care which spelling the prompt got.
    assert prompt_artist_names("1girl, haruyama kazunari, [hammer (sunset beach):0.6]") == {
        "1girl",
        "haruyama_kazunari",
        "hammer_(sunset_beach)",
    }
    assert artist_prompt_name("manmosu_marimo") == "manmosu marimo"
    assert artist_prompt_name("manmosu_marimo", underscores=True) == "manmosu_marimo"


def test_prompt_artist_names_normalizes_for_comparison():
    names = prompt_artist_names("1girl, wlop, [tsukudani_(coke-buta):0.8], (forest:0.5), [sky]")

    assert names == {"1girl", "wlop", "tsukudani_(coke-buta)", "forest", "sky"}


def test_prompt_artist_names_keeps_a_names_own_parentheses():
    # No emphasis wrapper around it, so nothing is stripped: this is the form
    # a booru name with a disambiguator appears in when typed straight.
    assert "tsukudani_(coke-buta)" in prompt_artist_names("1girl, tsukudani_(coke-buta)")


def test_default_sources_follow_the_profile():
    assert default_tag_sources(None) == [TagSource.DANBOORU, TagSource.E621]
    assert default_tag_sources("e621") == [TagSource.E621]


# --- rolling --------------------------------------------------------------------


def test_a_bare_tag_picks_an_artist_from_the_default_dictionary(tags_db: TagDatabase):
    _, (tag,) = extract_artist_tags("<ra>")

    fragment, names = roll_artist_tags([tag], tags_db, [TagSource.DANBOORU])

    # No strength: the tag is the bare name — the spaced one the prompt wants,
    # while `names` keeps what the tag database stores.
    assert fragment == artist_prompt_name(names[0])
    assert names[0] in {"wlop", "kurose_makoto", "tsukudani_(coke-buta)"}


def test_the_post_count_floor_keeps_one_post_artists_out(tags_db: TagDatabase):
    _, (tag,) = extract_artist_tags(f"<ra:::{DEFAULT_MIN_POSTS}>")

    for _ in range(20):
        _, names = roll_artist_tags([tag], tags_db, [TagSource.DANBOORU])
        assert names[0] != "one_post_wonder"


def test_the_dictionary_slot_narrows_the_draw(tags_db: TagDatabase):
    _, (tag,) = extract_artist_tags("<ra:0.8:e621>")

    fragment, names = roll_artist_tags([tag], tags_db, [TagSource.DANBOORU])

    assert artist_prompt_name(names[0]) in fragment
    assert names[0] in {"manmosu_marimo", "fuf"}


def test_two_tags_never_pick_the_same_artist(tags_db: TagDatabase):
    _, tags = extract_artist_tags("<ra>, <ra>, <ra>")

    _, names = roll_artist_tags(tags, tags_db, [TagSource.DANBOORU])

    assert len(names) == 3
    assert len(set(names)) == 3


def test_an_artist_the_prompt_names_is_not_picked_again(tags_db: TagDatabase):
    _, (tag,) = extract_artist_tags("<ra>")

    _, names = roll_artist_tags(
        [tag],
        tags_db,
        [TagSource.DANBOORU],
        exclude_names=prompt_artist_names("1girl, wlop, forest"),
    )

    assert names[0] in {"kurose_makoto", "tsukudani_(coke-buta)"}


def test_a_parenthesized_artist_already_in_the_prompt_is_skipped(tags_db: TagDatabase):
    """The name's own parentheses are part of it, so an exclusion check that
    trimmed trailing brackets would miss it and `<ra>` would name the same
    artist twice."""
    _, (tag,) = extract_artist_tags("<ra>")

    _, names = roll_artist_tags(
        [tag],
        tags_db,
        [TagSource.DANBOORU],
        exclude_names=prompt_artist_names("1girl, tsukudani_(coke-buta)"),
    )

    assert names[0] in {"wlop", "kurose_makoto"}


def test_the_strength_shows_up_as_a_weight(tags_db: TagDatabase):
    _, (tag,) = extract_artist_tags("<ra:0.6>")

    fragment, names = roll_artist_tags([tag], tags_db, [TagSource.DANBOORU])

    assert fragment == artist_tag_text(names[0], 0.6)


def test_an_impossible_floor_says_so_instead_of_generating_without_one(tags_db: TagDatabase):
    _, (tag,) = extract_artist_tags("<ra:0.8:danbooru:999999>")

    with pytest.raises(NoArtistCandidatesError) as excinfo:
        roll_artist_tags([tag], tags_db, [TagSource.DANBOORU])

    assert isinstance(excinfo.value, UnknownReferenceError)
    assert "999999" in str(excinfo.value)


def test_no_tags_means_no_draw(tags_db: TagDatabase):
    assert roll_artist_tags([], tags_db, [TagSource.DANBOORU]) == ("", [])


# --- handler glue ---------------------------------------------------------------


def test_resolve_profile_and_prompt_collects_the_tags_without_resolving(storage):
    _, effective, _, raw_positive, _, _, artists = _resolve_profile_and_prompt(
        1, "ckpt", "1girl, <ra:0.8:e621>", storage, [_profile()]
    )

    assert effective == "1girl"
    assert raw_positive == "1girl, <ra:0.8:e621>"  # Show Prompt's copy keeps the tag
    assert len(artists.positive) == 1
    assert artists.negative == []


def test_resolve_profile_and_prompt_splits_the_sides(storage):
    *_, artists = _resolve_profile_and_prompt(
        1, "ckpt", "1girl, <ra>\n---\nlowres, <ra>", storage, [_profile()]
    )

    assert len(artists.positive) == 1 and len(artists.negative) == 1
    assert artists


def test_a_favorite_can_carry_the_tag(storage):
    from comfytelegram.handlers import _reference_expander

    storage.save_favorite(7, "style", "misc", "<ra:0.8:e621>")
    _, effective, _, _, _, _, artists = _resolve_profile_and_prompt(
        1,
        "ckpt",
        "1girl, $style",
        storage,
        [_profile()],
        references=_reference_expander(storage, 1, 7),
    )

    assert effective == "1girl"
    assert len(artists.positive) == 1
    assert artists.positive[0].sources == (TagSource.E621,)


def _context(
    storage: Storage, tags_db: TagDatabase, profile: ModelProfile | None = None
) -> MagicMock:
    context = MagicMock()
    context.chat_data = {}
    context.bot_data = {
        "storage": storage,
        "tags_db": tags_db,
        "profiles": [profile or _profile()],
        "comfy_client": MagicMock(),
        "settings": MagicMock(allowed_user_ids=None, progress_drafts=False),
    }
    return context


def test_a_profile_can_keep_the_booru_spelling(tags_db, storage):
    """`artist_tag_underscores` is the opt-out for a checkpoint captioned
    straight off tag strings. Only the prompt spelling changes — the recorded
    artist is the stored name either way, so "🎨 New Artist" still finds it."""
    *_, artists = _resolve_profile_and_prompt(
        1, "ckpt", "1girl, <ra>", storage, [_profile(artist_tag_underscores=True)]
    )

    positive, _, names = _apply_artist_tags(
        artists, _context(storage, tags_db), _profile(artist_tag_underscores=True), "1girl", ""
    )

    assert names[0] in {"kurose_makoto", "tsukudani_(coke-buta)", "manmosu_marimo", "fuf", "wlop"}
    assert positive == f"1girl, {names[0]}"


def test_a_spaced_artist_is_still_the_recorded_one(tags_db):
    """The round-trip the re-roll depends on: a prompt written with spaces has
    to give back the underscored name `random_artists` recorded, or "🎨 New
    Artist" would leave the old artist in and draw a second one."""
    positive, _, names = reroll_artist_tags(
        "1girl, kurose makoto", "lowres", ["kurose_makoto"], tags_db, [TagSource.DANBOORU]
    )

    assert names[0] != "kurose_makoto"
    assert "kurose makoto" not in positive
    assert artist_prompt_name(names[0]) in positive


def test_apply_artist_tags_appends_to_both_sides_and_keeps_them_apart(storage, tags_db):
    *_, artists = _resolve_profile_and_prompt(
        1, "ckpt", "1girl, <ra:0.8>\n---\nlowres, <ra>", storage, [_profile()]
    )

    positive, negative, names = _apply_artist_tags(
        artists, _context(storage, tags_db), _profile(), "1girl", "lowres"
    )

    assert len(names) == 2
    assert names[0] != names[1]
    assert artist_prompt_name(names[0]) in positive and artist_prompt_name(names[1]) in negative
    assert ":0.8)" in positive or ":0.8]" in positive


def test_the_negative_side_never_pushes_against_an_artist_the_positive_names(storage, tags_db):
    """`wlop` written by hand on the positive line is off the table for the
    negative `<ra>` too — pushing against the style the positive side is asking
    for is a contradiction, and one name on both sides also makes it ambiguous
    later which token a `<ra>` added."""
    *_, artists = _resolve_profile_and_prompt(
        1, "ckpt", "1girl, wlop, <ra>\n---\nlowres, <ra>", storage, [_profile()]
    )

    _, _, names = _apply_artist_tags(
        artists, _context(storage, tags_db), _profile(), "1girl, wlop", "lowres"
    )

    assert len(names) == 2 and "wlop" not in names


def test_apply_artist_tags_is_a_noop_without_a_tag(storage, tags_db):
    context = _context(storage, tags_db)
    context.bot_data.pop("tags_db")  # a prompt without <ra> must not need the database

    *_, artists = _resolve_profile_and_prompt(1, "ckpt", "1girl", storage, [_profile()])
    positive, negative, names = _apply_artist_tags(artists, context, None, "1girl", "lowres")

    assert (positive, negative, names) == ("1girl", "lowres", [])


def _message_update(
    text: str,
    storage: Storage,
    tags_db: TagDatabase,
    profile: ModelProfile | None = None,
):
    message = AsyncMock()
    message.text = text
    message.message_thread_id = None
    message.from_user.id = 7
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = 1
    update.effective_user.id = 7
    return message, update, _context(storage, tags_db, profile)


async def _run_generate_message(
    text: str,
    storage: Storage,
    tags_db: TagDatabase,
    profile: ModelProfile | None = None,
):
    message, update, context = _message_update(text, storage, tags_db, profile)
    with (
        patch(
            "comfytelegram.handlers._resolve_checkpoint_or_default",
            new=AsyncMock(return_value="ckpt.safetensors"),
        ),
        # Called only to build `_run_reporting_errors`' argument, which then
        # reports nothing came back — no image delivery to mock.
        patch("comfytelegram.handlers.generate", new=MagicMock()) as generate,
        patch("comfytelegram.handlers._run_reporting_errors", new=AsyncMock(return_value=None)),
        patch("comfytelegram.handlers.start_reply_status", new=AsyncMock()),
    ):
        await generate_message(update, context)
    return message, generate


@pytest.mark.asyncio
async def test_generate_message_puts_the_pick_in_the_prompt_and_records_it(storage, tags_db):
    _, generate = await _run_generate_message("1girl, forest, <ra>", storage, tags_db)

    prompt = generate.call_args.args[2]
    artist = prompt.rsplit(", ", 1)[-1]
    recorded = generate.call_args.kwargs["random_artists"]
    # No `tag_dictionary` on the profile, so either dictionary is fair game.
    assert recorded[0] in {
        "wlop",
        "kurose_makoto",
        "tsukudani_(coke-buta)",
        "manmosu_marimo",
        "fuf",
    }
    # Both ends pinned rather than one derived from the other: the record holds
    # the stored name, the prompt holds the spaced one — an underscore in the
    # prompt means the conversion came off somewhere on this path.
    assert recorded == [artist.replace(" ", "_")]
    assert "_" not in artist
    # The tag itself is gone from what gets sampled, but kept as typed.
    assert "<ra>" not in prompt
    assert generate.call_args.kwargs["raw_positive_prompt"] == "1girl, forest, <ra>"


@pytest.mark.asyncio
async def test_generate_message_writes_a_multiword_artist_with_spaces(storage, tags_db):
    """The same path with the draw pinned to one multi-word artist — `wlop` and
    `fuf` are spelled the same either way, so a test that happened to draw one
    of those would not notice the underscores coming back. 6500 posts leaves
    `manmosu_marimo` as the only e621 artist that can be drawn at all."""
    _, generate = await _run_generate_message("1girl, forest, <ra:0.8:e621:6500>", storage, tags_db)

    assert generate.call_args.args[2] == "1girl, forest, (manmosu marimo:0.8)"
    assert generate.call_args.kwargs["random_artists"] == ["manmosu_marimo"]


@pytest.mark.asyncio
async def test_two_tags_pick_two_artists(storage, tags_db):
    _, generate = await _run_generate_message("2girls, <ra>, <ra:0.7>", storage, tags_db)

    assert len(generate.call_args.kwargs["random_artists"]) == 2


@pytest.mark.asyncio
async def test_a_region_line_picks_its_own_artist(storage, tags_db):
    _, generate = await _run_generate_message(
        "2girls, <ra>\n[left] red hair, <ra>\n[right] blue hair", storage, tags_db
    )

    kwargs = generate.call_args.kwargs
    assert len(kwargs["random_artists"]) == 2
    global_artist, region_artist = kwargs["random_artists"]
    assert artist_prompt_name(global_artist) in generate.call_args.args[2]
    assert artist_prompt_name(region_artist) in kwargs["regions"][0].prompt
    assert artist_prompt_name(region_artist) not in kwargs["regions"][1].prompt


@pytest.mark.asyncio
async def test_a_region_line_never_draws_an_artist_the_global_line_names(storage, tmp_path):
    """The proof that a region's `<ra>` sees the global line's hand-written
    artists, not just the earlier picks: with `wlop` the only artist above the
    floor and the global line naming `wlop`, the region has nothing left to
    draw — and that's reported, rather than putting the same artist on both
    characters (which "🎨 New Artist" would then undo by deleting the tag the
    user typed)."""
    only_wlop = TagDatabase(tmp_path / "only_wlop.sqlite3")
    only_wlop.replace_source(
        TagSource.DANBOORU, [_row("wlop", 1, 30000), _row("1girl", 0, 9000000)]
    )
    try:
        message, generate = await _run_generate_message(
            "1girl, wlop\n[left] red hair, <ra>", storage, only_wlop
        )
    finally:
        only_wlop.close()

    generate.assert_not_called()
    assert "No artist tags" in message.reply_text.await_args.args[0]


@pytest.mark.asyncio
async def test_an_impossible_tag_is_reported_instead_of_generating(storage, tags_db):
    message, generate = await _run_generate_message(
        "1girl, <ra:0.8:danbooru:999999>", storage, tags_db
    )

    generate.assert_not_called()
    assert "999999" in message.reply_text.await_args.args[0]


@pytest.mark.asyncio
async def test_a_stream_rolls_a_fresh_artist_for_every_image(storage, tags_db):
    """The headline of the per-generation design: one `<ra>` in a stream
    prompt means the artist is drawn again for every image, not once for the
    whole run. The draw itself is stubbed so this tests the wiring, not the
    randomness (`tests/test_tags.py` covers the draw)."""
    from comfytelegram.handlers import _run_stream

    draws = iter(
        [
            ("pre_roll", ["pre_roll"]),  # the before-the-loop check that the tag works
            ("one_artist", ["one_artist"]),
            ("two_artist", ["two_artist"]),
            ("three_artist", ["three_artist"]),
        ]
    )

    def fake_roll(tags, *_args, **_kwargs):
        """Stands in for `roll_artist_tags`, including its no-op on an empty
        tag list (the negative side here), so each real draw is one call."""
        return next(draws) if tags else ("", [])

    context = _context(storage, tags_db)
    context.bot_data["active_streams"] = {}
    message = AsyncMock()
    message.message_thread_id = None
    message.from_user.id = 7

    async def fake_stream(_context, _chat_id, _message, next_images, pose_png=None):
        for _ in range(3):
            await next_images(MagicMock(), "Streaming")

    with (
        patch(
            "comfytelegram.handlers._resolve_checkpoint_or_default",
            new=AsyncMock(return_value="ckpt.safetensors"),
        ),
        patch("comfytelegram.handlers._stream_images", new=AsyncMock(side_effect=fake_stream)),
        patch("comfytelegram.handlers.roll_artist_tags", side_effect=fake_roll),
        patch("comfytelegram.handlers.generate", new=AsyncMock()) as generate,
    ):
        await _run_stream(context, 1, message, "a fox, <ra>")

    prompts = [call.args[2] for call in generate.call_args_list]
    recorded = [call.kwargs["random_artists"] for call in generate.call_args_list]
    assert prompts == ["a fox, one_artist", "a fox, two_artist", "a fox, three_artist"]
    assert recorded == [["one_artist"], ["two_artist"], ["three_artist"]]


def test_the_done_report_names_the_artist():
    assert _artist_report([]) == ""
    assert _artist_report(["wlop"]) == "\n🎨 Artist: wlop"
    assert _artist_report(["wlop", "fuf"]) == "\n🎨 Artists: wlop, fuf"
    # The report names a person, so it reads as one — not as a tag id.
    assert _artist_report(["kurose_makoto"]) == "\n🎨 Artist: kurose makoto"


# --- re-rolling the artist ("🎨 New Artist") ------------------------------------


def test_drop_artist_names_takes_the_fragment_and_keeps_its_weight():
    cleaned, dropped = drop_artist_names("1girl, forest, (kurose_makoto:0.8)", ["kurose_makoto"])

    assert cleaned == "1girl, forest"
    assert dropped == [("kurose_makoto", 0.8)]


def test_drop_artist_names_reads_the_bracket_spelling_of_a_parenthesised_name():
    cleaned, dropped = drop_artist_names(
        "1girl, [tsukudani_(coke-buta):0.6]", ["tsukudani_(coke-buta)"]
    )

    assert cleaned == "1girl"
    assert dropped == [("tsukudani_(coke-buta)", 0.6)]


def test_drop_artist_names_leaves_everything_else_alone():
    cleaned, dropped = drop_artist_names("1girl, wlop_costume, forest", ["wlop"])

    assert cleaned == "1girl, wlop_costume, forest"
    assert dropped == []


def test_reroll_replaces_the_artist_and_keeps_the_rest_of_the_prompt(tags_db):
    positive, negative, names = reroll_artist_tags(
        "1girl, forest, wlop", "lowres", ["wlop"], tags_db, [TagSource.DANBOORU]
    )

    assert negative == "lowres"
    assert len(names) == 1 and names[0] != "wlop"
    assert positive.startswith("1girl, forest, ")
    assert positive.endswith(artist_prompt_name(names[0]))


def test_reroll_never_draws_an_artist_the_previous_run_already_used(tags_db):
    seen = set()
    for _ in range(8):
        positive, _, names = reroll_artist_tags(
            "1girl, wlop", "lowres, fuf", ["wlop", "fuf"], tags_db, [TagSource.DANBOORU]
        )
        assert "wlop" not in positive and "fuf" not in positive
        seen.update(names)

    # Both dictionaries' artists were off the table, so only the two remaining
    # danbooru artists above the default floor could come back at all.
    assert seen <= {"kurose_makoto", "tsukudani_(coke-buta)"}


def test_reroll_keeps_each_artist_on_the_side_it_was_on(tags_db):
    positive, negative, names = reroll_artist_tags(
        "1girl, wlop", "lowres, fuf", ["wlop", "fuf"], tags_db, [TagSource.DANBOORU]
    )

    assert artist_prompt_name(names[0]) in positive and artist_prompt_name(names[1]) in negative
    assert "lowres" in negative and "wlop" not in negative


def test_reroll_reuses_the_dictionary_and_floor_from_the_tag(tags_db):
    _, _, names = reroll_artist_tags(
        "1girl, wlop",
        "",
        ["wlop"],
        tags_db,
        [TagSource.DANBOORU],
        raw_positive="1girl, <ra::e621>",
    )

    assert names[0] in {"manmosu_marimo", "fuf"}


def test_reroll_falls_back_to_the_strength_the_artist_was_drawn_at(tags_db):
    """A `<ra>` carried in by a `$name` isn't in the raw prompt, so the tag's
    slots are gone — what's left is the weight the artist was actually drawn
    with, read back off the finished prompt."""
    positive, _, names = reroll_artist_tags(
        "1girl, (wlop:0.4)", "", ["wlop"], tags_db, [TagSource.DANBOORU]
    )

    artist = names[0]
    # The bracket spelling for a name with parentheses of its own, as always,
    # and the spaced spelling the prompt is written with.
    spaced = artist_prompt_name(artist)
    wrapped = f"[{spaced}:0.4]" if "(" in spaced else f"({spaced}:0.4)"
    assert wrapped in positive


def test_reroll_without_a_recorded_artist_changes_nothing(tags_db):
    positive, negative, names = reroll_artist_tags(
        "1girl", "lowres", [], tags_db, [TagSource.DANBOORU], raw_positive="1girl, <ra>"
    )

    assert (positive, negative, names) == ("1girl", "lowres", [])


def test_reroll_reports_a_filter_that_matches_nothing(tags_db):
    with pytest.raises(NoArtistCandidatesError):
        reroll_artist_tags(
            "1girl, wlop",
            "",
            ["wlop"],
            tags_db,
            [TagSource.DANBOORU],
            raw_positive="1girl, <ra:0.8:danbooru:999999>",
        )


def test_reroll_carries_a_region_pick_it_cannot_reach(tags_db):
    """A `/rp` run records its region artists in the same list. They live in
    the region prompts, which this doesn't rewrite, so they must survive the
    swap — credited, and still excluded from the new draw."""
    positive, _, names = reroll_artist_tags(
        "1girl, wlop", "", ["wlop", "fuf"], tags_db, [TagSource.DANBOORU]
    )

    assert names[0] != "wlop" and "fuf" in names
    assert "fuf" not in positive and "wlop" not in positive


def test_the_button_needs_the_artist_in_the_prompt_it_rewrites():
    global_run = GenerationParams(
        "ckpt", "1girl, wlop", "lowres", random_artists=["wlop"], raw_positive_prompt="1girl, <ra>"
    )
    region_only = GenerationParams(
        "ckpt",
        "1girl",
        "lowres",
        random_artists=["wlop"],
        regions=[RegionSpec("left", "1girl, wlop", 0.0, 0.0, 0.5, 1.0)],
    )
    no_artist = GenerationParams("ckpt", "1girl", "lowres")

    assert _can_reroll_artists(global_run)
    # Nothing in the global prompts to swap, so the button would only repeat.
    assert not _can_reroll_artists(region_only)
    assert not _can_reroll_artists(no_artist)


def test_again_keyboard_offers_the_button_only_for_a_random_artist_run():
    plain = [button.text for button in _again_keyboard("snap123").inline_keyboard[0]]
    row = _again_keyboard("snap123", reroll_artists=True).inline_keyboard[0]

    assert plain == ["🔁 Generate Again", "▶️ Stream"]
    assert [button.text for button in row] == [
        "🔁 Generate Again",
        "🎨 New Artist",
        "▶️ Stream",
    ]
    # Scoped to the same snapshot as its neighbours, and inside `again:`'s
    # pattern so `main.py`'s ordering decides which handler gets it.
    assert row[1].callback_data == f"{AGAIN_ARTIST_CALLBACK_PREFIX}snap123"


def _snapshot_params(**kwargs) -> GenerationParams:
    params = {
        "positive_prompt": "a fox, wlop",
        "negative_prompt": "lowres",
        "random_artists": ["wlop"],
        "raw_positive_prompt": "a fox, <ra>",
    }
    params.update(kwargs)
    return GenerationParams("ckpt.safetensors", **params)


async def _run_reroll(
    storage: Storage,
    tags_db: TagDatabase,
    params: GenerationParams,
    *,
    snapshot_id: str = "snap123",
    store: bool = True,
    profile: ModelProfile | None = None,
):
    if store:
        storage.store_generation_snapshot(snapshot_id, 1, serialize_generation_params(params))
    query = AsyncMock()
    query.data = f"{AGAIN_ARTIST_CALLBACK_PREFIX}{snapshot_id}"
    query.message.message_thread_id = None
    update = MagicMock()
    update.callback_query = query
    update.effective_chat.id = 1
    update.effective_user.id = 7
    context = _context(storage, tags_db, profile)
    with (
        patch("comfytelegram.handlers.repeat", new=MagicMock()) as repeat,
        patch("comfytelegram.handlers._run_reporting_errors", new=AsyncMock(return_value=None)),
        patch("comfytelegram.handlers.start_reply_status", new=AsyncMock()),
        patch("comfytelegram.handlers._deliver_generation_result", new=AsyncMock()),
    ):
        await reroll_artist_callback(update, context)
    return query, repeat


@pytest.mark.asyncio
async def test_new_artist_keeps_the_profile_spelling(storage, tags_db):
    """ "🎨 New Artist" reads the spelling off the profile as well as the
    dictionary, so a checkpoint that wants the booru form keeps getting it —
    and a snapshot re-roll is a roll like any other in that respect."""
    _, repeat = await _run_reroll(
        storage,
        tags_db,
        _snapshot_params(raw_positive_prompt="a fox, <ra::danbooru:10000>"),
        profile=_profile(artist_tag_underscores=True),
    )

    fresh = repeat.call_args.args[1]
    # `wlop` is the other danbooru artist above 10000 posts, and it is the pick
    # this snapshot already made, so the replacement is pinned to one artist.
    assert fresh.random_artists == ["kurose_makoto"]
    assert fresh.positive_prompt == "a fox, kurose_makoto"


@pytest.mark.asyncio
async def test_new_artist_repeats_the_snapshot_with_a_different_artist(storage, tags_db):
    _, repeat = await _run_reroll(storage, tags_db, _snapshot_params())

    fresh = repeat.call_args.args[1]
    assert fresh.random_artists != ["wlop"] and len(fresh.random_artists) == 1
    artist = fresh.random_artists[0]
    assert artist_prompt_name(artist) in fresh.positive_prompt
    assert fresh.positive_prompt.startswith("a fox, ")
    # Everything else about the run stays as it was.
    assert fresh.negative_prompt == "lowres"
    assert fresh.raw_positive_prompt == "a fox, <ra>"
    assert fresh.checkpoint == "ckpt.safetensors"


@pytest.mark.asyncio
async def test_new_artist_keeps_the_dictionary_the_snapshot_asked_for(storage, tags_db):
    _, repeat = await _run_reroll(
        storage, tags_db, _snapshot_params(raw_positive_prompt="a fox, <ra::e621>")
    )

    assert repeat.call_args.args[1].random_artists[0] in {"manmosu_marimo", "fuf"}


@pytest.mark.asyncio
async def test_new_artist_answers_an_expired_result_without_generating(storage, tags_db):
    query, repeat = await _run_reroll(storage, tags_db, _snapshot_params(), store=False)

    repeat.assert_not_called()
    assert "expired" in query.answer.await_args.args[0]


@pytest.mark.asyncio
async def test_new_artist_answers_a_run_that_used_no_random_artist(storage, tags_db):
    query, repeat = await _run_reroll(
        storage,
        tags_db,
        _snapshot_params(positive_prompt="a fox", random_artists=[]),
    )

    repeat.assert_not_called()
    assert "random artist" in query.answer.await_args.args[0]


@pytest.mark.asyncio
async def test_new_artist_reports_an_impossible_filter_instead_of_generating(storage, tags_db):
    query, repeat = await _run_reroll(
        storage,
        tags_db,
        _snapshot_params(raw_positive_prompt="a fox, <ra:0.8:danbooru:999999>"),
    )

    repeat.assert_not_called()
    assert "999999" in query.answer.await_args.args[0]


@pytest.mark.asyncio
async def test_a_snapshot_stream_rolls_a_fresh_artist_for_every_image(storage, tags_db):
    """ "▶️ Stream" on a `<ra>` run repeats that snapshot's prompt, but like
    `/stream` it draws the artist again per image — the snapshot freezes the
    prompt around the artist, not the artist."""
    from comfytelegram.handlers import _start_snapshot_stream

    draws = iter(["pre_roll", "one_artist", "two_artist", "three_artist"])

    def fake_reroll(positive, negative, artists, *_args, **_kwargs):
        """Stands in for the draw so this tests the wiring, not the randomness
        (`tests/test_tags.py` covers the draw) — including taking the previous
        pick back out, so the prompt never stacks artists. The first call is
        the check before the loop that a bad filter is reported up front."""
        name = next(draws)
        cleaned = ", ".join(part for part in positive.split(", ") if part not in artists)
        return f"{cleaned}, {name}", negative, [name]

    context = _context(storage, tags_db)
    context.bot_data["active_streams"] = {}
    message = AsyncMock()
    message.message_thread_id = None

    async def fake_stream(_context, _chat_id, _message, next_images, pose_png=None):
        for _ in range(3):
            await next_images(MagicMock(), "Streaming")

    with (
        patch("comfytelegram.handlers._stream_images", new=AsyncMock(side_effect=fake_stream)),
        patch("comfytelegram.handlers.reroll_artist_tags", side_effect=fake_reroll),
        patch("comfytelegram.handlers.repeat", new=AsyncMock()) as repeat,
    ):
        await _start_snapshot_stream(context, 1, message, _snapshot_params())
        await context.bot_data["active_streams"][1]

    assert [call.args[1].positive_prompt for call in repeat.call_args_list] == [
        "a fox, one_artist",
        "a fox, two_artist",
        "a fox, three_artist",
    ]
    assert [call.args[1].random_artists for call in repeat.call_args_list] == [
        ["one_artist"],
        ["two_artist"],
        ["three_artist"],
    ]


@pytest.mark.asyncio
async def test_a_snapshot_stream_rolls_with_the_profile_spelling(storage, tags_db):
    """ "▶️ Stream" on a `<ra>` snapshot hands the profile's spelling to every
    per-image re-roll — the same knob a fresh prompt and "🎨 New Artist" use, so
    a stream of one snapshot doesn't switch the artist's spelling mid-run."""
    from comfytelegram.handlers import _start_snapshot_stream

    seen: list[bool] = []

    def fake_reroll(positive, negative, artists, *_args, **kwargs):
        seen.append(kwargs["underscores"])
        return positive, negative, list(artists)

    context = _context(storage, tags_db, _profile(artist_tag_underscores=True))
    context.bot_data["active_streams"] = {}
    message = AsyncMock()
    message.message_thread_id = None

    async def fake_stream(_context, _chat_id, _message, next_images, pose_png=None):
        for _ in range(2):
            await next_images(MagicMock(), "Streaming")

    with (
        patch("comfytelegram.handlers._stream_images", new=AsyncMock(side_effect=fake_stream)),
        patch("comfytelegram.handlers.reroll_artist_tags", side_effect=fake_reroll),
        patch("comfytelegram.handlers.repeat", new=AsyncMock()),
    ):
        await _start_snapshot_stream(context, 1, message, _snapshot_params())
        await context.bot_data["active_streams"][1]

    assert seen and all(seen)


@pytest.mark.asyncio
async def test_a_snapshot_stream_reports_a_filter_that_stopped_matching(storage, tags_db):
    """The tag database refreshes on its own, so the post-count floor of a
    snapshot taken earlier can match nothing by the time "▶️ Stream" taps it.
    That's said out loud before the stream starts, rather than the loop ending
    it as an unexpected error."""
    from comfytelegram.handlers import _start_snapshot_stream

    context = _context(storage, tags_db)
    context.bot_data["active_streams"] = {}
    message = AsyncMock()
    message.message_thread_id = None
    params = _snapshot_params(raw_positive_prompt="a fox, <ra:0.8:danbooru:999999>")

    with (
        patch("comfytelegram.handlers._stream_images", new=AsyncMock()) as stream,
        patch("comfytelegram.handlers.repeat", new=AsyncMock()) as repeat,
    ):
        await _start_snapshot_stream(context, 1, message, params)

    stream.assert_not_called()
    repeat.assert_not_called()
    assert context.bot_data["active_streams"] == {}
    assert "999999" in message.reply_text.await_args.args[0]


def test_the_editor_prefill_follows_the_profile_spelling():
    """The bake that fills an editor field reads the same knob, so the artist
    the user edits is spelled the way this checkpoint is prompted with it —
    which is also the spelling that comes back on submission."""
    params = _snapshot_params(
        positive_prompt="a fox, manmosu_marimo", random_artists=["manmosu_marimo"]
    )

    assert _detail_prompt_prefill(params)["positive"] == "a fox, manmosu marimo"
    assert _detail_prompt_prefill(params, underscores=True)["positive"] == "a fox, manmosu_marimo"


@pytest.mark.asyncio
async def test_a_region_line_follows_the_profile_spelling(storage, tags_db):
    """A `/rp` region rolls through its own call to `roll_artist_tags`, so the
    profile's spelling has to be handed to that one too."""
    _, generate = await _run_generate_message(
        "2girls\n[left] red hair, <ra:0.8:e621:6500>\n[right] blue hair",
        storage,
        tags_db,
        _profile(artist_tag_underscores=True),
    )

    kwargs = generate.call_args.kwargs
    assert kwargs["random_artists"] == ["manmosu_marimo"]
    assert "manmosu_marimo" in kwargs["regions"][0].prompt


# --- baking the pick back into a prompt (what an editor gets prefilled) ---------


def test_baking_puts_the_artist_where_the_tag_was():
    assert (
        bake_artist_tags("1girl, <ra>, forest", "1girl, forest, wlop", ["wlop"])
        == "1girl, wlop, forest"
    )


def test_baking_keeps_the_weight_the_artist_was_drawn_at():
    assert (
        bake_artist_tags("1girl, <ra>, forest", "1girl, forest, (wlop:0.8)", ["wlop"])
        == "1girl, (wlop:0.8), forest"
    )


def test_baking_writes_a_parenthesised_name_the_bracket_way():
    assert (
        bake_artist_tags(
            "1girl, <ra>", "1girl, [tsukudani_(coke-buta):0.6]", ["tsukudani_(coke-buta)"]
        )
        == "1girl, [tsukudani (coke-buta):0.6]"
    )
    # An underscored profile's prompt bakes back the same way it was written.
    assert (
        bake_artist_tags(
            "1girl, <ra>",
            "1girl, [tsukudani_(coke-buta):0.6]",
            ["tsukudani_(coke-buta)"],
            underscores=True,
        )
        == "1girl, [tsukudani_(coke-buta):0.6]"
    )


def test_baking_takes_each_artist_from_the_prompt_it_was_drawn_into():
    """A `/rp` region's stored prompt starts with the whole global prompt, so
    the caller pairs a region line against the artists that leaves the global
    pick out — and the region's own artist is what comes back."""
    baked = bake_artist_tags("red hair, <ra>", "masterpiece, 2boys, wlop, red hair, fuf", ["fuf"])

    assert baked == "red hair, fuf"


def test_baking_refuses_to_pair_when_the_counts_disagree():
    """A `$name` or favorite can carry its own `<ra>`, and the raw text shows
    references unexpanded — so the tags the user can see no longer line up with
    the picks made. Positional pairing would then hand their visible tag
    somebody else's artist, so every tag just comes out."""
    baked = bake_artist_tags(
        "$alice, <ra>", "long hair, x_artist, a_artist", ["x_artist", "a_artist"]
    )

    assert baked == "$alice"


def test_baking_replaces_the_tags_in_order():
    assert (
        bake_artist_tags("a, <ra>, b, <ra>, c", "a, b, c, wlop, fuf", ["wlop", "fuf"])
        == "a, wlop, b, fuf, c"
    )


def test_baking_drops_a_tag_with_no_artist_behind_it():
    """An image generated before the tag existed, or a pick that never got
    recorded — better than handing the editor a literal `<ra>`."""
    assert bake_artist_tags("1girl, <ra>, forest", "1girl, forest", []) == "1girl, forest"


def test_baking_leaves_a_prompt_without_the_tag_alone():
    assert bake_artist_tags("1girl, wlop", "1girl, wlop", ["wlop"]) == "1girl, wlop"


# --- metadata round-trip --------------------------------------------------------


def test_the_pick_survives_the_params_round_trip():
    params = GenerationParams("ckpt", "1girl, wlop", "lowres", random_artists=["wlop"])

    restored = deserialize_generation_params(serialize_generation_params(params))

    assert restored.random_artists == ["wlop"]


def test_an_older_row_without_the_field_still_reads():
    data = serialize_generation_params(GenerationParams("ckpt", "1girl", "lowres"))
    del data["random_artists"]

    assert deserialize_generation_params(data).random_artists == []


@pytest.mark.asyncio
async def test_detail_prompt_drops_the_tag(storage):
    params = GenerationParams("ckpt", "1girl", "lowres")

    positive, negative = await _expand_detail_prompt_references(
        AsyncMock(), storage, 1, None, 7, params, "1girl, <ra>", None, [_profile()]
    )

    assert (positive, negative) == ("1girl", None)
