"""`<ra>` tags inside a prompt — a random artist from the local tag database
(`tags/db.py`, the same one `/tags`/`/tagcheck` read), for "somebody's style,
you pick" without naming somebody.

    <ra>                    one artist, full strength, the profile's dictionary
    <ra:0.8>                … at weight 0.8
    <ra:0.8:e621>           … drawn only from e621's artist tags
    <ra:0.8:e621:2000>      … among artists with at least 2000 posts
    <ra:::2000>             … strength/dictionary left at their defaults

`ra` is short for random artist; `<random_artist:…>` works too. Everything
after the name is optional, in order: strength, tag dictionary (`danbooru`,
`e621` or `both` — `d`/`e`/`all` are accepted as shorthands), minimum post
count. An empty slot keeps the default, so `<ra:::2000>` is "default strength,
default dictionary, at least 2000 posts".

Every `<ra>` in a prompt picks its own artist, and no artist is picked twice
for one generation — nor over one the prompt already names. `<ra>` on the
negative side pushes against an artist instead, deliberately not the one the
positive side got.

Strength is a *prompt weight*, not a LoRA strength: an artist tag is an
ordinary tag, so `0.8` renders as `(kurose makoto:0.8)`, ComfyUI's own weight
syntax. A name carrying parentheses of its own (`tsukudani (coke-buta)`) uses
the `[name:0.8]` spelling instead — parsed the same, and its brackets can't be
confused with the name's. `1.0` (the default) leaves the tag bare.

The tag database stores booru names with underscores, and the prompt gets them
with spaces (`haruyama_kazunari` -> `haruyama kazunari`), because that is the
text a checkpoint was trained on — the same rule a `/tags` copy follows. A
model profile's `artist_tag_underscores` opts a checkpoint out of that and keeps
the booru spelling. Either way `GenerationParams.random_artists` records the
stored name, so "🎨 New Artist" and the exclusion logic are unaffected by the
spelling that went into the prompt.

The default post-count floor is `DEFAULT_MIN_POSTS`. Below a few hundred posts
a booru artist tag is an account the checkpoint has barely seen, so the weight
lands on a token that means nothing to it; the floor is what makes a bare
`<ra>` usable. Which artists qualify is visible with `/tags` (category
"artist", post count on every line).

Read after `$name` expansion and `<lora:…>`, like `<ar:…>`, so a saved
character or favorite can carry one — and the pick is made *per generation*,
not per prompt, so a `/stream` gets a different artist each image. Where no
new sampling happens — post-processing, "✏️ Detail Prompt", "🎨 Paint
Regions" re-running an existing image — the tag is taken out of the text
(`strip_artist_tags`), on the global prompt *and* each region's, so a raw
`<ra>` never reaches a CLIPTextEncode.
Re-running a generation that already sampled an artist is `reroll_artist_tags`'s
job: it finds that pick in the already-resolved prompt, takes it out and draws
a replacement that is neither that artist nor any tag the prompt still carries
— what "🎨 New Artist" on a "Done" message taps.

Telegram-independent."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from comfytelegram.prompt_refs import UnknownReferenceError, tidy_commas
from comfytelegram.tags import TagDatabase, TagSource

_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)"

#: `<ra>`, `<ra:0.8>`, `<ra:0.8:e621>`, `<ra:0.8:e621:2000>`. The optional
#: group is everything after the name, split on `:` when parsing — `[^<>]*`
#: rather than three separate groups so an empty slot (`<ra:::2000>`) stays
#: an empty slot instead of failing the whole match. The `\s*` is what makes a
#: stray space (`<ra >`) still be the tag rather than text reaching CLIP.
#: `ar` is *not* in here: that's `aspect_refs.ASPECT_TAG_RE`.
ARTIST_TAG_RE = re.compile(
    r"<(?:ra|random_?artist)\s*(?::([^<>]*))?>",
    re.IGNORECASE,
)

#: How many `name:strength:dictionary:post_count` slots a tag may fill
#: (strength, dictionary, floor).
_MAX_SLOTS = 3

#: An artist tag's weight must be above `MIN_STRENGTH` and at most
#: `MAX_STRENGTH`: 0 would drop the artist the tag just asked for, and a weight
#: near it is one the checkpoint can't hear — `artist_tag_text`'s six decimals
#: would even turn something below a millionth into a literal `(name:0)`. Past
#: 2 the checkpoint stops drawing the person and starts drawing that artist's
#: most-repeated compositions.
MIN_STRENGTH = 0.01
MAX_STRENGTH = 2.0

#: The `post_count` floor for a tag that doesn't name one (see the module
#: docstring for why an unfiltered artist draw is unusable).
DEFAULT_MIN_POSTS = 1000

#: `both`/`all` mean "the caller's default, whatever the profile's
#: `tag_dictionary` says", same as leaving the slot out.
_SOURCE_ALIASES: dict[str, TagSource | None] = {
    "danbooru": TagSource.DANBOORU,
    "d": TagSource.DANBOORU,
    "e621": TagSource.E621,
    "e": TagSource.E621,
    "both": None,
    "all": None,
}


class InvalidArtistTagError(UnknownReferenceError):
    """An `<ra>` tag with a strength, dictionary or post count that can't be
    used. A subclass of `UnknownReferenceError` so every place that reports a
    bad `$name` back to the user reports this the same way."""


class NoArtistCandidatesError(UnknownReferenceError):
    """An `<ra>` tag whose filters leave the tag database with nothing to pick
    — a post-count floor above the busiest artist in that dictionary. Failing
    beats generating a prompt that quietly lost its artist."""


@dataclass(frozen=True)
class ArtistTag:
    """One parsed `<ra>` tag. Every field `None` means "the default": strength
    1.0, the caller's dictionary, `DEFAULT_MIN_POSTS`."""

    strength: float | None = None
    sources: tuple[TagSource, ...] | None = None
    min_posts: int | None = None


class ArtistTags(NamedTuple):
    """Every `<ra>` in one prompt, split by side: `positive` picks artists to
    draw like, `negative` artists to draw unlike. Both empty — the falsy case
    — means the prompt has no `<ra>` at all and a generation needs no roll."""

    positive: list[ArtistTag]
    negative: list[ArtistTag]

    def __bool__(self) -> bool:
        return bool(self.positive or self.negative)


def has_artist_tags(text: str | None) -> bool:
    return bool(text) and ARTIST_TAG_RE.search(text) is not None


def _parse_artist_tag(match: re.Match[str]) -> ArtistTag:
    """One `<ra>` match's slots, in order: strength, dictionary, post-count
    floor. Anything malformed raises with the tag itself in the message, since
    that's what the user has to go back and fix."""
    inner = match.group(1)
    if inner is None:
        return ArtistTag()
    slots = [slot.strip() for slot in inner.split(":")]
    if len(slots) > _MAX_SLOTS:
        raise InvalidArtistTagError(
            f"{match.group(0)} has too many parts — write it like "
            "<ra>, <ra:0.8>, <ra:0.8:e621> or <ra:0.8:e621:2000>."
        )

    strength: float | None = None
    if slots[0]:
        if not re.fullmatch(_NUMBER, slots[0]):
            raise InvalidArtistTagError(
                f"{match.group(0)} has no readable strength — write a number "
                "like <ra:0.8>, or leave it out for full strength."
            )
        strength = float(slots[0])
        if not MIN_STRENGTH < strength <= MAX_STRENGTH:
            raise InvalidArtistTagError(
                f"{match.group(0)} needs a strength above {MIN_STRENGTH:g} and at "
                f"most {MAX_STRENGTH:g} — leave the strength out to use the "
                "artist at full strength."
            )

    sources: tuple[TagSource, ...] | None = None
    if len(slots) > 1 and slots[1]:
        key = slots[1].casefold()
        if key not in _SOURCE_ALIASES:
            raise InvalidArtistTagError(
                f"{match.group(0)} names no tag dictionary — use danbooru, e621 or both."
            )
        source = _SOURCE_ALIASES[key]
        sources = (source,) if source is not None else None

    min_posts: int | None = None
    if len(slots) > 2 and slots[2]:
        if not slots[2].isdigit():
            raise InvalidArtistTagError(
                f"{match.group(0)} has no readable post count — write a whole "
                "number like <ra:0.8:e621:2000>."
            )
        min_posts = int(slots[2])

    return ArtistTag(strength=strength, sources=sources, min_posts=min_posts)


def extract_artist_tags(text: str) -> tuple[str, list[ArtistTag]]:
    """`text` with every `<ra>` tag removed (and the commas they leave behind
    tidied), plus the tags in order — the same shape `extract_lora_tags` and
    `extract_aspect_tag` have, so the caller handles all three the same way.
    Raises `InvalidArtistTagError` for a tag whose slots can't be used."""
    if "<" not in text:
        return text, []
    tags: list[ArtistTag] = []

    def _take(match: re.Match[str]) -> str:
        tags.append(_parse_artist_tag(match))
        return ""

    cleaned = ARTIST_TAG_RE.sub(_take, text)
    if not tags:
        return text, []
    return tidy_commas(cleaned), tags


def strip_artist_tags(text: str | None) -> str | None:
    """`text` without any `<ra>` tag, valid or not — for a prompt whose image
    has already been sampled, where a raw `<ra>` would only reach CLIP as
    text (see `aspect_refs.strip_aspect_tags`)."""
    if not has_artist_tags(text):
        return text
    return tidy_commas(ARTIST_TAG_RE.sub("", text)).strip()


def _format_strength(value: float) -> str:
    """A weight as ComfyUI reads one: `0.8`, never `8e-01` — `%g` switches to
    scientific notation for a small strength, which the weight syntax won't
    parse back."""
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def artist_prompt_name(name: str, underscores: bool = False) -> str:
    """An artist's tag-database name as prompt text. The database stores booru
    names with underscores (`haruyama_kazunari`), but a checkpoint is trained on
    space-separated text — the same reason `_tag_prompt_text` gives for a `/tags`
    copy and `analysis._format_tag` for WD14 output — so the underscores come
    out. `underscores=True` keeps them, for a checkpoint trained straight off tag
    strings that saw the name spelled that way (a model profile's
    `artist_tag_underscores`). It changes the spelling of about a third of the
    artists a bare `<ra>` can draw — the count moves with the tag database, so
    it's a real knob rather than a detail. Underscores inside a disambiguating
    parenthesis, `hammer_(sunset_beach)`, go the same way as the ones outside it
    — one rule, no special case. A hyphen, `tsukudani_(coke-buta)`, is not an
    underscore and stays put."""
    return name if underscores else name.replace("_", " ")


def artist_tag_text(name: str, strength: float | None, underscores: bool = False) -> str:
    """The artist as a prompt tag: `haruyama kazunari`, or
    `(haruyama kazunari:0.8)` at a weight. The bracket spelling is used for a
    name that carries parentheses itself, which the parenthesis spelling would
    nest and misread. `underscores` keeps the stored booru spelling (see
    `artist_prompt_name`)."""
    prompt_name = artist_prompt_name(name, underscores)
    if strength is None or strength == 1.0:
        return prompt_name
    weight = _format_strength(strength)
    if "(" in prompt_name or ")" in prompt_name:
        return f"[{prompt_name}:{weight}]"
    return f"({prompt_name}:{weight})"


#: The two emphasis spellings, matched only when one wraps the *whole* token —
#: the same two `handlers._strip_prompt_weight` uses (duplicated rather than
#: imported: `handlers` imports this module). Anchored like that so a name that
#: merely contains parentheses, `tsukudani_(coke-buta)`, keeps them. The weight
#: group is what `artist_tag_text` wrote, so a rolled artist can be read back
#: out of a finished prompt with its strength intact.
_PAREN_WEIGHT_RE = re.compile(r"^\(+(?P<name>.+?)(?::(?P<weight>[0-9]*\.?[0-9]+))?\)+$")
_BRACKET_WEIGHT_RE = re.compile(r"^\[+(?P<name>.+?)(?::(?P<weight>[0-9]*\.?[0-9]+))?\]+$")


def _split_token(token: str) -> tuple[str, float | None]:
    """One prompt token as the name `tags/db.py` would store it plus the weight
    wrapped around it: `(kurose_makoto:0.8)` is `("kurose_makoto", 0.8)`, a bare
    `wlop` is `("wlop", None)`."""
    weight: float | None = None
    for pattern in (_PAREN_WEIGHT_RE, _BRACKET_WEIGHT_RE):
        match = pattern.match(token)
        if match:
            token = match.group("name").strip()
            if match.group("weight"):
                weight = float(match.group("weight"))
            break
    return token.replace(" ", "_"), weight


def prompt_artist_names(text: str | None) -> set[str]:
    """Every tag in a comma-separated prompt, normalized the way
    `tags/db.py` stores names (spaces to underscores, an emphasis wrapper and
    a trailing weight removed) — so `<ra>` can be told from an artist the
    prompt already names and won't pick that one again. Only the shape matters
    here: it's compared against artist names, so the general tags that come
    back with them cost nothing. A hand-written wrapper around a name that has
    parentheses of its own is stripped the same way `/tagcheck` reads it, which
    drops the name's own closing bracket — the same known imprecision there,
    and it only ever makes an exclusion miss, never pick a wrong artist."""
    if not text:
        return set()
    return {name for part in text.split(",") if (name := _split_token(part.strip())[0])}


def drop_artist_names(
    text: str | None, names: Iterable[str]
) -> tuple[str, list[tuple[str, float | None]]]:
    """`text` with every token naming one of `names` taken out, plus what each
    removed token carried: `(name, strength)` — the strength the tag asked for,
    read back off the finished prompt, `None` when it was left at full. This is
    how "🎨 New Artist" gets the previous pick out of a stored prompt without
    re-running the whole reference/LoRA/profile pipeline that produced it."""
    wanted = {name for name in names if name}
    if not text:
        return "", []
    kept: list[str] = []
    dropped: list[tuple[str, float | None]] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        name, strength = _split_token(token)
        if name in wanted:
            dropped.append((name, strength))
        else:
            kept.append(token)
    return ", ".join(kept), dropped


def bake_artist_tags(
    raw: str, sampled: str, artists: Sequence[str], underscores: bool = False
) -> str:
    """`raw` — a prompt as the user typed it, `<ra>` still in it — with each tag
    replaced by the artist that run actually drew *in that tag's place*, at the
    weight it was drawn with. `sampled` is the prompt that went to CLIP for this
    image (`GenerationParams.positive_prompt`, or one region's
    `RegionSpec.prompt`), which is where the pick and its weight live: the
    artists it names out of `artists` go in in order, first tag to first
    artist, so a regional image puts each region's own artist in its own box.

    This is for handing a prompt to something the *user edits* — an
    inpaint_relay editor field — where `<ra>` is neither editable nor
    meaningful: the draw already happened, and who it drew is the answer that
    belongs there. A tag with no artist behind it (an image generated before
    this tag existed, or a pick that wasn't recorded) comes out instead of
    staying as literal text."""
    if not has_artist_tags(raw):
        return raw
    _, dropped = drop_artist_names(sampled, artists)
    # Positional pairing is only trustworthy when the tags in `raw` and the
    # picks in `sampled` are the same count. They differ when a `$name` or
    # favorite carries its own `<ra>` — the raw text shows references
    # unexpanded — and pairing by position then hands the user's visible tag
    # somebody else's artist. Rather than a wrong artist, every tag goes the
    # "no artist behind it" way out.
    if len(dropped) != len(list(ARTIST_TAG_RE.finditer(raw))):
        dropped = []
    picks = iter(artist_tag_text(name, strength, underscores) for name, strength in dropped)
    fragments: list[str] = []

    def _substitute(_match: re.Match[str]) -> str:
        fragment = next(picks, "")
        fragments.append(fragment)
        return fragment

    baked = ARTIST_TAG_RE.sub(_substitute, raw)
    return tidy_commas(baked) if "" in fragments else baked


def _reroll_specs(
    raw: str | None, count: int, dropped: Sequence[tuple[str, float | None]]
) -> list[ArtistTag]:
    """The tag specs to re-roll one side with. Normally these are the `<ra>`
    tags still sitting in the snapshot's raw prompt — the raw text keeps them,
    so the dictionary and post-count floor the user typed are reused exactly.
    Where they aren't there in the number of picks made (the tags came from a
    `$name` or favorite, which the raw text shows unexpanded), fall back to
    re-rolling at the strength each dropped artist was actually drawn at."""
    if raw:
        try:
            _, parsed = extract_artist_tags(raw)
        except InvalidArtistTagError:
            parsed = []
        if len(parsed) == count:
            return parsed
    return [ArtistTag(strength=strength) for _, strength in dropped]


def reroll_artist_tags(
    positive: str,
    negative: str,
    artists: Sequence[str],
    tags_db: TagDatabase,
    default_sources: Sequence[TagSource],
    *,
    raw_positive: str = "",
    raw_negative: str = "",
    underscores: bool = False,
) -> tuple[str, str, list[str]]:
    """The same prompts with every `<ra>` artist swapped for a fresh draw —
    "🎨 New Artist" on a finished generation, where the prompt text is already
    resolved and no `<ra>` tag is left in it. `artists` is what the previous
    roll recorded (`GenerationParams.random_artists`); which side each one
    belongs to comes from where it's still found, so a negative-side `<ra>`
    keeps pushing against a new artist rather than becoming a positive one.
    Nothing previously picked may come back, which is the whole point of the
    button. Same return shape as `roll_artist_tags` callers expect: the two
    prompts and the new names in pick order. A pick that isn't in either prompt
    — a `/rp` run records the artists it drew into *region* prompts in this same
    list — is left exactly where it is and carried back in the result, so the
    credit and the exclusion both survive a re-roll."""
    clean_positive, positive_dropped = drop_artist_names(positive, artists)
    clean_negative, negative_dropped = drop_artist_names(negative, artists)
    found = {name for name, _ in positive_dropped + negative_dropped}
    untouched = [name for name in artists if name not in found]
    positive_specs = _reroll_specs(raw_positive, len(positive_dropped), positive_dropped)
    negative_specs = _reroll_specs(raw_negative, len(negative_dropped), negative_dropped)
    if not positive_specs and not negative_specs:
        return clean_positive, clean_negative, untouched

    # Every previous pick is off the table, on both sides: the negative's
    # artist must not turn up as the new positive one.
    stale = set(artists)
    positive_fragment, positive_names = roll_artist_tags(
        positive_specs,
        tags_db,
        default_sources,
        exclude_names=prompt_artist_names(clean_positive) | stale,
        underscores=underscores,
    )
    negative_fragment, negative_names = roll_artist_tags(
        negative_specs,
        tags_db,
        default_sources,
        exclude_names=prompt_artist_names(clean_negative) | stale | set(positive_names),
        underscores=underscores,
    )
    return (
        ", ".join(part for part in (clean_positive, positive_fragment) if part),
        ", ".join(part for part in (clean_negative, negative_fragment) if part),
        positive_names + negative_names + untouched,
    )


def roll_artist_tags(
    tags: Sequence[ArtistTag],
    tags_db: TagDatabase,
    default_sources: Sequence[TagSource],
    *,
    exclude_names: Iterable[str] = (),
    underscores: bool = False,
) -> tuple[str, list[str]]:
    """A fresh pick for each tag: the prompt fragment to append, and the
    artists it names in pick order (what `GenerationParams.random_artists`
    records, so "which artist was that?" survives into the PNG metadata — the
    stored booru spelling, however the fragment renders it). `underscores`
    renders the fragment with the stored spelling instead of the spaced one
    (see `artist_prompt_name`).

    One draw per tag, each artist excluded from the next tag's draw, on top of
    `exclude_names` (see `prompt_artist_names`) — so `<ra>, <ra>` never names
    the same artist twice, and never one the prompt already has. Raises
    `NoArtistCandidatesError` when a tag's filters match nothing: the message
    says which filter to loosen."""
    if not tags:
        return "", []
    excluded = [name for name in exclude_names if name]
    fragment: list[str] = []
    picked: list[str] = []
    for tag in tags:
        sources = list(tag.sources or default_sources)
        min_posts = DEFAULT_MIN_POSTS if tag.min_posts is None else tag.min_posts
        candidates = tags_db.random_artists(sources, min_posts, 1, exclude=excluded)
        if not candidates:
            dictionaries = " / ".join(source.value for source in sources)
            raise NoArtistCandidatesError(
                f"No artist tags in {dictionaries} with at least {min_posts} posts"
                + (
                    ""
                    if tag.min_posts is not None
                    else f" (the default floor; {DEFAULT_MIN_POSTS} is what a bare <ra> uses)"
                )
                + " — lower the post count, like <ra:0.8:e621:200>."
            )
        artist = candidates[0]
        picked.append(artist.name)
        excluded.append(artist.name)
        fragment.append(artist_tag_text(artist.name, tag.strength, underscores))
    return ", ".join(fragment), picked


def default_tag_sources(profile_tag_dictionary: str | None) -> list[TagSource]:
    """Which dictionary an `<ra>` draws from when the tag doesn't name one:
    the checkpoint profile's `tag_dictionary`, or both when there's no profile
    or it leaves it unset — `_resolve_tag_sources`' rule for `/tags`, applied
    to a prompt tag."""
    if profile_tag_dictionary:
        return [TagSource(profile_tag_dictionary)]
    return [TagSource.DANBOORU, TagSource.E621]
