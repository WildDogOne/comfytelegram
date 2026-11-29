"""SQLite-backed persistent state: per-chat model selection, per-chat/
per-checkpoint profile-default overrides, the post-processing result
registry (which image a "🔍 Upscale" button refers to), saved
character designs (reusable prompt snippets the user can activate per
chat instead of retyping a subject description every time), the
per-message generation-snapshot registry that backs each "🔁 Generate
Again" button (keyed like `pending_result`, by an id embedded in that
specific message's callback_data, not by chat_id — so an older message's
button always repeats *its own* generation, not whatever the chat most
recently generated), the derived-prompt registry that backs each
"🎨 Generate" button under a "🏷️ Analyze Image" result (which specific analyzer
output — WD14 tags or Qwen-VL caption — that button should generate from),
and each user's saved favorites (`/fav`/`/favs` — tags, artist names, short
prompt phrases worth reusing; keyed per Telegram user, not per chat).

That last one used to live only in an in-memory dict (`state.py`, now
removed) with the reasoning "there's no point persisting raw image bytes
across a restart, the bot has no memory of the prompt_id that made them
anyway" — which missed the obvious fix: we don't need to persist the bytes
at all. Telegram already stores the file once it's been sent; the message
we get back carries a `file_id` that's valid indefinitely and can be
re-downloaded on demand via `bot.get_file()`. So what actually needs to
survive a restart is tiny — a `file_id` plus the generation params needed
to build the next stage's graph — and it fits the same sqlite file as
everything else here.

Deliberately "primitive": stdlib sqlite3, small tables, no migrations
framework, no ORM. Every mutating method wraps its statement(s) in
`with self._conn:` rather than a manual `.commit()` — sqlite3's connection
context manager commits on a clean exit and rolls back on an exception, so
a method that writes two tables (e.g. `delete_character` clearing the
active-character row too) can't leave the first write dangling uncommitted
if the second one raises.

`inpaint_redo` is the one deliberate exception to the "file_id, never raw
bytes" reasoning above: it backs "🔁 Redo (same mask)" on a hand-drawn-mask
result (`handlers.py`'s `HAND_REDO_CALLBACK_KIND`), which needs the exact
drawn mask back to re-run `post_process(kind="hand_drawn")` against a fresh
seed. Unlike a source/result image, that mask was never itself sent to
Telegram as a message — it only ever existed as raw bytes passed straight
into ComfyUI — so there's no `file_id` to point at in the first place, and
storing the (small, single-purpose grayscale PNG) bytes directly here is
the only option, not a shortcut around one that already existed.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from comfytelegram.civitai import CivitaiLoraInfo

logger = logging.getLogger(__name__)


def _loads_json_or(raw: str | None, default: Any, column: str) -> Any:
    """Parse a stored JSON blob, treating a corrupt cell as "no data"
    (`default`) instead of raising. One half-written row (e.g. after a
    hard kill on a bind mount) must not break every command that touches
    that chat/checkpoint forever — log what was dropped so it can be
    re-created, and let the caller fall back to its empty-value path."""
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Discarding corrupt JSON in %s: %.120r", column, raw)
        return default


#: How long a post-processing button stays valid before its row is pruned.
#: Generous on purpose — the whole point is surviving restarts and letting
#: people come back to an old result later, not a tight session window.
PENDING_RESULT_TTL_SECONDS = 30 * 24 * 60 * 60  # 30 days

#: `chat_image_format` values — see `get_image_format`/`set_image_format`.
#: "jpeg" (the default) is what `handlers._send_photo_or_document` uses to
#: keep the in-chat copy small; "png" opts a chat out of that recompression
#: entirely, for someone running a long multi-day session who'd rather pay
#: the bandwidth than risk any generational loss across a chain of
#: post-processing passes (see `handlers._fetch_source_image`).
IMAGE_FORMAT_JPEG = "jpeg"
IMAGE_FORMAT_PNG = "png"
DEFAULT_IMAGE_FORMAT = IMAGE_FORMAT_JPEG

#: Minimum time between prune sweeps of a given table. `_prune` runs on
#: every `store_pending_result`/`store_generation_snapshot` call (the hot
#: path — once per generated/post-processed image), so gating it to at most
#: once per interval avoids a full-table DELETE scan on every single write.
#: Harmless against the 30-day TTL above: a row lingers at most an hour past
#: its actual expiry before a sweep catches it.
PRUNE_INTERVAL_SECONDS = 60 * 60  # 1 hour

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_checkpoint (
    chat_id INTEGER PRIMARY KEY,
    checkpoint TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_image_format (
    chat_id INTEGER PRIMARY KEY,
    format TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_region_lora_auto (
    chat_id INTEGER PRIMARY KEY,
    auto INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_pose (
    chat_id INTEGER PRIMARY KEY,
    pose_png BLOB NOT NULL,
    pose_json TEXT,
    background_file_id TEXT,
    strength REAL
);

CREATE TABLE IF NOT EXISTS profile_override (
    chat_id INTEGER NOT NULL,
    checkpoint TEXT NOT NULL,
    overrides_json TEXT NOT NULL,
    PRIMARY KEY (chat_id, checkpoint)
);

CREATE TABLE IF NOT EXISTS lora_override (
    chat_id INTEGER NOT NULL,
    checkpoint TEXT NOT NULL,
    overrides_json TEXT NOT NULL,
    PRIMARY KEY (chat_id, checkpoint)
);

CREATE TABLE IF NOT EXISTS lora_strength_override (
    chat_id INTEGER NOT NULL,
    checkpoint TEXT NOT NULL,
    overrides_json TEXT NOT NULL,
    PRIMARY KEY (chat_id, checkpoint)
);

CREATE TABLE IF NOT EXISTS lora_civitai_cache (
    lora_name TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    found INTEGER NOT NULL,
    model_name TEXT,
    base_model TEXT,
    trained_words_json TEXT,
    civitai_url TEXT,
    fetched_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_result (
    result_id TEXT PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    file_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    base_params_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS character (
    chat_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    positive_prompt TEXT NOT NULL,
    negative_prompt TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    PRIMARY KEY (chat_id, name)
);

CREATE TABLE IF NOT EXISTS active_character (
    chat_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS generation_snapshot (
    snapshot_id TEXT PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    params_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS derived_prompt (
    prompt_id TEXT PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    checkpoint TEXT NOT NULL,
    prompt TEXT NOT NULL,
    negative_prompt TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS inpaint_job (
    token TEXT PRIMARY KEY,
    result_id TEXT NOT NULL,
    chat_id INTEGER NOT NULL,
    message_thread_id INTEGER,
    kind TEXT NOT NULL DEFAULT 'hand',
    editor_message_id INTEGER,
    background_file_id TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS inpaint_redo (
    result_id TEXT PRIMARY KEY,
    source_file_id TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    mask_png BLOB NOT NULL,
    created_at REAL NOT NULL,
    detail_prompt TEXT,
    detail_negative_prompt TEXT,
    detail_denoise REAL,
    tile_controlnet INTEGER,
    detailer_disable_lora INTEGER
);

CREATE TABLE IF NOT EXISTS kontext_redo (
    result_id TEXT PRIMARY KEY,
    source_file_id TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    instruction TEXT NOT NULL,
    created_at REAL NOT NULL,
    mask_png BLOB
);

CREATE TABLE IF NOT EXISTS favorite (
    user_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    text TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    PRIMARY KEY (user_id, name)
);
"""

#: How long an inpaint_job row can linger before the background poller (see
#: handlers.py's `poll_inpaint_jobs`) gives up on it — generous enough for
#: someone to actually draw a mask, but short enough that an abandoned
#: WebApp tab doesn't poll the relay forever. Independent of
#: PENDING_RESULT_TTL_SECONDS: that one guards re-downloadable Telegram
#: file_ids meant to last months, this one guards a single in-flight draw.
INPAINT_JOB_TTL_SECONDS = 30 * 60  # 30 minutes


class Storage:
    """Not async — sqlite3 is fast local disk I/O and every call here is a
    single small query, so it's called directly from async handlers the same
    way you'd call any other quick synchronous helper. One connection per
    process; `check_same_thread=False` is safe because python-telegram-bot
    runs all handlers on a single event loop thread."""

    def __init__(self, db_path: Path) -> None:
        """Open (creating if needed) the sqlite file at `db_path`, creating
        parent directories too, and apply `_SCHEMA`."""
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)  # already commits internally
        # `CREATE TABLE IF NOT EXISTS` is a no-op against a table that
        # already existed before a column was added to _SCHEMA — with no
        # migrations framework, a new column on an existing table needs its
        # own guarded ALTER TABLE instead.
        self._add_column_if_missing("derived_prompt", "negative_prompt", "TEXT NOT NULL DEFAULT ''")
        self._add_column_if_missing("pending_result", "noise_index", "INTEGER")
        self._add_column_if_missing("inpaint_job", "message_thread_id", "INTEGER")
        self._add_column_if_missing("inpaint_job", "kind", "TEXT NOT NULL DEFAULT 'hand'")
        self._add_column_if_missing("inpaint_job", "editor_message_id", "INTEGER")
        self._add_column_if_missing("inpaint_job", "background_file_id", "TEXT")
        self._add_column_if_missing("inpaint_redo", "detail_prompt", "TEXT")
        self._add_column_if_missing("inpaint_redo", "detail_negative_prompt", "TEXT")
        self._add_column_if_missing("inpaint_redo", "detail_denoise", "REAL")
        self._add_column_if_missing("inpaint_redo", "tile_controlnet", "INTEGER")
        self._add_column_if_missing("inpaint_redo", "detailer_disable_lora", "INTEGER")
        self._add_column_if_missing("chat_pose", "pose_json", "TEXT")
        self._add_column_if_missing("chat_pose", "background_file_id", "TEXT")
        self._add_column_if_missing("chat_pose", "strength", "REAL")
        self._add_column_if_missing("kontext_redo", "mask_png", "BLOB")
        #: Last `_prune()` sweep time per table — see PRUNE_INTERVAL_SECONDS.
        self._last_prune: dict[str, float] = {}

    def _add_column_if_missing(self, table: str, column: str, column_def: str) -> None:
        """Add `column` to `table` if it isn't there yet — `table`/`column`/
        `column_def` are always internal string literals (never user input),
        so building the ALTER TABLE statement by interpolation is safe."""
        existing = {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            with self._conn:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_def}")

    def get_checkpoint(self, chat_id: int) -> str | None:
        """The checkpoint filename this chat last selected via `/model`, or
        None if it's never picked one."""
        row = self._conn.execute(
            "SELECT checkpoint FROM chat_checkpoint WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return row[0] if row else None

    def set_checkpoint(self, chat_id: int, checkpoint: str) -> None:
        """Persist this chat's selected checkpoint, replacing any prior
        selection."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO chat_checkpoint (chat_id, checkpoint) VALUES (?, ?) "
                "ON CONFLICT(chat_id) DO UPDATE SET checkpoint = excluded.checkpoint",
                (chat_id, checkpoint),
            )

    def get_image_format(self, chat_id: int) -> str:
        """This chat's preferred in-chat display format — `IMAGE_FORMAT_JPEG`
        (`DEFAULT_IMAGE_FORMAT`) if it's never touched the `/settings`
        "🖼️ Display" toggle, `IMAGE_FORMAT_PNG` if it has."""
        row = self._conn.execute(
            "SELECT format FROM chat_image_format WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return row[0] if row else DEFAULT_IMAGE_FORMAT

    def set_image_format(self, chat_id: int, image_format: str) -> None:
        """Persist this chat's preferred in-chat display format, replacing
        any prior selection."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO chat_image_format (chat_id, format) VALUES (?, ?) "
                "ON CONFLICT(chat_id) DO UPDATE SET format = excluded.format",
                (chat_id, image_format),
            )

    def get_region_lora_auto(self, chat_id: int) -> bool:
        """Whether `/rp` regions' own LoRAs are applied straight after
        generating (the `/settings` "🎭 Region LoRAs: Automatic" toggle),
        rather than waiting for the image's "🎭 Region LoRAs" button so the
        mask can be checked first — the default."""
        row = self._conn.execute(
            "SELECT auto FROM chat_region_lora_auto WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return bool(row[0]) if row else False

    def set_region_lora_auto(self, chat_id: int, auto: bool) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO chat_region_lora_auto (chat_id, auto) VALUES (?, ?) "
                "ON CONFLICT(chat_id) DO UPDATE SET auto = excluded.auto",
                (chat_id, int(auto)),
            )

    def get_pose(self, chat_id: int) -> bytes | None:
        """This chat's active `/pose` skeleton PNG, or None. Per chat like
        the active character, and kept until replaced or cleared — the
        point of a pose is iterating on prompts against it."""
        row = self._conn.execute(
            "SELECT pose_png FROM chat_pose WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return bytes(row[0]) if row else None

    def set_pose(
        self,
        chat_id: int,
        pose_png: bytes,
        *,
        pose_json: str | None = None,
        background_file_id: str | None = None,
    ) -> None:
        """Make `pose_png` this chat's pose. `pose_json` is its keypoints
        (`pose.Pose.to_json`) when it was detected or drawn in the editor —
        what "✏️ Edit pose" reopens — and None for an uploaded skeleton
        image, which has no keypoints to edit. `background_file_id` is the
        Telegram file the pose was taken from, if any, shown behind the
        skeleton in the editor."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO chat_pose (chat_id, pose_png, pose_json, background_file_id) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(chat_id) DO UPDATE SET "
                "pose_png = excluded.pose_png, pose_json = excluded.pose_json, "
                "background_file_id = excluded.background_file_id",
                (chat_id, pose_png, pose_json, background_file_id),
            )

    def get_pose_source(self, chat_id: int) -> tuple[str | None, str | None]:
        """`(pose_json, background_file_id)` for this chat's pose (see
        `set_pose`), both None without a pose."""
        row = self._conn.execute(
            "SELECT pose_json, background_file_id FROM chat_pose WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return (row[0], row[1]) if row else (None, None)

    def get_pose_strength(self, chat_id: int) -> float | None:
        """The pose ControlNet strength this chat picked ("🦴 Pose
        strength…"), overriding the profile's `pose_controlnet_strength` —
        None for the profile's own. Lives on the pose row, so it outlasts a
        new pose (`set_pose` leaves it alone) and goes with `/pose off`."""
        row = self._conn.execute(
            "SELECT strength FROM chat_pose WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return row[0] if row else None

    def set_pose_strength(self, chat_id: int, strength: float | None) -> bool:
        """Set (or with None, reset) this chat's pose strength. False when
        the chat has no pose to set it on."""
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE chat_pose SET strength = ? WHERE chat_id = ?", (strength, chat_id)
            )
        return cursor.rowcount > 0

    def clear_pose(self, chat_id: int) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chat_pose WHERE chat_id = ?", (chat_id,))

    def get_override(self, chat_id: int, checkpoint: str) -> dict[str, Any]:
        """The stored `/settings` override fields for (chat_id, checkpoint),
        or `{}` if none are set."""
        row = self._conn.execute(
            "SELECT overrides_json FROM profile_override WHERE chat_id = ? AND checkpoint = ?",
            (chat_id, checkpoint),
        ).fetchone()
        return _loads_json_or(row[0] if row else None, {}, "profile_override.overrides_json")

    def _save_override(self, chat_id: int, checkpoint: str, fields: dict[str, Any]) -> None:
        """Replace the stored override row for (chat_id, checkpoint) with
        exactly `fields` (the caller has already merged in whatever should
        be kept — see `set_override_fields`/`clear_override_field`)."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO profile_override (chat_id, checkpoint, overrides_json) VALUES (?, ?, ?) "
                "ON CONFLICT(chat_id, checkpoint) DO UPDATE SET overrides_json = excluded.overrides_json",
                (chat_id, checkpoint, json.dumps(fields)),
            )

    def set_override_fields(
        self, chat_id: int, checkpoint: str, fields: dict[str, Any]
    ) -> dict[str, Any]:
        """Merge `fields` (already-validated ProfileDefaults-shaped values) into
        the existing override for (chat_id, checkpoint) and persist it. Returns
        the merged result."""
        current = self.get_override(chat_id, checkpoint)
        current.update(fields)
        self._save_override(chat_id, checkpoint, current)
        return current

    def clear_override(self, chat_id: int, checkpoint: str) -> None:
        """Remove every overridden field for (chat_id, checkpoint) — "reset all"."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM profile_override WHERE chat_id = ? AND checkpoint = ?",
                (chat_id, checkpoint),
            )

    def clear_override_field(self, chat_id: int, checkpoint: str, field: str) -> dict[str, Any]:
        """Remove a single field from the override, keeping the rest. Returns
        what's left (deletes the row entirely once it's empty)."""
        current = self.get_override(chat_id, checkpoint)
        if field not in current:
            return current
        del current[field]
        if current:
            self._save_override(chat_id, checkpoint, current)
        else:
            self.clear_override(chat_id, checkpoint)
        return current

    def get_lora_overrides(self, chat_id: int, checkpoint: str) -> dict[str, bool]:
        """This chat's `/lora` toggle state for (chat_id, checkpoint): a
        `{lora_name: enabled}` map covering only the LoRAs the user has
        explicitly flipped away from the shipped profile's own
        `default_enabled` — a name absent from this dict should keep
        whatever the profile says. `{}` if the chat has never touched
        `/lora` for this checkpoint."""
        row = self._conn.execute(
            "SELECT overrides_json FROM lora_override WHERE chat_id = ? AND checkpoint = ?",
            (chat_id, checkpoint),
        ).fetchone()
        return _loads_json_or(row[0] if row else None, {}, "lora_override.overrides_json")

    def set_lora_override(
        self, chat_id: int, checkpoint: str, lora_name: str, enabled: bool
    ) -> None:
        """Flip one LoRA's enabled state for (chat_id, checkpoint), keeping
        every other stored toggle as-is."""
        current = self.get_lora_overrides(chat_id, checkpoint)
        current[lora_name] = enabled
        with self._conn:
            self._conn.execute(
                "INSERT INTO lora_override (chat_id, checkpoint, overrides_json) VALUES (?, ?, ?) "
                "ON CONFLICT(chat_id, checkpoint) DO UPDATE SET overrides_json = excluded.overrides_json",
                (chat_id, checkpoint, json.dumps(current)),
            )

    def clear_lora_overrides(self, chat_id: int, checkpoint: str) -> None:
        """Remove every stored `/lora` toggle for (chat_id, checkpoint) —
        "reset all", reverting to each LoRA's own `default_enabled`."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM lora_override WHERE chat_id = ? AND checkpoint = ?",
                (chat_id, checkpoint),
            )

    def get_lora_strength_overrides(
        self, chat_id: int, checkpoint: str
    ) -> dict[str, dict[str, float]]:
        """This chat's `/lora` strength overrides for (chat_id, checkpoint):
        `{lora_name: {"strength_model": ..., "strength_clip": ...}}`, only
        listing whichever of the two fields have actually been overridden
        for a given LoRA — a LoRA absent here, or a field absent from its
        entry, keeps the profile's own configured value. Kept in its own
        table rather than folded into `lora_override`'s enabled-toggle
        dict, since the two are independent concerns edited from different
        screens (see `lora_menu.py`'s home list vs. its per-LoRA field
        screen)."""
        row = self._conn.execute(
            "SELECT overrides_json FROM lora_strength_override WHERE chat_id = ? AND checkpoint = ?",
            (chat_id, checkpoint),
        ).fetchone()
        return _loads_json_or(row[0] if row else None, {}, "lora_strength_override.overrides_json")

    def set_lora_strength_override(
        self, chat_id: int, checkpoint: str, lora_name: str, field: str, value: float
    ) -> None:
        """Set one strength field (`"strength_model"` or `"strength_clip"`)
        for one LoRA, keeping every other stored override (for this LoRA or
        any other) as-is."""
        current = self.get_lora_strength_overrides(chat_id, checkpoint)
        current.setdefault(lora_name, {})[field] = value
        with self._conn:
            self._conn.execute(
                "INSERT INTO lora_strength_override (chat_id, checkpoint, overrides_json) "
                "VALUES (?, ?, ?) ON CONFLICT(chat_id, checkpoint) DO UPDATE SET "
                "overrides_json = excluded.overrides_json",
                (chat_id, checkpoint, json.dumps(current)),
            )

    def clear_lora_strength_override(self, chat_id: int, checkpoint: str, lora_name: str) -> None:
        """Reset both strength fields for one LoRA back to the profile's
        own values, keeping every other LoRA's overrides as-is."""
        current = self.get_lora_strength_overrides(chat_id, checkpoint)
        if lora_name not in current:
            return
        del current[lora_name]
        with self._conn:
            if current:
                self._conn.execute(
                    "UPDATE lora_strength_override SET overrides_json = ? "
                    "WHERE chat_id = ? AND checkpoint = ?",
                    (json.dumps(current), chat_id, checkpoint),
                )
            else:
                self._conn.execute(
                    "DELETE FROM lora_strength_override WHERE chat_id = ? AND checkpoint = ?",
                    (chat_id, checkpoint),
                )

    def clear_lora_strength_overrides(self, chat_id: int, checkpoint: str) -> None:
        """Remove every stored `/lora` strength override for (chat_id,
        checkpoint) — "reset all"."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM lora_strength_override WHERE chat_id = ? AND checkpoint = ?",
                (chat_id, checkpoint),
            )

    def get_lora_civitai_cache(self, lora_name: str) -> dict[str, Any] | None:
        """The cached CivitAI lookup result for `lora_name` (see
        `civitai.py`, `lora_menu.py`'s "ℹ️ Info" button), or None if it's
        never been looked up. Cached forever, not TTL'd like
        `pending_result` — a LoRA file basically never changes once placed,
        and re-hashing a multi-hundred-MB file on every menu tap just to
        confirm that would defeat the point of caching; `lora_menu.py`'s
        "🔄 Refresh" action is the deliberate manual escape hatch for the
        rare case a same-named file actually was swapped out. `found=False`
        (no CivitAI match for this hash) is cached too, for the same
        reason — otherwise every tap on a LoRA CivitAI simply doesn't have
        would re-hash and re-query for an unchanged "not found" answer."""
        row = self._conn.execute(
            "SELECT sha256, found, model_name, base_model, trained_words_json, civitai_url "
            "FROM lora_civitai_cache WHERE lora_name = ?",
            (lora_name,),
        ).fetchone()
        if row is None:
            return None
        sha256, found, model_name, base_model, trained_words_json, civitai_url = row
        return {
            "sha256": sha256,
            "found": bool(found),
            "model_name": model_name,
            "base_model": base_model,
            "trained_words": _loads_json_or(
                trained_words_json, [], "lora_civitai_cache.trained_words_json"
            ),
            "civitai_url": civitai_url,
        }

    def set_lora_civitai_cache(
        self, lora_name: str, sha256: str, info: CivitaiLoraInfo | None
    ) -> None:
        """Cache a CivitAI lookup result for `lora_name` — `info=None`
        records "hashed, but CivitAI has no match" (see
        `get_lora_civitai_cache`), not "not looked up yet"."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO lora_civitai_cache "
                "(lora_name, sha256, found, model_name, base_model, trained_words_json, "
                "civitai_url, fetched_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(lora_name) DO UPDATE SET "
                "sha256=excluded.sha256, found=excluded.found, model_name=excluded.model_name, "
                "base_model=excluded.base_model, trained_words_json=excluded.trained_words_json, "
                "civitai_url=excluded.civitai_url, fetched_at=excluded.fetched_at",
                (
                    lora_name,
                    sha256,
                    info is not None,
                    info.model_name if info else None,
                    info.base_model if info else None,
                    json.dumps(info.trained_words) if info else None,
                    info.civitai_url if info else None,
                    time.time(),
                ),
            )

    def store_pending_result(
        self,
        result_id: str,
        chat_id: int,
        file_id: str,
        filename: str,
        base_params: dict[str, Any],
        noise_index: int | None = None,
    ) -> None:
        """Record what a post-processing/regenerate button (result_id) refers
        to: the Telegram file_id to re-download the source image from, and
        the full resolved generation params (already a plain dict — see
        handlers.py's (de)serialization helpers) needed to build the next
        graph, whether that's an upscale/face-detail pass or a fresh
        "🔁 Regenerate" run. `noise_index` is `GeneratedImage.noise_index`
        — which draw of its seed's noise a txt2img image is, None for
        anything else (and for rows from before it was recorded)."""
        self._prune("pending_result")
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO pending_result "
                "(result_id, chat_id, file_id, filename, base_params_json, created_at, "
                "noise_index) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    result_id,
                    chat_id,
                    file_id,
                    filename,
                    json.dumps(base_params),
                    time.time(),
                    noise_index,
                ),
            )

    def get_pending_result(self, result_id: str) -> dict[str, Any] | None:
        """The row `store_pending_result` wrote for `result_id`, or None if
        it doesn't exist (never stored, or pruned past its TTL)."""
        row = self._conn.execute(
            "SELECT chat_id, file_id, filename, base_params_json, noise_index "
            "FROM pending_result WHERE result_id = ?",
            (result_id,),
        ).fetchone()
        if row is None:
            return None
        chat_id, file_id, filename, base_params_json, noise_index = row
        base_params = _loads_json_or(base_params_json, None, "pending_result.base_params_json")
        if base_params is None:
            # corrupt blob — better a "that button is too old" than a
            # post-process run off half a parameter set
            return None
        return {
            "chat_id": chat_id,
            "file_id": file_id,
            "filename": filename,
            "base_params": base_params,
            "noise_index": noise_index,
        }

    def _prune(self, table: str, ttl_seconds: float = PENDING_RESULT_TTL_SECONDS) -> None:
        """Delete rows older than `ttl_seconds` from `table` — both
        `pending_result` and `generation_snapshot` are TTL-pruned key→blob
        tables with an identical `created_at` column, so this one method
        backs both. Gated to at most once per PRUNE_INTERVAL_SECONDS per
        table (see its docstring)."""
        now = time.time()
        if now - self._last_prune.get(table, 0.0) < PRUNE_INTERVAL_SECONDS:
            return
        self._last_prune[table] = now
        cutoff = now - ttl_seconds
        with self._conn:
            self._conn.execute(f"DELETE FROM {table} WHERE created_at < ?", (cutoff,))

    def save_character(
        self, chat_id: int, name: str, positive_prompt: str, negative_prompt: str = ""
    ) -> None:
        """Create or overwrite a saved character design for this chat."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO character (chat_id, name, positive_prompt, negative_prompt, created_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(chat_id, name) DO UPDATE SET "
                "positive_prompt = excluded.positive_prompt, negative_prompt = excluded.negative_prompt",
                (chat_id, name, positive_prompt, negative_prompt, time.time()),
            )

    def get_character(self, chat_id: int, name: str) -> dict[str, Any] | None:
        """One saved character for this chat by name, or None if it doesn't
        exist."""
        row = self._conn.execute(
            "SELECT positive_prompt, negative_prompt FROM character WHERE chat_id = ? AND name = ?",
            (chat_id, name),
        ).fetchone()
        if row is None:
            return None
        return {"name": name, "positive_prompt": row[0], "negative_prompt": row[1]}

    def list_characters(self, chat_id: int) -> list[dict[str, Any]]:
        """Every saved character for this chat, alphabetical
        (case-insensitive) by name."""
        rows = self._conn.execute(
            "SELECT name, positive_prompt, negative_prompt FROM character "
            "WHERE chat_id = ? ORDER BY name COLLATE NOCASE",
            (chat_id,),
        ).fetchall()
        return [
            {"name": name, "positive_prompt": positive, "negative_prompt": negative}
            for name, positive, negative in rows
        ]

    def rename_character(self, chat_id: int, old_name: str, new_name: str) -> None:
        """Rename a saved character, keeping its prompt and created_at, and
        updating this chat's active-character pointer too if it was active
        under `old_name`. Callers are responsible for checking `old_name`
        exists and `new_name` isn't already taken — see
        `handlers._consume_awaiting_character_rename`."""
        with self._conn:
            self._conn.execute(
                "UPDATE character SET name = ? WHERE chat_id = ? AND name = ?",
                (new_name, chat_id, old_name),
            )
            if self.get_active_character_name(chat_id) == old_name:
                self._conn.execute(
                    "UPDATE active_character SET name = ? WHERE chat_id = ?", (new_name, chat_id)
                )

    def delete_character(self, chat_id: int, name: str) -> None:
        """Delete a saved character. If it was this chat's active
        character, clears that activation too (rather than leaving it
        pointing at a name that no longer exists)."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM character WHERE chat_id = ? AND name = ?", (chat_id, name)
            )
            active = self.get_active_character_name(chat_id)
            if active == name:
                self.clear_active_character(chat_id)

    def get_active_character_name(self, chat_id: int) -> str | None:
        """The name of this chat's currently-active character, or None if
        none is active."""
        row = self._conn.execute(
            "SELECT name FROM active_character WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return row[0] if row else None

    def set_active_character(self, chat_id: int, name: str) -> None:
        """Mark `name` as this chat's active character, replacing whichever
        one (if any) was active before."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO active_character (chat_id, name) VALUES (?, ?) "
                "ON CONFLICT(chat_id) DO UPDATE SET name = excluded.name",
                (chat_id, name),
            )

    def clear_active_character(self, chat_id: int) -> None:
        """Deactivate this chat's active character, if any."""
        with self._conn:
            self._conn.execute("DELETE FROM active_character WHERE chat_id = ?", (chat_id,))

    def store_generation_snapshot(
        self, snapshot_id: str, chat_id: int, params: dict[str, Any]
    ) -> None:
        """Record the resolved generation params (same shape as
        `pending_result.base_params_json` — see handlers.py's serialize
        helper) that one message's own "🔁 Generate Again" button should
        repeat, keyed by an id embedded in that button's callback_data —
        the same per-result-id pattern `pending_result` uses, so an older
        message's button can't be shadowed by a newer generation in the
        same chat."""
        self._prune("generation_snapshot")
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO generation_snapshot (snapshot_id, chat_id, params_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (snapshot_id, chat_id, json.dumps(params), time.time()),
            )

    def get_generation_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        """The row `store_generation_snapshot` wrote for `snapshot_id`, or
        None if it doesn't exist (never stored, or pruned past its TTL)."""
        row = self._conn.execute(
            "SELECT chat_id, params_json FROM generation_snapshot WHERE snapshot_id = ?",
            (snapshot_id,),
        ).fetchone()
        if row is None:
            return None
        chat_id, params_json = row
        params = _loads_json_or(params_json, None, "generation_snapshot.params_json")
        if params is None:
            # corrupt blob — the "🔁 Generate Again" button reads as expired
            return None
        return {"chat_id": chat_id, "params": params}

    def store_derived_prompt(
        self,
        prompt_id: str,
        chat_id: int,
        checkpoint: str,
        prompt: str,
        negative_prompt: str = "",
    ) -> None:
        """Record one analyzer's output from the "🏷️ Analyze Image" button (WD14
        tags or a Qwen-VL caption) so its own "🎨 Generate" button can start
        a fresh generation from exactly that prompt later, keyed by an id
        embedded in that button's callback_data — same per-message pattern
        as `pending_result`/`generation_snapshot`. `negative_prompt` is only
        ever non-empty for a Qwen-VL caption's suggested negative (WD14 tags
        have no such concept) — see `analysis.analyze_caption`."""
        self._prune("derived_prompt")
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO derived_prompt "
                "(prompt_id, chat_id, checkpoint, prompt, negative_prompt, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (prompt_id, chat_id, checkpoint, prompt, negative_prompt, time.time()),
            )

    def get_derived_prompt(self, prompt_id: str) -> dict[str, Any] | None:
        """The row `store_derived_prompt` wrote for `prompt_id`, or None if
        it doesn't exist (never stored, or pruned past its TTL)."""
        row = self._conn.execute(
            "SELECT chat_id, checkpoint, prompt, negative_prompt FROM derived_prompt "
            "WHERE prompt_id = ?",
            (prompt_id,),
        ).fetchone()
        if row is None:
            return None
        chat_id, checkpoint, prompt, negative_prompt = row
        return {
            "chat_id": chat_id,
            "checkpoint": checkpoint,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
        }

    def store_inpaint_job(
        self,
        token: str,
        result_id: str,
        chat_id: int,
        message_thread_id: int | None = None,
        kind: str = "hand",
        editor_message_id: int | None = None,
        background_file_id: str | None = None,
    ) -> None:
        """Record that `token` (an inpaint_relay job id — see
        `handlers.py`'s `hand_draw_callback`) is waiting on a freehand mask
        drawing for `result_id`'s source image. Sqlite-backed rather than an
        in-memory dict so a bot restart doesn't strand a job the relay still
        has pending — `poll_inpaint_jobs` reloads outstanding tokens from
        here on every tick. `message_thread_id` is the forum topic (if any)
        the "🖌️ Draw Mask"/"🩹 Fix Artifact" tap happened in — the poller has
        no `Message` to reply to (it isn't handling an update), so this is
        what lets it still send the eventual result into the right topic
        instead of the chat's General one; see `handlers.py`'s
        `_process_one_inpaint_job`. `kind` is what the drawn mask is for —
        the relay itself is generic and doesn't care, but the poller needs
        it once the mask comes back to pick the follow-up: "hand"/"fix"/
        "detail" (→ `post_process(kind="hand_drawn")`/`kind="fix_drawn")`
        and the matching status label/redo button), "regions"/"kontext"
        (`PAINT_REGIONS_JOB_KIND`/`KONTEXT_JOB_KIND` in `handlers.py`) and
        "pose" (`POSE_JOB_KIND`, `/pose`'s skeleton editor). Defaults to
        "hand" so a row written before this field existed still resolves
        to its original behavior. `editor_message_id` is the "Draw over the area…" message
        carrying the "🎨 Open mask editor" button, which the poller deletes
        once the mask comes back (None for rows written before this field
        existed — nothing to delete then). `background_file_id` is only for
        a "pose" job (`/pose`'s editor, which has no `result_id` — it's
        stored as ""): the Telegram file shown behind the skeleton, kept
        with the chat's pose once it's submitted so a later "✏️ Edit pose"
        shows it again."""
        self._prune_inpaint_jobs()
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO inpaint_job "
                "(token, result_id, chat_id, message_thread_id, kind, editor_message_id, "
                "background_file_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    token,
                    result_id,
                    chat_id,
                    message_thread_id,
                    kind,
                    editor_message_id,
                    background_file_id,
                    time.time(),
                ),
            )

    def list_inpaint_jobs(self) -> list[dict[str, Any]]:
        """Every outstanding inpaint job token, for `poll_inpaint_jobs` to
        check against the relay each tick."""
        self._prune_inpaint_jobs()
        rows = self._conn.execute(
            "SELECT token, result_id, chat_id, message_thread_id, kind, editor_message_id, "
            "background_file_id FROM inpaint_job"
        ).fetchall()
        return [
            {
                "token": token,
                "result_id": result_id,
                "chat_id": chat_id,
                "message_thread_id": message_thread_id,
                "kind": kind,
                "editor_message_id": editor_message_id,
                "background_file_id": background_file_id,
            }
            for (
                token,
                result_id,
                chat_id,
                message_thread_id,
                kind,
                editor_message_id,
                background_file_id,
            ) in rows
        ]

    def delete_inpaint_job(self, token: str) -> None:
        """Drop a job's tracking row — called once `poll_inpaint_jobs` has
        either processed its finished mask or given up on it, mirroring the
        matching cleanup call it makes against the relay itself."""
        with self._conn:
            self._conn.execute("DELETE FROM inpaint_job WHERE token = ?", (token,))

    def _prune_inpaint_jobs(self) -> None:
        """Drop rows older than `INPAINT_JOB_TTL_SECONDS` — an abandoned
        WebApp tab (or a relay that lost the job, e.g. a restart) shouldn't
        get polled forever. Unlike `_prune`, always runs (no
        PRUNE_INTERVAL_SECONDS gate): this table is small and low-traffic
        (one row per in-flight mask draw), not a hot per-image write path."""
        cutoff = time.time() - INPAINT_JOB_TTL_SECONDS
        with self._conn:
            self._conn.execute("DELETE FROM inpaint_job WHERE created_at < ?", (cutoff,))

    def store_inpaint_redo(
        self,
        result_id: str,
        source_file_id: str,
        source_filename: str,
        mask_png: bytes,
        detail_prompt: str | None = None,
        detail_negative_prompt: str | None = None,
        detail_denoise: float | None = None,
        tile_controlnet: bool | None = None,
        detailer_disable_lora: bool | None = None,
    ) -> None:
        """Record what "🔁 Redo (same mask)" (`handlers.py`'s
        `HAND_REDO_CALLBACK_KIND`/`FIX_REDO_CALLBACK_KIND`/
        `DETAIL_REDO_CALLBACK_KIND`) needs to re-run a drawn-mask refinement
        against a fresh seed: the pre-refinement source image's Telegram
        `file_id` (re-downloadable, same as `pending_result`) and the drawn
        mask's raw PNG bytes — see this module's docstring for why that
        specific blob, unlike everything else in here, has no `file_id` of
        its own to point at instead. `detail_prompt`/`detail_negative_prompt`/
        `detail_denoise`/`tile_controlnet` are "✏️ Detail Prompt"'s one-shot
        overrides — unlike the old per-image `pending_result.detail_prompt`
        this replaced, they're never saved anywhere *except* here, keyed to
        the exact mask they were submitted alongside, since a redo is the
        only thing that should ever reuse them (a fresh "✏️ Detail Prompt"/
        "🖌️ Draw Mask"/"🩹 Fix Artifact" tap always starts from nothing);
        `None` for the "🖌️ Draw Mask"/"🩹 Fix Artifact" flows, which never
        collect any of the four at all — `tile_controlnet` included, since
        those two never show the WebApp's checkbox either. `detailer_disable_lora`
        is the WebApp's "Disable LoRAs for this detailer pass" checkbox —
        unlike `tile_controlnet`, this one can be non-`None` for "🖌️ Draw
        Mask" too (it isn't scoped to "✏️ Detail Prompt" the way tile
        ControlNet is — see `generation.post_process`'s
        `detailer_disable_lora_override`), still always `None` for "🩹 Fix
        Artifact" (no checkbox there either). Keyed by the
        *same* `result_id` as the `pending_result` row for the refined image
        this mask produced — `postprocess_callback` looks both up together,
        and either expiring invalidates the redo button the same way.
        `_prune`'s default TTL (`PENDING_RESULT_TTL_SECONDS`) keeps them in
        sync in practice."""
        self._prune("inpaint_redo")
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO inpaint_redo "
                "(result_id, source_file_id, source_filename, mask_png, created_at, "
                "detail_prompt, detail_negative_prompt, detail_denoise, tile_controlnet, "
                "detailer_disable_lora) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    result_id,
                    source_file_id,
                    source_filename,
                    mask_png,
                    time.time(),
                    detail_prompt,
                    detail_negative_prompt,
                    detail_denoise,
                    tile_controlnet,
                    detailer_disable_lora,
                ),
            )

    def get_inpaint_redo(self, result_id: str) -> dict[str, Any] | None:
        """The row `store_inpaint_redo` wrote for `result_id`, or None if it
        doesn't exist (never stored — not every result has a redoable
        mask — or pruned past its TTL)."""
        row = self._conn.execute(
            "SELECT source_file_id, source_filename, mask_png, detail_prompt, "
            "detail_negative_prompt, detail_denoise, tile_controlnet, detailer_disable_lora "
            "FROM inpaint_redo WHERE result_id = ?",
            (result_id,),
        ).fetchone()
        if row is None:
            return None
        (
            source_file_id,
            source_filename,
            mask_png,
            detail_prompt,
            detail_negative_prompt,
            detail_denoise,
            tile_controlnet,
            detailer_disable_lora,
        ) = row
        return {
            "source_file_id": source_file_id,
            "source_filename": source_filename,
            "mask_png": bytes(mask_png),
            "detail_prompt": detail_prompt,
            "detail_negative_prompt": detail_negative_prompt,
            "detail_denoise": detail_denoise,
            "tile_controlnet": None if tile_controlnet is None else bool(tile_controlnet),
            "detailer_disable_lora": (
                None if detailer_disable_lora is None else bool(detailer_disable_lora)
            ),
        }

    def store_kontext_redo(
        self,
        result_id: str,
        source_file_id: str,
        source_filename: str,
        instruction: str,
        mask_png: bytes | None = None,
    ) -> None:
        """Record what "🔁 Redo Kontext" (`handlers.py`'s
        `KONTEXT_REDO_CALLBACK_KIND`) needs to re-run a Kontext edit for a
        fresh seed: the *pre-edit* source image (redoing against the edited
        result would compound the edit instead of retrying it) and the
        instruction. `mask_png` is the painted region a "🎨 Paint a region"
        edit drew (`generation.kontext_edit`'s crop-and-stitch mask), kept so
        "🔁 Same prompt" and "✏️ New prompt" replay the same region without
        redrawing it — None for a whole-image edit. Keyed by the edited
        result's `result_id`, same as `inpaint_redo`, and TTL'd the same way
        so the two expire together."""
        self._prune("kontext_redo")
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO kontext_redo "
                "(result_id, source_file_id, source_filename, instruction, mask_png, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (result_id, source_file_id, source_filename, instruction, mask_png, time.time()),
            )

    def get_kontext_redo(self, result_id: str) -> dict[str, Any] | None:
        """The row `store_kontext_redo` wrote for `result_id`, or None."""
        row = self._conn.execute(
            "SELECT source_file_id, source_filename, instruction, mask_png FROM kontext_redo "
            "WHERE result_id = ?",
            (result_id,),
        ).fetchone()
        if row is None:
            return None
        source_file_id, source_filename, instruction, mask_png = row
        return {
            "source_file_id": source_file_id,
            "source_filename": source_filename,
            "instruction": instruction,
            "mask_png": bytes(mask_png) if mask_png is not None else None,
        }

    def save_favorite(
        self, user_id: int, name: str, category: str, text: str, note: str = ""
    ) -> None:
        """Create or overwrite one of this user's saved favorites. Keyed by
        Telegram user, not chat — favorites are personal and follow the user
        into every chat/topic, unlike characters. Overwriting keeps
        `created_at`, same as `save_character`."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO favorite (user_id, name, category, text, note, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(user_id, name) DO UPDATE SET "
                "category = excluded.category, text = excluded.text, note = excluded.note",
                (user_id, name, category, text, note, time.time()),
            )

    def get_favorite(self, user_id: int, name: str) -> dict[str, Any] | None:
        """One of this user's favorites by name, or None if it doesn't
        exist."""
        row = self._conn.execute(
            "SELECT category, text, note FROM favorite WHERE user_id = ? AND name = ?",
            (user_id, name),
        ).fetchone()
        if row is None:
            return None
        return {"name": name, "category": row[0], "text": row[1], "note": row[2]}

    def list_favorites(self, user_id: int, category: str | None = None) -> list[dict[str, Any]]:
        """This user's favorites, optionally limited to one category,
        alphabetical (case-insensitive) by name."""
        query = "SELECT name, category, text, note FROM favorite WHERE user_id = ?"
        args: tuple[Any, ...] = (user_id,)
        if category is not None:
            query += " AND category = ?"
            args += (category,)
        rows = self._conn.execute(query + " ORDER BY name COLLATE NOCASE", args).fetchall()
        return [
            {"name": name, "category": cat, "text": text, "note": note}
            for name, cat, text, note in rows
        ]

    def list_favorite_categories(self, user_id: int) -> list[tuple[str, int]]:
        """`(category, count)` for every category this user has at least one
        favorite in, alphabetical."""
        rows = self._conn.execute(
            "SELECT category, COUNT(*) FROM favorite WHERE user_id = ? "
            "GROUP BY category ORDER BY category COLLATE NOCASE",
            (user_id,),
        ).fetchall()
        return [(category, count) for category, count in rows]

    def update_favorite(
        self,
        user_id: int,
        name: str,
        *,
        category: str | None = None,
        text: str | None = None,
        note: str | None = None,
    ) -> None:
        """Change any of an existing favorite's category/text/note, leaving
        fields passed as None untouched."""
        with self._conn:
            self._conn.execute(
                "UPDATE favorite SET category = COALESCE(?, category), "
                "text = COALESCE(?, text), note = COALESCE(?, note) "
                "WHERE user_id = ? AND name = ?",
                (category, text, note, user_id, name),
            )

    def rename_favorite(self, user_id: int, old_name: str, new_name: str) -> bool:
        """Rename one of this user's favorites, keeping everything else.
        Returns False (changing nothing) if `new_name` is already taken or
        no favorite named `old_name` exists."""
        if self.get_favorite(user_id, new_name) is not None:
            return False
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE favorite SET name = ? WHERE user_id = ? AND name = ?",
                (new_name, user_id, old_name),
            )
        return cursor.rowcount > 0

    def delete_favorite(self, user_id: int, name: str) -> bool:
        """Delete one of this user's favorites. Returns whether a row was
        actually deleted."""
        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM favorite WHERE user_id = ? AND name = ?", (user_id, name)
            )
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close the underlying sqlite connection."""
        self._conn.close()
