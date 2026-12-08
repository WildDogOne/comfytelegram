"""Bot process entrypoint: wires settings, the ComfyUI client, and Telegram
handlers together, then runs polling."""

from __future__ import annotations

import asyncio
import logging

from telegram import BotCommand, Update
from telegram.error import NetworkError, TimedOut
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    Defaults,
    MessageHandler,
    TypeHandler,
    filters,
)
from telegram.request import HTTPXRequest

from comfytelegram.comfy_client import ComfyClient
from comfytelegram.fav_menu import FAV_CALLBACK_PREFIX, fav_callback, fav_command, favs_command
from comfytelegram.handlers import (
    AGAIN_ARTIST_CALLBACK_PREFIX,
    AGAIN_CALLBACK_PREFIX,
    AGAIN_STREAM_CALLBACK_PREFIX,
    CHARACTER_CALLBACK_PREFIX,
    GENERATE_FROM_PROMPT_CALLBACK_PREFIX,
    HAND_POINT_CALLBACK_PREFIX,
    HAND_POINT_DENSITY_CALLBACK_PREFIX,
    KONTEXT_CANCEL_CALLBACK_DATA,
    LORA_SWITCH_TOGGLE_CALLBACK_PREFIX,
    MODEL_CALLBACK_PREFIX,
    POSE_CALLBACK_PREFIX,
    POSE_STRENGTH_CALLBACK_PREFIX,
    POSTPROCESS_CALLBACK_PREFIX,
    REDO_TWEAK_CALLBACK_PREFIX,
    REGION_LORA_CALLBACK_PREFIX,
    RP_CANCEL_CALLBACK_DATA,
    STREAM_CANCEL_CALLBACK_DATA,
    SWITCH_MODEL_PICK_CALLBACK_PREFIX,
    again_callback,
    character_callback,
    character_command,
    characters_command,
    document_message,
    generate_from_prompt_callback,
    generate_message,
    hand_point_callback,
    hand_point_density_callback,
    help_command,
    kontext_cancel_callback,
    model_callback,
    model_command,
    photo_message,
    poll_inpaint_jobs,
    pose_callback,
    pose_command,
    pose_strength_callback,
    postprocess_callback,
    redo_tweak_callback,
    region_lora_callback,
    reload_command,
    reroll_artist_callback,
    rp_cancel_callback,
    rp_command,
    start,
    sticker_message,
    stop_command,
    stream_cancel_callback,
    stream_command,
    stream_from_snapshot_callback,
    switch_loras_callback,
    switch_model_pick_callback,
    tagcheck_command,
    tags_command,
)
from comfytelegram.lora_discovery import backfill_trigger_words, discover_new_loras
from comfytelegram.lora_menu import LORA_CALLBACK_PREFIX, lora_callback, lora_command
from comfytelegram.message_text import TEXT_CONTENT, message_text
from comfytelegram.profiles import load_profiles
from comfytelegram.progress import DRAFT_BOARDS_KEY, DraftBoards
from comfytelegram.settings import Settings, load_settings
from comfytelegram.settings_menu import (
    SETTINGS_CALLBACK_PREFIX,
    settings_callback,
    settings_command,
)
from comfytelegram.storage import Storage
from comfytelegram.tags import TagDatabase, refresh_if_stale

logger = logging.getLogger(__name__)

#: Every `/command` the bot answers, as (name, callback, menu description).
#: Single source of truth: `build_application` registers a `CommandHandler`
#: per entry, `_UNHANDLED_FILTER` below is built from the same names, and
#: `_post_init` pushes the descriptions to Telegram's own "/" command menu
#: (`Bot.set_my_commands` — the same registry BotFather's `/setcommands`
#: edits, settable directly instead) — so adding a command here can't leave
#: any of the three disagreeing about what's known.
_COMMANDS = (
    ("start", start, "Show the welcome message and command keyboard"),
    ("help", help_command, "Show the command list"),
    ("model", model_command, "Pick a checkpoint"),
    ("settings", settings_command, "View or change generation defaults for this model"),
    ("lora", lora_command, "Toggle which of this model's LoRAs are applied"),
    ("reload", reload_command, "Reload model_profiles/*.json and check for new LoRAs"),
    ("character", character_command, "Save or delete a reusable character design"),
    ("characters", characters_command, "List, activate, edit, or rename saved characters"),
    ("fav", fav_command, "Save a tag, artist or prompt phrase to your favorites"),
    ("favs", favs_command, "Browse your saved favorites"),
    ("stream", stream_command, "Generate images back-to-back until /stop"),
    ("stop", stop_command, "Stop a running /stream"),
    ("rp", rp_command, "How to write a regional prompt, with a template"),
    ("pose", pose_command, "Set an OpenPose skeleton for images to follow (/pose off clears)"),
    ("tags", tags_command, "Search danbooru/e621 tags to build a prompt"),
    ("tagcheck", tagcheck_command, "Check a prompt's tags against the tag database"),
)

#: Matches exactly the messages none of the real handlers can claim: a
#: `/command` that isn't one of `_COMMANDS` (`filters.COMMAND` keeps it out
#: of `generate_message`, and no `CommandHandler` wants it), or a message
#: that's neither text, a photo, a sticker, nor an image sent as a file (a
#: voice note, a PDF). Stickers are carved out because `sticker_message`
#: claims every kind — animated and video stickers included, which it
#: declines with a reason rather than leaving for this catch-all.
#: Both used to be dropped in total silence — no reply, no log line, the
#: bot simply appearing to ignore you. Pairs with `TEXT_CONTENT` rather
#: than `filters.TEXT` so it stays the exact complement of the real
#: handlers' filters, and doesn't claim rich messages back off them.
#: `filters.StatusUpdate.ALL` is carved out of that "or" separately —
#: renaming/closing/reopening a forum topic, pinning a message, a member
#: joining/leaving, etc. all arrive as a service `Message` with no text,
#: so without this they matched the same "neither text, photo, nor image"
#: branch above and got the confusing "I didn't understand that" reply for
#: an action nobody typed at the bot at all. None of this codebase's real
#: handlers filter on `StatusUpdate` either (the WebApp mask editor's
#: results come back out-of-band through `inpaint_relay`'s own HTTP poll,
#: never through Telegram's `WEB_APP_DATA` service message — see
#: `poll_inpaint_jobs`), so excluding it here just means these updates
#: match no handler at all and are silently ignored, same as before this
#: catch-all handler existed — deliberately, since there's nothing for the
#: bot to usefully say about them.
_UNHANDLED_FILTER = (
    filters.COMMAND
    & ~filters.Regex(rf"^/({'|'.join(name for name, _, _ in _COMMANDS)})(@\w+)?(\s|$)")
) | ~(
    TEXT_CONTENT
    | filters.PHOTO
    | filters.Sticker.ALL
    | filters.Document.IMAGE
    | filters.StatusUpdate.ALL
)


async def _log_update(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Record every update the bot receives, before dispatch. Registered in
    its own group (-1) so it observes without consuming. Exists because
    "I sent a prompt and nothing happened" is otherwise indistinguishable
    between "the update never arrived" and "it arrived but no handler
    matched it" — with this line in the log, the two look different."""
    text = message_text(update.effective_message)
    logger.info(
        "update %s chat=%s %s",
        update.update_id,
        update.effective_chat.id if update.effective_chat else None,
        f"text={text!r}" if text is not None else update,
    )


async def _unhandled_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Answer anything `_UNHANDLED_FILTER` catches instead of ignoring it.
    Runs in group 1, i.e. after the real handlers, and its filter is the
    complement of theirs, so it can't double-reply to a message they
    already took."""
    message = update.effective_message
    logger.warning("No handler matched update %s: %r", update.update_id, message_text(message))
    await message.reply_text(
        "I didn't understand that. Send a plain text prompt to generate, a "
        "photo to analyze it, or /help for the command list.\n\n(A message "
        'starting with "/" is read as a command — drop the slash to use it '
        "as a prompt.)"
    )


async def _post_init(application: Application) -> None:
    """python-telegram-bot startup hook: open the `ComfyClient` (needs a
    running event loop, so it can't be built at `build_application` time),
    stash it in `bot_data` alongside the other shared singletons, push
    `_COMMANDS`' descriptions to Telegram's "/" command menu — the same
    registry BotFather's `/setcommands` edits, so this keeps the menu in
    sync with the bot's actual commands on every startup instead of
    needing a manual BotFather edit whenever one is added/removed/
    reworded — backfill any `model_profiles/*.json` entry missing an
    explicit `trigger_words` key (see `lora_discovery.backfill_trigger_words`
    — unconditional, unlike everything else here, since it needs no
    ComfyUI/filesystem-loras-dir access, only the profile files themselves)
    — and, unless disabled, fire the tag database's staleness
    check as a background task (see `_start_tag_db_refresh`), the
    inpaint_relay job poller if that feature is configured (see
    `_start_inpaint_job_poller`), and a LoRA auto-discovery pass if that's
    configured too (see `_start_lora_discovery`). Deliberately not done in
    `build_application` itself — that runs against a real `model_profiles/`
    directory in this project's own test suite (`test_application_config.py`
    doesn't override `model_profiles_dir`), and writing there as a side
    effect of running `pytest` would be exactly the kind of thing that
    should never happen."""
    settings: Settings = application.bot_data["settings"]
    if backfill_trigger_words(settings.model_profiles_dir):
        application.bot_data["profiles"] = load_profiles(settings.model_profiles_dir)
        logger.info("Backfilled missing trigger_words keys in model_profiles/*.json")

    client = ComfyClient(settings.comfyui_http_base, settings.comfyui_ws_base)
    await client.__aenter__()
    application.bot_data["comfy_client"] = client
    logger.info("Connected to ComfyUI at %s", settings.comfyui_http_base)

    commands = [BotCommand(name, description) for name, _, description in _COMMANDS]
    await application.bot.set_my_commands(commands)
    logger.info(
        "Registered %d bot commands with Telegram: %s",
        len(commands),
        ", ".join(c.command for c in commands),
    )

    _start_tag_db_refresh(application, settings)
    _start_inpaint_job_poller(application, settings)
    _start_lora_discovery(application, settings)


def _start_lora_discovery(application: Application, settings: Settings) -> None:
    """Fire `discover_new_loras` as an unawaited background task, the same
    pattern as `_start_tag_db_refresh` — only when `comfyui_loras_dir` is
    configured (nothing to scan otherwise; see `Settings.comfyui_loras_dir`,
    `lora_discovery.py`). Reloads `bot_data['profiles']` from disk
    afterward if the scan actually wrote anything, so a freshly-discovered
    LoRA shows up in `/lora` immediately rather than needing a restart. The
    task is stashed in `bot_data` purely to keep a strong reference (an
    unreferenced asyncio task can be garbage-collected mid-flight) and so
    `_post_shutdown` can cancel it if it's still running."""
    if not settings.comfyui_loras_dir:
        return

    async def _run() -> None:
        storage: Storage = application.bot_data["storage"]
        changed = await discover_new_loras(
            settings.comfyui_loras_dir, settings.model_profiles_dir, storage
        )
        if changed:
            application.bot_data["profiles"] = load_profiles(settings.model_profiles_dir)
            logger.info("LoRA auto-discovery: reloaded model profiles after writing new entries")

    application.bot_data["lora_discovery_task"] = asyncio.create_task(_run())


def _start_inpaint_job_poller(application: Application, settings: Settings) -> None:
    """Fire `poll_inpaint_jobs` as an unawaited background task, the same
    way `_start_tag_db_refresh` does for the tag database — only when
    `inpaint_relay_url` is configured, since there's nothing to poll
    otherwise (see `Settings.inpaint_relay_url`, `handlers._hand_mode_keyboard`).
    Stashed in `bot_data` purely to keep a strong reference (an
    unreferenced asyncio task can be garbage-collected mid-flight) and so
    `_post_shutdown` can cancel it."""
    if not settings.inpaint_relay_url:
        return
    application.bot_data["inpaint_job_poll_task"] = asyncio.create_task(
        poll_inpaint_jobs(application)
    )


def _start_tag_db_refresh(application: Application, settings: Settings) -> None:
    """Fire `refresh_if_stale` as an unawaited background task, so a fresh
    checkout self-populates `tags_db` and an existing one stays within
    `tag_db_max_age_days` without blocking bot startup on a multi-MB GitHub
    download (or failing it outright if there's no network right now — a
    failed refresh just logs a warning and leaves /tags/tagcheck reporting
    "no data yet" or serving whatever was already imported). Kept as its
    own function so `build_application`'s test coverage can leave
    `tag_db_auto_update` off without needing a running event loop. The task
    is stashed in `bot_data` purely to keep a strong reference to it (an
    unreferenced asyncio task can be garbage-collected mid-flight) and so
    `_post_shutdown` can cancel it if it's still running."""
    if not settings.tag_db_auto_update:
        return
    tags_db: TagDatabase = application.bot_data["tags_db"]
    application.bot_data["tag_db_refresh_task"] = asyncio.create_task(
        refresh_if_stale(tags_db, settings.tag_db_max_age_days)
    )


async def _post_shutdown(application: Application) -> None:
    """python-telegram-bot shutdown hook: cancel any still-running "/stream"
    tasks and the tag database refresh task (so they don't linger as
    unawaited tasks after the event loop they belong to closes — though for
    the refresh task, cancellation only stops it between sources, since its
    actual network I/O runs in a worker thread `asyncio.to_thread` doesn't
    interrupt), then close the ComfyUI HTTP session and the sqlite
    connections cleanly."""
    for task in application.bot_data.get("active_streams", {}).values():
        task.cancel()
    tag_db_refresh_task: asyncio.Task | None = application.bot_data.get("tag_db_refresh_task")
    if tag_db_refresh_task is not None:
        tag_db_refresh_task.cancel()
    inpaint_job_poll_task: asyncio.Task | None = application.bot_data.get("inpaint_job_poll_task")
    if inpaint_job_poll_task is not None:
        inpaint_job_poll_task.cancel()
    lora_discovery_task: asyncio.Task | None = application.bot_data.get("lora_discovery_task")
    if lora_discovery_task is not None:
        lora_discovery_task.cancel()
    draft_boards: DraftBoards | None = application.bot_data.get(DRAFT_BOARDS_KEY)
    if draft_boards is not None:
        draft_boards.cancel_all()
    client: ComfyClient | None = application.bot_data.get("comfy_client")
    if client is not None:
        await client.__aexit__(None, None, None)
    storage: Storage | None = application.bot_data.get("storage")
    if storage is not None:
        storage.close()
    tags_db: TagDatabase | None = application.bot_data.get("tags_db")
    if tags_db is not None:
        tags_db.close()


async def _error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Without this, python-telegram-bot just logs unhandled exceptions
    server-side and the user sees nothing — a job can fail silently mid-flow.
    (This is exactly how a real bug slipped through the first live test:
    Telegram's sendPhoto 10MB limit rejected a 4x-upscaled image, and there
    was no error handler to surface it back to the chat.)"""
    logger.error("Unhandled exception while processing an update", exc_info=context.error)
    if isinstance(update, Update) and update.effective_chat is not None:
        try:
            await context.bot.send_message(
                update.effective_chat.id,
                "Something went wrong handling that — check the bot's logs.",
            )
        except Exception:
            logger.exception("Failed to notify the chat about the error")


#: Seconds allowed to push one image's bytes to Telegram before
#: python-telegram-bot gives up on the upload. PTB's own default is 20
#: (`HTTPXRequest.media_write_timeout`), which a 4x-upscaled PNG reliably
#: blows past: those land around 19-20MB, so 20 seconds demands a sustained
#: ~8 Mbit/s uplink for the whole transfer and anything slower dies
#: mid-body with `httpx.WriteTimeout` -> `telegram.error.TimedOut`. Seen
#: live, twice in a row on the same upscale — and it's an expensive way to
#: fail, because the ComfyUI run had already finished: ~3 minutes of GPU
#: work, then the result thrown away at the last step with nothing stored
#: and nothing sent. Generous rather than tuned, since the only thing this
#: bounds is a genuinely dead connection: a working upload that happens to
#: be slow should finish, not get cut off.
MEDIA_WRITE_TIMEOUT_SECONDS = 600

#: Seconds allowed for Telegram's *response* to any one request. PTB
#: defaults to 5, which is fine for an ordinary API call but tight right
#: after a large `sendDocument` body has gone up, since the server still
#: has to ingest and store the file before it answers.
READ_TIMEOUT_SECONDS = 60

#: How many extra times one outgoing Bot API request is re-sent when
#: Telegram drops it with a transient failure — a 5xx, a closed connection,
#: or a timeout (all surface as `telegram.error.NetworkError`, which
#: `TimedOut` subclasses). Seen live: a finished 4-image batch died at
#: `sendPhoto` with "NetworkError: Internal Server Error" while polling
#: logged `Bad Gateway` from Telegram in the same window — the payload was
#: a perfectly ordinary ~200 KB JPEG, so only Telegram's side was flaky.
#: Without a retry the whole update fails and ~1 minute of finished GPU
#: work is thrown away at the last step. PTB 22 removed its old
#: `auto_retry` builder flag, so the retry lives here.
TELEGRAM_REQUEST_RETRIES = 3

#: First backoff step; doubles per attempt (0.5s, 1s, 2s).
RETRY_BACKOFF_BASE_SECONDS = 0.5


class RetryingRequest(HTTPXRequest):
    """`HTTPXRequest` that re-sends requests Telegram dropped with a
    transient network/5xx error instead of letting the exception bubble out
    of the handler. Only transient failures are retried — bare
    `NetworkError` (connection drops, Telegram's 5xx) and `TimedOut`;
    deterministic ones (`BadRequest`, `Forbidden`, …) are the bot's own
    mistake and repeating them just wastes time.
    A retried `sendPhoto` can in theory duplicate an image Telegram
    actually stored despite its 5xx; losing a finished generation to a
    flaky upload is the worse failure, so we take that trade.
    `get_updates` is unaffected: polling runs on its own request object and
    PTB's updater already retries that loop."""

    async def post(self, url: str, **kwargs: object) -> object:  # type: ignore[override]
        for attempt in range(TELEGRAM_REQUEST_RETRIES + 1):
            try:
                return await super().post(url, **kwargs)
            except NetworkError as exc:
                # Only the transient corner of the `NetworkError` tree —
                # bare `NetworkError` (connection drops, Telegram's 5xx)
                # and `TimedOut`. `BadRequest` also subclasses it, but a
                # 400 is deterministic; so is anything else PTB hangs off
                # this class in future.
                if not isinstance(exc, TimedOut) and type(exc) is not NetworkError:
                    raise
                if attempt == TELEGRAM_REQUEST_RETRIES:
                    raise
                delay = RETRY_BACKOFF_BASE_SECONDS * 2**attempt
                logger.warning(
                    "Telegram request failed (%s) — retrying in %.1fs (attempt %d/%d)",
                    exc,
                    delay,
                    attempt + 1,
                    TELEGRAM_REQUEST_RETRIES,
                )
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")


def build_application(settings: Settings) -> Application:
    """Construct the python-telegram-bot `Application`: load profiles, open
    `Storage`, register every command/callback/message handler, but don't
    start polling (see `run()`)."""
    application = (
        ApplicationBuilder()
        .token(settings.telegram_bot_token)
        .post_init(_post_init)
        .post_shutdown(_post_shutdown)
        .concurrent_updates(True)
        # A custom request object replaces the builder's own timeout
        # shortcuts, so the two generous timeouts this app needs
        # (`MEDIA_WRITE_TIMEOUT_SECONDS`, `READ_TIMEOUT_SECONDS`) are set
        # on it directly.
        .request(
            RetryingRequest(
                media_write_timeout=MEDIA_WRITE_TIMEOUT_SECONDS,
                read_timeout=READ_TIMEOUT_SECONDS,
            )
        )
        # Quiet unless a send says otherwise: menus, statuses and replies
        # don't buzz, only finished images do (`handlers.
        # _send_photo_or_document` opts back in).
        .defaults(Defaults(disable_notification=True))
        .build()
    )
    application.bot_data["settings"] = settings
    application.bot_data["profiles"] = load_profiles(settings.model_profiles_dir)
    application.bot_data["storage"] = Storage(settings.state_db_path)
    application.bot_data["tags_db"] = TagDatabase(settings.tags_db_path)
    if settings.progress_drafts:
        application.bot_data[DRAFT_BOARDS_KEY] = DraftBoards()

    for name, callback, _ in _COMMANDS:
        application.add_handler(CommandHandler(name, callback))
    application.add_handler(
        CallbackQueryHandler(model_callback, pattern=rf"^{MODEL_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(postprocess_callback, pattern=rf"^{POSTPROCESS_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(
            hand_point_density_callback, pattern=rf"^{HAND_POINT_DENSITY_CALLBACK_PREFIX}"
        )
    )
    application.add_handler(
        CallbackQueryHandler(hand_point_callback, pattern=rf"^{HAND_POINT_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(redo_tweak_callback, pattern=rf"^{REDO_TWEAK_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(region_lora_callback, pattern=rf"^{REGION_LORA_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(
            switch_model_pick_callback, pattern=rf"^{SWITCH_MODEL_PICK_CALLBACK_PREFIX}"
        )
    )
    application.add_handler(
        CallbackQueryHandler(
            switch_loras_callback, pattern=rf"^{LORA_SWITCH_TOGGLE_CALLBACK_PREFIX}"
        )
    )
    application.add_handler(
        CallbackQueryHandler(
            stream_from_snapshot_callback, pattern=rf"^{AGAIN_STREAM_CALLBACK_PREFIX}"
        )
    )
    application.add_handler(
        CallbackQueryHandler(reroll_artist_callback, pattern=rf"^{AGAIN_ARTIST_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(again_callback, pattern=rf"^{AGAIN_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(
            generate_from_prompt_callback, pattern=rf"^{GENERATE_FROM_PROMPT_CALLBACK_PREFIX}"
        )
    )
    application.add_handler(
        CallbackQueryHandler(settings_callback, pattern=rf"^{SETTINGS_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(lora_callback, pattern=rf"^{LORA_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(character_callback, pattern=rf"^{CHARACTER_CALLBACK_PREFIX}")
    )
    application.add_handler(CallbackQueryHandler(fav_callback, pattern=rf"^{FAV_CALLBACK_PREFIX}"))
    application.add_handler(
        CallbackQueryHandler(pose_callback, pattern=rf"^{POSE_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(pose_strength_callback, pattern=rf"^{POSE_STRENGTH_CALLBACK_PREFIX}")
    )
    application.add_handler(
        CallbackQueryHandler(stream_cancel_callback, pattern=rf"^{STREAM_CANCEL_CALLBACK_DATA}$")
    )
    application.add_handler(
        CallbackQueryHandler(rp_cancel_callback, pattern=rf"^{RP_CANCEL_CALLBACK_DATA}$")
    )
    application.add_handler(
        CallbackQueryHandler(kontext_cancel_callback, pattern=rf"^{KONTEXT_CANCEL_CALLBACK_DATA}$")
    )
    application.add_handler(MessageHandler(filters.PHOTO, photo_message))
    # An image sent as a *file* rather than a photo keeps its bytes intact
    # (Telegram re-encodes photos to JPEG), so it may still carry the
    # generation metadata `png_metadata` embeds — see `document_message`.
    application.add_handler(MessageHandler(filters.Document.IMAGE, document_message))
    # A sticker is analyzed like a photo (its WebP is downloadable by
    # `file_id`), after flattening transparency onto white — see
    # `handlers.sticker_message`. `Sticker.ALL` so animated/video stickers
    # get that explanation instead of the generic "I didn't understand".
    application.add_handler(MessageHandler(filters.Sticker.ALL, sticker_message))
    application.add_handler(MessageHandler(TEXT_CONTENT & ~filters.COMMAND, generate_message))

    # Group -1 runs before the real handlers and, being its own group,
    # never consumes the update — it only records that the bot saw it.
    application.add_handler(TypeHandler(Update, _log_update), group=-1)
    application.add_handler(MessageHandler(_UNHANDLED_FILTER, _unhandled_message), group=1)

    application.add_error_handler(_error_handler)

    return application


def run() -> None:
    """Entry point (`comfytelegram` console script): load settings, build
    the application, and poll Telegram for updates until interrupted."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # httpx (python-telegram-bot's HTTP backend) logs every request's full
    # URL at INFO — including the bot token, since Telegram's API embeds it
    # in the path (https://api.telegram.org/bot<TOKEN>/<method>). Left at
    # the basicConfig default, that's the token in plaintext in every log
    # line, forever. WARNING still surfaces real HTTP failures.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = load_settings()
    application = build_application(settings)
    logger.info("Starting comfytelegram bot")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    run()
