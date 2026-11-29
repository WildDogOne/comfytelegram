import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from comfytelegram.comfy_client import ComfyUIError
from comfytelegram.handlers import (
    _MAIN_KEYBOARD,
    AGAIN_STREAM_CALLBACK_PREFIX,
    STREAM_CANCEL_CALLBACK_DATA,
    _again_keyboard,
    _consume_awaiting_stream_prompt,
    _finish_stream,
    _resolve_checkpoint_or_default,
    _run_stream,
    _start_snapshot_stream,
    _stream_images,
    stop_command,
    stream_cancel_callback,
    stream_command,
    stream_from_snapshot_callback,
)
from comfytelegram.topics import NO_TOPIC
from comfytelegram.workflows import GenerationParams


def _settings_mock() -> MagicMock:
    return MagicMock(allowed_user_ids=None)


def _update_mock(*, chat_id: int = 1, user_id: int = 1) -> tuple[MagicMock, AsyncMock]:
    message = AsyncMock()
    message.message_thread_id = None
    update = MagicMock()
    update.effective_message = message
    update.effective_chat.id = chat_id
    update.effective_user.id = user_id
    return update, message


def _callback_update_mock(*, chat_id: int = 1, user_id: int = 1) -> tuple[MagicMock, AsyncMock]:
    query = AsyncMock()
    query.message.message_thread_id = None
    update = MagicMock()
    update.callback_query = query
    update.effective_chat.id = chat_id
    update.effective_user.id = user_id
    return update, query


@pytest.mark.asyncio
async def test_resolve_checkpoint_or_default_returns_stored_checkpoint():
    message = AsyncMock()
    storage = MagicMock()
    storage.get_checkpoint.return_value = "ckpt.safetensors"
    client = AsyncMock()
    context = MagicMock()
    context.bot_data = {}

    result = await _resolve_checkpoint_or_default(message, 1, storage, client, context)

    assert result == "ckpt.safetensors"
    client.list_checkpoints.assert_not_called()
    message.reply_text.assert_not_called()


@pytest.mark.asyncio
async def test_resolve_checkpoint_or_default_falls_back_to_first_available():
    message = AsyncMock()
    storage = MagicMock()
    storage.get_checkpoint.return_value = None
    client = AsyncMock()
    client.list_checkpoints.return_value = ["a.safetensors", "b.safetensors"]
    context = MagicMock()
    context.bot_data = {}

    result = await _resolve_checkpoint_or_default(message, 1, storage, client, context)

    assert result == "a.safetensors"
    storage.set_checkpoint.assert_called_once_with(1, "a.safetensors")
    assert context.bot_data["available_checkpoints"] == ["a.safetensors", "b.safetensors"]
    message.reply_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_resolve_checkpoint_or_default_reports_when_none_installed():
    message = AsyncMock()
    storage = MagicMock()
    storage.get_checkpoint.return_value = None
    client = AsyncMock()
    client.list_checkpoints.return_value = []
    context = MagicMock()
    context.bot_data = {}

    result = await _resolve_checkpoint_or_default(message, 1, storage, client, context)

    assert result is None
    message.reply_text.assert_awaited_once_with("ComfyUI reports no checkpoints installed.")


@pytest.mark.asyncio
async def test_stream_command_asks_for_a_prompt_when_none_given():
    update, message = _update_mock()
    message.text = "/stream"
    context = MagicMock()
    context.bot_data = {"settings": _settings_mock()}
    context.chat_data = {}

    await stream_command(update, context)

    assert message.reply_text.await_args.args[0].startswith("What should the stream generate?")
    assert context.chat_data["awaiting_stream_prompt"][NO_TOPIC] is True
    assert "active_streams" not in context.bot_data
    _, kwargs = message.reply_text.await_args
    buttons = [b.callback_data for row in kwargs["reply_markup"].inline_keyboard for b in row]
    assert buttons == [STREAM_CANCEL_CALLBACK_DATA]


@pytest.mark.asyncio
async def test_stream_cancel_callback_clears_the_flag_and_edits_the_message():
    update, query = _callback_update_mock()
    context = MagicMock()
    context.bot_data = {"settings": _settings_mock()}
    context.chat_data = {"awaiting_stream_prompt": {NO_TOPIC: True}}

    await stream_cancel_callback(update, context)

    assert "awaiting_stream_prompt" not in context.chat_data
    query.answer.assert_awaited_once_with("Cancelled.")
    query.edit_message_text.assert_awaited_once()
    assert query.edit_message_text.await_args.args[0] == "Cancelled — no stream started."


@pytest.mark.asyncio
async def test_stream_cancel_callback_is_a_noop_once_already_handled():
    update, query = _callback_update_mock()
    context = MagicMock()
    context.bot_data = {"settings": _settings_mock()}
    context.chat_data = {}

    await stream_cancel_callback(update, context)

    query.answer.assert_awaited_once_with("Nothing to cancel.")
    query.edit_message_text.assert_not_called()


@pytest.mark.asyncio
async def test_consume_awaiting_stream_prompt_ignores_unrelated_text():
    update, message = _update_mock()
    message.text = "just a normal prompt"
    context = MagicMock()
    context.chat_data = {}

    result = await _consume_awaiting_stream_prompt(update, context)

    assert result is False
    message.reply_text.assert_not_called()


@pytest.mark.asyncio
async def test_consume_awaiting_stream_prompt_starts_the_stream():
    update, message = _update_mock()
    message.text = "a fox in the snow"
    context = MagicMock()
    context.chat_data = {"awaiting_stream_prompt": {NO_TOPIC: True}}
    context.bot_data = {}

    with patch("comfytelegram.handlers._run_stream", new=AsyncMock()):
        result = await _consume_awaiting_stream_prompt(update, context)

    assert result is True
    assert "awaiting_stream_prompt" not in context.chat_data
    task = context.bot_data["active_streams"][1]
    assert isinstance(task, asyncio.Task)
    await task


@pytest.mark.asyncio
async def test_consume_awaiting_stream_prompt_reports_empty_message():
    update, message = _update_mock()
    message.text = "   "
    context = MagicMock()
    context.chat_data = {"awaiting_stream_prompt": {NO_TOPIC: True}}

    result = await _consume_awaiting_stream_prompt(update, context)

    assert result is True
    message.reply_text.assert_awaited_once_with("Cancelled — no prompt received.")


@pytest.mark.asyncio
async def test_stream_command_rejects_when_already_running():
    existing_task = MagicMock()
    existing_task.done.return_value = False
    update, message = _update_mock()
    message.text = "/stream a fox"
    context = MagicMock()
    context.bot_data = {"settings": _settings_mock(), "active_streams": {1: existing_task}}

    await stream_command(update, context)

    message.reply_text.assert_awaited_once_with(
        "A stream is already running in this chat — /stop it first."
    )
    assert context.bot_data["active_streams"][1] is existing_task


@pytest.mark.asyncio
async def test_stop_command_reports_no_active_stream():
    update, message = _update_mock()
    context = MagicMock()
    context.bot_data = {"settings": _settings_mock()}

    await stop_command(update, context)

    message.reply_text.assert_awaited_once_with("No stream is running in this chat.")


@pytest.mark.asyncio
async def test_stop_command_reports_no_active_stream_once_task_is_done():
    task = MagicMock()
    task.done.return_value = True
    update, message = _update_mock()
    context = MagicMock()
    context.bot_data = {"settings": _settings_mock(), "active_streams": {1: task}}

    await stop_command(update, context)

    message.reply_text.assert_awaited_once_with("No stream is running in this chat.")
    task.cancel.assert_not_called()


@pytest.mark.asyncio
async def test_stop_command_cancels_running_stream():
    task = MagicMock()
    task.done.return_value = False
    update, message = _update_mock()
    context = MagicMock()
    context.bot_data = {"settings": _settings_mock(), "active_streams": {1: task}}

    await stop_command(update, context)

    task.cancel.assert_called_once()
    message.reply_text.assert_awaited_once_with("Stopping the stream…")


@pytest.mark.asyncio
async def test_finish_stream_is_a_noop_without_a_status_message():
    """No status message exists yet if the stream never got past checkpoint
    resolution (e.g. ComfyUI unreachable) — nothing to reply into."""
    await _finish_stream(None, "Stream stopped after 0 image(s).")


@pytest.mark.asyncio
async def test_finish_stream_replies_and_restores_the_main_keyboard():
    status_message = AsyncMock()

    await _finish_stream(status_message, "Stream finished — hit the 100-image limit.")

    status_message.reply_text.assert_awaited_once()
    args, kwargs = status_message.reply_text.await_args
    assert args[0] == "Stream finished — hit the 100-image limit."
    assert kwargs["reply_markup"] is _MAIN_KEYBOARD
    status_message.edit_text.assert_not_called()


# --- "▶️ Stream" on the "Done" message -------------------------------------


class _FakeStatus:
    """Just enough of `progress.Status` for the stream loop: async text
    updates, a sync `message_sent()` (a bare `AsyncMock` would make that a
    coroutine and hide the real contract)."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.reset = 0
        self.closed = False

    async def update(self, text: str) -> None:
        self.texts.append(text)

    def message_sent(self) -> None:
        self.reset += 1

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_stream_images_sends_each_image_as_it_finishes():
    """The loop both stream entry points share: one image per iteration, each
    sent as soon as it's ready, then the terminal report and the reserved
    `active_streams` slot released."""
    context = MagicMock()
    context.bot_data = {"storage": MagicMock(), "active_streams": {}}
    message = AsyncMock()
    queue = [MagicMock(), MagicMock(), MagicMock()]
    produced = []
    status = _FakeStatus()

    async def next_images(_status, _label):
        image = queue.pop(0)
        produced.append(image)
        return [image]

    with (
        patch("comfytelegram.handlers.STREAM_HARD_LIMIT", 3),
        patch("comfytelegram.handlers.start_reply_status", new=AsyncMock(return_value=status)),
        patch("comfytelegram.handlers._send_and_store_result", new=AsyncMock()) as send,
        patch("comfytelegram.handlers._finish_stream", new=AsyncMock()) as finish,
    ):
        task = asyncio.create_task(_stream_images(context, 1, message, next_images))
        context.bot_data["active_streams"][1] = task
        await task

    # Each iteration's single image goes out immediately, not batched at the end.
    assert [c.args[3] for c in send.await_args_list] == produced
    # The progress draft is retired after every image, and closed at the end.
    assert status.reset == 3 and status.closed
    assert status.texts[0] == "Streaming 1/3…"
    assert finish.await_args.args[1] == "Stream finished — hit the 3-image limit."
    assert 1 not in context.bot_data["active_streams"]


@pytest.mark.asyncio
async def test_stream_images_reports_how_far_a_stop_got():
    """`stop_command` cancels the task mid-iteration; the loop must still
    report, free the slot, and let the `CancelledError` propagate."""
    context = MagicMock()
    context.bot_data = {"storage": MagicMock(), "active_streams": {}}
    message = AsyncMock()
    gate = asyncio.Event()
    started = {"n": 0}

    async def next_images(_status, _label):
        started["n"] += 1
        if started["n"] >= 2:
            await gate.wait()
        return [MagicMock()]

    with (
        patch("comfytelegram.handlers.STREAM_HARD_LIMIT", 5),
        patch(
            "comfytelegram.handlers.start_reply_status", new=AsyncMock(return_value=_FakeStatus())
        ),
        patch("comfytelegram.handlers._send_and_store_result", new=AsyncMock()) as send,
        patch("comfytelegram.handlers._finish_stream", new=AsyncMock()) as finish,
    ):
        task = asyncio.create_task(_stream_images(context, 1, message, next_images))
        context.bot_data["active_streams"][1] = task
        while started["n"] < 2:
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert send.await_count == 1
    # The count includes the iteration that was cancelled mid-generation —
    # same as before the refactor.
    assert finish.await_args.args[1] == "Stream stopped after 2 image(s)."
    assert 1 not in context.bot_data["active_streams"]


@pytest.mark.asyncio
async def test_run_stream_releases_the_reserved_slot_when_it_never_starts():
    """`stream_command` reserves `active_streams[chat_id]` synchronously; a
    run that bails before the loop (here: no checkpoint installed) must give
    that slot back rather than leave a finished task sitting in it."""
    context = MagicMock()
    storage = MagicMock()
    storage.get_checkpoint.return_value = None
    client = AsyncMock()
    client.list_checkpoints.return_value = []
    context.bot_data = {
        "storage": storage,
        "comfy_client": client,
        "profiles": [],
        "active_streams": {},
    }
    message = AsyncMock()

    task = asyncio.create_task(_run_stream(context, 1, message, "a fox"))
    context.bot_data["active_streams"][1] = task
    await task

    assert 1 not in context.bot_data["active_streams"]


@pytest.mark.asyncio
async def test_run_stream_reports_and_releases_the_slot_when_comfyui_is_down():
    """The pre-loop section used to sit inside the stream's own try/except —
    a ComfyUI failure while listing checkpoints must still be logged and
    must still free the reserved `active_streams` slot."""
    context = MagicMock()
    storage = MagicMock()
    storage.get_checkpoint.return_value = None
    client = AsyncMock()
    client.list_checkpoints.side_effect = ComfyUIError("connection refused")
    context.bot_data = {
        "storage": storage,
        "comfy_client": client,
        "profiles": [],
        "active_streams": {},
    }
    message = AsyncMock()

    task = asyncio.create_task(_run_stream(context, 1, message, "a fox"))
    context.bot_data["active_streams"][1] = task
    await task

    assert 1 not in context.bot_data["active_streams"]
    assert "connection refused" in message.reply_text.await_args.args[0]


def test_again_keyboard_adds_stream_button_scoped_to_same_snapshot():
    (row,) = _again_keyboard("snap123").inline_keyboard
    again_button, stream_button = row
    assert again_button.callback_data == "again:snap123"
    assert stream_button.callback_data == f"{AGAIN_STREAM_CALLBACK_PREFIX}snap123"


@pytest.mark.asyncio
async def test_snapshot_stream_callback_streams_snapshot_params_as_singles():
    update, query = _callback_update_mock()
    query.data = f"{AGAIN_STREAM_CALLBACK_PREFIX}snap123"
    storage = MagicMock()
    storage.get_generation_snapshot.return_value = {
        "chat_id": 1,
        "params": {
            "checkpoint": "ckpt.safetensors",
            "positive_prompt": "a fox",
            "negative_prompt": "",
            "batch_size": 4,
        },
    }
    context = MagicMock()
    context.bot_data = {
        "settings": _settings_mock(),
        "storage": storage,
        "comfy_client": AsyncMock(),
        "profiles": [],
    }
    captured: dict = {}

    async def capture(_context, _chat_id, _message, next_images, **_kwargs):
        captured["next_images"] = next_images

    with (
        patch(
            "comfytelegram.handlers._stream_images", new=AsyncMock(side_effect=capture)
        ) as stream,
        patch("comfytelegram.handlers.repeat", new=AsyncMock(return_value=[])) as repeat,
    ):
        await stream_from_snapshot_callback(update, context)
        task = context.bot_data["active_streams"][1]
        assert isinstance(task, asyncio.Task)
        await task

        query.answer.assert_awaited_once_with()
        stream.assert_awaited_once()
        assert stream.await_args.args[1] == 1  # the tapped chat
        assert stream.await_args.kwargs["pose_png"] is None
        # One iteration: repeat() on the snapshot's frozen params…
        await captured["next_images"](MagicMock(), "Streaming 1/100")
        repeat_args, repeat_kwargs = repeat.await_args
    sent_params = repeat_args[1]
    assert sent_params.positive_prompt == "a fox"
    assert sent_params.checkpoint == "ckpt.safetensors"
    # …forced to one image per iteration, fresh seed each time.
    assert sent_params.batch_size == 1
    assert repeat_kwargs["seed"] is None


@pytest.mark.asyncio
async def test_snapshot_stream_from_a_forwarded_done_message_runs_where_it_was_tapped():
    """The snapshot remembers where it was made, but a forwarded "Done"
    message tapped elsewhere must key the stream to *that* chat — otherwise
    `/stop` there finds no running stream and a second one can start."""
    update, query = _callback_update_mock(chat_id=7)
    query.data = f"{AGAIN_STREAM_CALLBACK_PREFIX}snap123"
    storage = MagicMock()
    storage.get_generation_snapshot.return_value = {
        "chat_id": 1,  # the chat the generation actually happened in
        "params": {"checkpoint": "c", "positive_prompt": "p", "negative_prompt": ""},
    }
    context = MagicMock()
    context.bot_data = {
        "settings": _settings_mock(),
        "storage": storage,
        "comfy_client": AsyncMock(),
        "profiles": [],
    }

    with patch("comfytelegram.handlers._stream_images", new=AsyncMock()) as stream:
        await stream_from_snapshot_callback(update, context)
        await context.bot_data["active_streams"][7]

    assert stream.await_args.args[1] == 7
    assert list(context.bot_data["active_streams"]) == [7]


@pytest.mark.asyncio
async def test_snapshot_stream_callback_reports_expired_snapshot():
    update, query = _callback_update_mock()
    query.data = f"{AGAIN_STREAM_CALLBACK_PREFIX}gone"
    storage = MagicMock()
    storage.get_generation_snapshot.return_value = None
    context = MagicMock()
    context.bot_data = {"settings": _settings_mock(), "storage": storage}

    await stream_from_snapshot_callback(update, context)

    query.answer.assert_awaited_once_with(
        "That result has expired — generate a new image.", show_alert=True
    )
    assert "active_streams" not in context.bot_data


@pytest.mark.asyncio
async def test_snapshot_stream_skipped_when_a_stream_is_already_running():
    existing_task = MagicMock()
    existing_task.done.return_value = False
    context = MagicMock()
    context.bot_data = {"active_streams": {1: existing_task}}
    message = AsyncMock()
    params = GenerationParams(checkpoint="c", positive_prompt="p", negative_prompt="")

    await _start_snapshot_stream(context, 1, message, params)

    assert context.bot_data["active_streams"][1] is existing_task
    message.reply_text.assert_awaited_once_with(
        "A stream is already running in this chat — /stop it first."
    )
