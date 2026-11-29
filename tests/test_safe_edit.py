"""Tests for `safe_edit` — the shared "message is not modified" edit
wrappers that used to be four private `_safe_edit_message` copies."""

from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest

from comfytelegram.safe_edit import edit_message_text_safely, edit_reply_markup_safely


@pytest.mark.asyncio
async def test_edit_message_text_safely_swallows_not_modified():
    query = AsyncMock()
    query.edit_message_text.side_effect = BadRequest("Message is not modified")
    await edit_message_text_safely(query, "same", None)


@pytest.mark.asyncio
async def test_edit_message_text_safely_reraises_other_bad_requests():
    query = AsyncMock()
    query.edit_message_text.side_effect = BadRequest("message to edit not found")
    with pytest.raises(BadRequest, match="not found"):
        await edit_message_text_safely(query, "text", None)


@pytest.mark.asyncio
async def test_edit_reply_markup_safely_swallows_not_modified():
    query = AsyncMock()
    query.edit_message_reply_markup.side_effect = BadRequest("Message is not modified")
    await edit_reply_markup_safely(query, None)


@pytest.mark.asyncio
async def test_edit_reply_markup_safely_reraises_other_bad_requests():
    query = AsyncMock()
    query.edit_message_reply_markup.side_effect = BadRequest("chat not found")
    with pytest.raises(BadRequest, match="chat not found"):
        await edit_reply_markup_safely(query, None)
