import asyncio
import logging
from datetime import UTC, datetime, timedelta

from aiogram import Bot
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError, TelegramRetryAfter
from aiogram.types import ReplyParameters, User

from app.access import AccessPolicy
from app.bot.formatters import format_llm_reply
from app.repositories import ConversationRepository

logger = logging.getLogger(__name__)
RETRY_INTERVAL_SECONDS = 15


class ReplyDelivery:
    def __init__(self, bot: Bot, conversations: ConversationRepository, access: AccessPolicy) -> None:
        self._bot = bot
        self._conversations = conversations
        self._access = access
        self._chat_locks: dict[int, asyncio.Lock] = {}

    async def send(self, chat_id: int, message_id: int, *, sender: User | None = None) -> None:
        # A polling handler and the retry task may see the same reply at once.
        async with self._chat_locks.setdefault(chat_id, asyncio.Lock()):
            pending = await self._conversations.get_due_reply(chat_id, message_id)
            if pending is None:
                return
            extra = {"telegram_chat_id": chat_id, "telegram_message_id": message_id}
            try:
                if sender is None:
                    chat = await self._bot.get_chat(chat_id)
                    user_id, username = chat.id, chat.username if chat.type == ChatType.PRIVATE else None
                else:
                    user_id, username = sender.id, sender.username
                try:
                    allowed = self._access.require(user_id, username) == pending.actor
                except PermissionError:
                    allowed = False
                if not allowed:
                    await self._conversations.advance_reply(chat_id, message_id, None)
                    logger.info("Discarded a reply after access changed", extra=extra)
                    return

                chunks = format_llm_reply(pending.reply)
                for index in range(pending.next_chunk, len(chunks)):
                    chunk = chunks[index]
                    await self._bot.send_message(
                        chat_id=chat_id,
                        message_thread_id=pending.thread_id,
                        text=chunk.text,
                        entities=chunk.entities,
                        reply_parameters=ReplyParameters(message_id=message_id, allow_sending_without_reply=True),
                    )
                    next_chunk = index + 1 if index + 1 < len(chunks) else None
                    await self._conversations.advance_reply(chat_id, message_id, next_chunk)
            except TelegramRetryAfter as error:
                await self._conversations.defer_reply(
                    chat_id, message_id, datetime.now(UTC) + timedelta(seconds=error.retry_after),
                )
                logger.warning("Telegram rate-limited a pending reply", extra=extra)
            except (TelegramAPIError, TimeoutError) as error:
                logger.warning("Telegram reply is pending (%s)", type(error).__name__, extra=extra)

    async def retry_pending(self) -> None:
        for chat_id, message_id in await self._conversations.find_due_replies():
            try:
                await self.send(chat_id, message_id)
            except Exception:
                logger.exception(
                    "Failed to retry a pending reply",
                    extra={"telegram_chat_id": chat_id, "telegram_message_id": message_id},
                )

    async def run(self) -> None:
        while True:
            try:
                await self.retry_pending()
            except Exception:
                logger.exception("Failed to read pending Telegram replies")
            await asyncio.sleep(RETRY_INTERVAL_SECONDS)
