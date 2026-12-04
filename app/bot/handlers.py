import asyncio
import logging
from datetime import UTC, datetime

from aiogram import BaseMiddleware, Bot, F, Router
from aiogram.enums import ChatType
from aiogram.filters import Command, CommandStart
from aiogram.types import ErrorEvent, ForceReply, KeyboardButton, Message, ReplyKeyboardMarkup
from aiogram.utils.chat_action import ChatActionSender

from app.access import AccessPolicy, Actor, Role
from app.bot.replies import ReplyDelivery
from app.llm.llm import LLMService
from app.repositories import ConversationRepository

logger = logging.getLogger(__name__)
router = Router(name="llm-bot")

PROCESSING_MESSAGE = "Обработка запроса..."
ERROR_MESSAGE = (
    "Не удалось обработать запрос из-за внутренней ошибки. "
    "Перед повтором проверьте рейсы: часть изменений могла сохраниться."
)
SHOW_TIMEOUT_BUTTON = "Таймаут диалога"
CHANGE_TIMEOUT_BUTTON = "Изменить таймаут"
RESET_BUTTON = "Сбросить диалог"
TIMEOUT_PROMPT = "Ответьте на это сообщение целым положительным числом секунд, например 1800."
TIMEOUT_RETRY = "Введите целое положительное число секунд, например 1800."


class AccessMiddleware(BaseMiddleware):
    def __init__(self) -> None:
        self._locks: dict[int, asyncio.Lock] = {}

    async def __call__(self, handler, event: Message, data: dict):
        received_at = datetime.now(UTC)
        if event.chat.type != ChatType.PRIVATE or event.from_user is None:
            return None
        access: AccessPolicy = data["access_policy"]
        try:
            actor = access.require(event.from_user.id, event.from_user.username)
        except PermissionError:
            return None
        data["actor"] = actor
        data["received_at"] = received_at
        lock = self._locks.setdefault(event.from_user.id, asyncio.Lock())
        async with lock:
            return await handler(event, data)


router.message.outer_middleware(AccessMiddleware())


async def send_error_message(message: Message) -> None:
    """Notify the user without letting a Telegram API failure hide the original error."""
    try:
        await message.answer(ERROR_MESSAGE)
    except Exception:
        logger.exception(
            "Failed to send an error message",
            extra={"telegram_chat_id": message.chat.id},
        )


@router.message(CommandStart())
async def start(
    message: Message,
    conversations: ConversationRepository,
    actor: Actor,
    received_at: datetime,
) -> None:
    session = await conversations.begin_message(
        message.chat.id, actor.user_id, message.message_id, received_at, control="start",
    )
    if session is None:
        return
    description = (
        "Ваша роль — администратор. Можно вести рейсы водителя и менять таймаут диалога."
        if actor.role == Role.ADMIN
        else "Ваша роль — водитель. Можно создавать, просматривать, уточнять и завершать свои рейсы."
    )
    buttons = [[KeyboardButton(text=SHOW_TIMEOUT_BUTTON), KeyboardButton(text=RESET_BUTTON)]]
    if actor.role == Role.ADMIN:
        buttons.append([KeyboardButton(text=CHANGE_TIMEOUT_BUTTON)])
    await message.answer(
        "Здравствуйте! Я помогу вести учёт грузоперевозок. "
        + description
        + " Напишите обычным текстом, например: «Завтра из Кирова в Казань, Ромашка, 45 тысяч».",
        reply_markup=ReplyKeyboardMarkup(keyboard=buttons, resize_keyboard=True, is_persistent=True),
    )


@router.message(Command("reset"))
@router.message(F.text == RESET_BUTTON)
async def reset_history(
    message: Message, conversations: ConversationRepository, actor: Actor, received_at: datetime,
) -> None:
    session = await conversations.begin_message(
        message.chat.id, actor.user_id, message.message_id, received_at, control="reset",
    )
    if session is not None:
        await message.answer("Контекст диалога очищен. Рейсы и настройки сохранены.")


@router.message(F.text == SHOW_TIMEOUT_BUTTON)
async def show_timeout(message: Message, conversations: ConversationRepository) -> None:
    seconds = await conversations.get_timeout()
    await message.answer(f"Таймаут диалога для всех пользователей — {seconds} с.")


@router.message(F.text == CHANGE_TIMEOUT_BUTTON)
async def request_timeout(message: Message, actor: Actor) -> None:
    if actor.role != Role.ADMIN:
        await message.answer("Действие доступно только администратору.")
        return
    await message.answer(TIMEOUT_PROMPT, reply_markup=ForceReply(input_field_placeholder="Секунды"))


def is_timeout_reply(message: Message, bot: Bot) -> bool:
    prompt = message.reply_to_message
    return bool(
        prompt
        and prompt.from_user
        and prompt.from_user.id == bot.id
        and prompt.text in (TIMEOUT_PROMPT, TIMEOUT_RETRY)
    )


@router.message(is_timeout_reply)
async def change_timeout(message: Message, conversations: ConversationRepository, actor: Actor) -> None:
    if actor.role != Role.ADMIN:
        await message.answer("Действие доступно только администратору.")
        return
    text = (message.text or "").strip()
    seconds = int(text) if text.isdecimal() else 0
    if seconds == 0:
        await message.answer(TIMEOUT_RETRY, reply_markup=ForceReply(input_field_placeholder="Секунды"))
        return
    if await conversations.set_timeout(
        seconds, actor=actor, chat_id=message.chat.id, message_id=message.message_id,
    ):
        await message.answer(f"Новый таймаут диалога для всех пользователей — {seconds} с.")


@router.message(F.chat.type == ChatType.PRIVATE, F.text)
async def llm_message(
    message: Message,
    llm_service: LLMService,
    received_at: datetime,
    reply_delivery: ReplyDelivery,
) -> None:
    if message.text is None:
        return

    processing_message: Message | None = None

    try:
        processing_message = await message.answer(PROCESSING_MESSAGE)
    except Exception as error:  # noqa: BLE001 - a status message is optional
        logger.warning(
            "Failed to send the processing message (%s)",
            type(error).__name__,
            extra={"telegram_chat_id": message.chat.id},
        )

    try:
        bot = message.bot
        if bot is None:
            logger.warning(
                "Bot is unavailable for typing indicator",
                extra={"telegram_chat_id": message.chat.id},
            )
            return

        async with ChatActionSender.typing(
            bot=bot,
            chat_id=message.chat.id,
        ):
            await llm_service.answer(
                telegram_chat_id=message.chat.id,
                telegram_user_id=message.from_user.id,
                telegram_username=message.from_user.username,
                telegram_message_id=message.message_id,
                text=message.text,
                message_time=message.date,
                received_at=received_at,
                message_thread_id=message.message_thread_id if message.is_topic_message else None,
            )
            await reply_delivery.send(message.chat.id, message.message_id, sender=message.from_user)
    except Exception:
        logger.exception(
            "Failed to process a user message",
            extra={
                "telegram_user_id": message.from_user.id if message.from_user else None,
                "telegram_chat_id": message.chat.id,
            },
        )
        await send_error_message(message)
    finally:
        if processing_message is not None:
            try:
                await processing_message.delete()
            except Exception:
                logger.warning(
                    "Failed to delete the processing message",
                    exc_info=True,
                    extra={"telegram_chat_id": message.chat.id},
                )


@router.message(F.chat.type == ChatType.PRIVATE)
async def unsupported_message(message: Message) -> None:
    await message.answer("Пока я принимаю только текстовые сообщения.")


@router.error()
async def unhandled_error(event: ErrorEvent, access_policy: AccessPolicy) -> bool:
    """Log unexpected handler failures and report them to the user when possible."""
    message = event.update.message
    logger.exception(
        "Unhandled error while processing an update",
        exc_info=event.exception,
        extra={
            "telegram_update_id": event.update.update_id,
            "telegram_chat_id": message.chat.id if message else None,
        },
    )

    if message is not None and message.chat.type == ChatType.PRIVATE and message.from_user:
        try:
            access_policy.require(message.from_user.id, message.from_user.username)
        except PermissionError:
            return True
        await send_error_message(message)

    return True
