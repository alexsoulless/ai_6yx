import re
from dataclasses import dataclass

from aiogram.types import MessageEntity
from telegramify_markdown import convert, split_entities

from app.models import LLMReply

TELEGRAM_MESSAGE_LIMIT = 4096
SPOILER_PATTERN = re.compile(r">!(.*?)!<", re.DOTALL)


@dataclass(frozen=True, slots=True)
class TelegramMessage:
    text: str
    entities: list[MessageEntity]


def format_llm_reply(reply: LLMReply) -> list[TelegramMessage]:
    seconds = reply.processing_time_ms / 1000
    fixed_text = SPOILER_PATTERN.sub(r"||\1||", reply.text)  # fix spoilers
    markdown = fixed_text + (
        f"\n\n{seconds:.2f} с\nЗа ответ: {reply.last_tokens} токенов\nЗа диалог: {reply.total_tokens} токенов"
    )
    text, entities = convert(markdown)

    return [
        TelegramMessage(
            text=chunk_text,
            entities=[MessageEntity(**entity.to_dict()) for entity in chunk_entities],
        )
        for chunk_text, chunk_entities in split_entities(
            text,
            entities,
            max_utf16_len=TELEGRAM_MESSAGE_LIMIT,
        )
    ]
