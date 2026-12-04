import asyncio
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4
from zoneinfo import ZoneInfo

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph.state import CompiledStateGraph

from app.access import AccessPolicy
from app.llm.prompts import PROMPT_VERSION
from app.models import LLMReply
from app.repositories import ConversationRepository
from app.repositories.conversations import Conversation, PendingReply

_FAILURE_DESCRIPTIONS = {
    "LLM_ERROR": "Обработка завершилась ошибкой до отправки ответа.",
    "TIMEOUT": "Истекло время ожидания ответа модели.",
    "INTERRUPTED": "Обработка запроса прервалась до отправки ответа.",
}


class LLMService(Protocol):
    async def answer(
        self,
        *,
        telegram_chat_id: int,
        telegram_user_id: int,
        telegram_username: str | None,
        telegram_message_id: int,
        text: str,
        message_time: datetime,
        received_at: datetime | None = None,
        message_thread_id: int | None = None,
    ) -> LLMReply | None: ...


def create_gemini_model(
    *,
    api_key: str,
    model: str,
    temperature: float,
    timeout: float = 120,
) -> BaseChatModel:
    return ChatGoogleGenerativeAI(
        model=model,
        api_key=api_key,
        temperature=temperature,
        timeout=timeout,
        max_retries=3,  # The Gemini SDK counts the initial request as an attempt.
        thinking_level="low" if model.removeprefix("models/") == "gemini-3.6-flash" else None,
    )


def _used_tokens(messages: Sequence[AnyMessage]) -> int:
    return sum(
        int((message.usage_metadata or {}).get("total_tokens", 0))
        for message in messages
        if isinstance(message, AIMessage)
    )


class AgentService:
    def __init__(
        self,
        *,
        agent: CompiledStateGraph,
        conversations: ConversationRepository,
        access: AccessPolicy,
        timezone_name: str = "Europe/Moscow",
        timeout: float = 120,
        max_model_calls: int = 6,
        callbacks: Sequence[BaseCallbackHandler] = (),
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._agent = agent
        self._conversations = conversations
        self._access = access
        self._timezone = ZoneInfo(timezone_name)
        self._timeout = timeout
        self._recursion_limit = 2 * max_model_calls + 3
        self._callbacks = list(callbacks)
        self._now = now
        self._user_locks: dict[int, asyncio.Lock] = {}

    async def answer(
        self,
        *,
        telegram_chat_id: int,
        telegram_user_id: int,
        telegram_username: str | None,
        telegram_message_id: int,
        text: str,
        message_time: datetime,
        received_at: datetime | None = None,
        message_thread_id: int | None = None,
    ) -> LLMReply | None:
        actor = self._access.require(telegram_user_id, telegram_username)
        if not text.strip():
            raise ValueError("Сообщение не должно быть пустым.")
        received_at = received_at or self._now()
        local_message_time = message_time.astimezone(self._timezone).isoformat()
        async with self._lock_for(telegram_user_id):
            conversation = await self._conversations.begin_message(
                telegram_chat_id,
                actor.user_id,
                telegram_message_id,
                received_at,
                text=text,
                message_time=local_message_time,
            )
            if conversation is None:
                return None
            started = time.perf_counter()
            session_id = conversation.conversation_id.split("/", 1)[0].rsplit(":", 1)[-1]
            config = RunnableConfig(
                callbacks=self._callbacks,
                recursion_limit=self._recursion_limit,
                configurable={
                    "thread_id": conversation.conversation_id,
                    "telegram_user_id": actor.user_id,
                    "telegram_username": actor.username,
                    "telegram_chat_id": telegram_chat_id,
                    "telegram_message_id": telegram_message_id,
                    "role": actor.role.value,
                    "message_time": local_message_time,
                    "timezone": str(self._timezone),
                },
                metadata={
                    "langfuse_session_id": session_id,
                    "langfuse_user_id": str(actor.user_id),
                    "telegram_username": actor.username,
                    "prompt_version": PROMPT_VERSION,
                },
                run_name="freight-assistant",
            )
            try:
                history, previous_tokens = await self._prepare_history(
                    conversation, config, telegram_chat_id, telegram_message_id,
                )
                async with asyncio.timeout(self._timeout):
                    result = await self._agent.ainvoke(
                        {
                            "messages": [*history, HumanMessage(content=text)],
                            "model_calls": 0,
                            "tool_calls": 0,
                        },
                        config=config,
                    )
                messages = result["messages"]
                last = messages[-1]
                if not isinstance(last, AIMessage) or not last.text:
                    raise RuntimeError("Модель не вернула текстовый ответ.")
                total_tokens = _used_tokens(messages)
                reply = LLMReply(
                    text=last.text,
                    processing_time_ms=round((time.perf_counter() - started) * 1000),
                    total_tokens=total_tokens,
                    last_tokens=max(0, total_tokens - previous_tokens),
                )
                committed = await self._conversations.finish_message(
                    telegram_chat_id,
                    telegram_message_id,
                    pending_reply=PendingReply(actor, reply, message_thread_id),
                    conversation_id=conversation.conversation_id,
                    checkpoint_thread_id=config.get("configurable", {})["thread_id"],
                )
                return reply if committed else None
            except asyncio.CancelledError:
                await self._conversations.fail_message(telegram_chat_id, telegram_message_id, "INTERRUPTED")
                raise
            except Exception as error:
                code = "TIMEOUT" if isinstance(error, TimeoutError) else "LLM_ERROR"
                await self._conversations.fail_message(telegram_chat_id, telegram_message_id, code)
                raise

    async def _prepare_history(
        self, conversation: Conversation, config: RunnableConfig, chat_id: int, message_id: int,
    ) -> tuple[list[AnyMessage], int]:
        unanswered = conversation.unanswered
        checkpoint_id = unanswered[0].checkpoint_id if unanswered else None
        configurable = config.get("configurable", {})
        messages: list[AnyMessage] = []
        # An empty ID records a previously verified empty history. NULL means no run started yet.
        if checkpoint_id != "":
            read_configurable = {"thread_id": conversation.conversation_id}
            if checkpoint_id is not None:
                read_configurable["checkpoint_id"] = checkpoint_id
            previous = await self._agent.aget_state(RunnableConfig(configurable=read_configurable))
            messages = list(previous.values.get("messages", []))
            if checkpoint_id is None:
                await self._conversations.remember_checkpoint(
                    chat_id,
                    unanswered[0].message_id if unanswered else message_id,
                    previous.config.get("configurable", {}).get("checkpoint_id") or "",
                )
        previous_tokens = _used_tokens(messages)
        if not unanswered:
            return [], previous_tokens

        # A fresh execution thread receives the last safe transcript, never pending graph tasks.
        session_thread = conversation.conversation_id.split("/", 1)[0]
        configurable["thread_id"] = f"{session_thread}/{uuid4().hex}"
        for turn in unanswered:
            description = _FAILURE_DESCRIPTIONS[turn.failure_code]
            messages.extend((
                HumanMessage(content=turn.text),
                AIMessage(content=(
                    f"[Служебная отметка: LLM не ответила на сообщение от {turn.message_time}. "
                    f"{turn.failure_code}. {description}]"
                )),
            ))
        return messages, previous_tokens

    def _lock_for(self, user_id: int) -> asyncio.Lock:
        return self._user_locks.setdefault(user_id, asyncio.Lock())
