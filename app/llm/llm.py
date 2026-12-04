import asyncio
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Protocol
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
from app.repositories.conversations import PendingReply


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
        max_retries=1,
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
        async with self._lock_for(telegram_user_id):
            conversation = await self._conversations.begin_message(
                telegram_chat_id,
                actor.user_id,
                telegram_message_id,
                received_at,
            )
            if conversation is None:
                return None
            started = time.perf_counter()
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
                    "message_time": message_time.astimezone(self._timezone).isoformat(),
                    "timezone": str(self._timezone),
                },
                metadata={
                    "session_id": conversation.conversation_id,
                    "user_id": str(actor.user_id),
                    "prompt_version": PROMPT_VERSION,
                },
                run_name="freight-assistant",
            )
            try:
                async with asyncio.timeout(self._timeout):
                    previous_state = await self._agent.aget_state(config)
                    previous_tokens = _used_tokens(previous_state.values.get("messages", []))
                    result = await self._agent.ainvoke(
                        {
                            "messages": [HumanMessage(content=text)],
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
                await self._conversations.finish_message(
                    telegram_chat_id,
                    telegram_message_id,
                    pending_reply=PendingReply(actor, reply, message_thread_id),
                )
                return reply
            except (Exception, asyncio.CancelledError):
                # Never resume a checkpoint containing unfinished tool calls after a failure.
                await self._conversations.rotate(telegram_chat_id, actor.user_id)
                await self._conversations.finish_message(
                    telegram_chat_id,
                    telegram_message_id,
                    failed=True,
                )
                raise

    def _lock_for(self, user_id: int) -> asyncio.Lock:
        return self._user_locks.setdefault(user_id, asyncio.Lock())
