import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from app.access import Actor, Role
from app.models import LLMReply
from app.repositories.database import Database


@dataclass(frozen=True)
class Conversation:
    conversation_id: str
    is_new: bool


@dataclass(frozen=True)
class PendingReply:
    actor: Actor
    reply: LLMReply
    thread_id: int | None = None
    next_chunk: int = 0


class ConversationRepository:
    def __init__(self, database: Database, default_timeout_seconds: int = 1800) -> None:
        if default_timeout_seconds <= 0:
            raise ValueError("Таймаут должен быть положительным.")
        self.database = database
        self.default_timeout_seconds = default_timeout_seconds

    async def initialize(self) -> None:
        await self.database.initialize()
        async with self.database.connect() as db:
            await db.execute(
                "INSERT OR IGNORE INTO app_settings (key, value) VALUES ('session_timeout_seconds', ?)",
                (str(self.default_timeout_seconds),),
            )
            await db.commit()

    async def begin_message(
        self,
        chat_id: int,
        user_id: int,
        message_id: int,
        received_at: datetime,
        *,
        control: Literal["start", "reset"] | None = None,
    ) -> Conversation | None:
        """Claim delivery and update the conversation pointer atomically.

        Start and reset finish here. Ordinary messages are marked as processing
        until the reply is saved. An interrupted request is never replayed.
        """
        await self.initialize()
        now = received_at.astimezone(UTC)
        async with self.database.connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            cursor = await db.execute(
                "INSERT OR IGNORE INTO processed_messages VALUES (?, ?, ?, ?, ?)",
                (chat_id, message_id, user_id, "done" if control else "processing", now.isoformat()),
            )
            if cursor.rowcount == 0:
                return None
            # A prior uncompleted claim belongs to an interrupted process. Its
            # checkpoint can contain pending tool calls and must not be resumed.
            cursor = await db.execute(
                """UPDATE processed_messages SET status = 'interrupted'
                WHERE chat_id = ? AND user_id = ? AND message_id != ? AND status = 'processing'""",
                (chat_id, user_id, message_id),
            )
            interrupted = cursor.rowcount > 0
            async with db.execute(
                "SELECT * FROM conversation_sessions WHERE chat_id = ? AND user_id = ?",
                (chat_id, user_id),
            ) as cursor:
                row = await cursor.fetchone()
            async with db.execute(
                "SELECT value FROM app_settings WHERE key = 'session_timeout_seconds'"
            ) as cursor:
                timeout = int((await cursor.fetchone())[0])
            last = datetime.fromisoformat(row["last_user_at"]) if row else now
            is_new = control == "reset" or row is None or interrupted or (now - last).total_seconds() >= timeout
            conversation_id = self._new_id(chat_id, user_id) if is_new else row["conversation_id"]
            await db.execute(
                """INSERT INTO conversation_sessions VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (chat_id, user_id) DO UPDATE SET
                    conversation_id = excluded.conversation_id,
                    created_at = excluded.created_at, last_user_at = excluded.last_user_at""",
                (
                    chat_id,
                    user_id,
                    conversation_id,
                    now.isoformat() if is_new else row["created_at"],
                    max(now, last).isoformat(),
                ),
            )
            await db.commit()
        return Conversation(conversation_id, is_new)

    async def finish_message(
        self,
        chat_id: int,
        message_id: int,
        *,
        failed: bool = False,
        pending_reply: PendingReply | None = None,
    ) -> None:
        async with self.database.connect() as db:
            await db.execute(
                "UPDATE processed_messages SET status = ? WHERE chat_id = ? AND message_id = ?",
                ("failed" if failed else "done", chat_id, message_id),
            )
            if pending_reply is not None:
                actor = pending_reply.actor
                await db.execute(
                    """INSERT INTO pending_replies (chat_id, message_id, user_id, username, role, thread_id, reply)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        chat_id, message_id, actor.user_id, actor.username, actor.role.value,
                        pending_reply.thread_id, json.dumps(asdict(pending_reply.reply), ensure_ascii=False),
                    ),
                )
            await db.commit()

    async def find_due_replies(self) -> list[tuple[int, int]]:
        async with (
            self.database.connect() as db,
            db.execute(
                "SELECT chat_id, message_id FROM pending_replies WHERE retry_at <= ? ORDER BY chat_id, message_id",
                (datetime.now(UTC).isoformat(),),
            ) as cursor,
        ):
            return [(row["chat_id"], row["message_id"]) for row in await cursor.fetchall()]

    async def get_due_reply(self, chat_id: int, message_id: int) -> PendingReply | None:
        async with (
            self.database.connect() as db,
            db.execute(
                "SELECT * FROM pending_replies WHERE chat_id = ? AND message_id = ? AND retry_at <= ?",
                (chat_id, message_id, datetime.now(UTC).isoformat()),
            ) as cursor,
        ):
            row = await cursor.fetchone()
        if row is None:
            return None
        return PendingReply(
            actor=Actor(row["user_id"], Role(row["role"]), row["username"]),
            reply=LLMReply(**json.loads(row["reply"])),
            thread_id=row["thread_id"],
            next_chunk=row["next_chunk"],
        )

    async def advance_reply(self, chat_id: int, message_id: int, next_chunk: int | None) -> None:
        async with self.database.connect() as db:
            if next_chunk is None:
                await db.execute(
                    "DELETE FROM pending_replies WHERE chat_id = ? AND message_id = ?", (chat_id, message_id),
                )
            else:
                await db.execute(
                    "UPDATE pending_replies SET next_chunk = ? WHERE chat_id = ? AND message_id = ?",
                    (next_chunk, chat_id, message_id),
                )
            await db.commit()

    async def defer_reply(self, chat_id: int, message_id: int, retry_at: datetime) -> None:
        async with self.database.connect() as db:
            await db.execute(
                "UPDATE pending_replies SET retry_at = ? WHERE chat_id = ? AND message_id = ?",
                (retry_at.isoformat(), chat_id, message_id),
            )
            await db.commit()

    async def rotate(self, chat_id: int, user_id: int) -> str:
        """Change only the conversation pointer; never refresh last_user_at."""
        async with self.database.connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            async with db.execute(
                "SELECT conversation_id FROM conversation_sessions WHERE chat_id = ? AND user_id = ?",
                (chat_id, user_id),
            ) as cursor:
                row = await cursor.fetchone()
            if row is None:
                raise ValueError("Активный диалог не найден.")
            await db.execute(
                "UPDATE conversation_sessions SET conversation_id = ? WHERE chat_id = ? AND user_id = ?",
                (self._new_id(chat_id, user_id), chat_id, user_id),
            )
            await db.commit()
            return str(row[0])

    async def get_timeout(self) -> int:
        await self.initialize()
        async with (
            self.database.connect() as db,
            db.execute("SELECT value FROM app_settings WHERE key = 'session_timeout_seconds'") as cursor,
        ):
            return int((await cursor.fetchone())[0])

    async def set_timeout(
        self,
        seconds: int,
        *,
        actor: Actor,
        chat_id: int,
        message_id: int,
    ) -> bool:
        actor.require_admin()
        if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
            raise ValueError("Таймаут должен быть целым положительным числом секунд.")
        await self.initialize()
        now = datetime.now(UTC).isoformat()
        async with self.database.connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            cursor = await db.execute(
                "INSERT OR IGNORE INTO processed_messages VALUES (?, ?, ?, 'done', ?)",
                (chat_id, message_id, actor.user_id, now),
            )
            if cursor.rowcount == 0:
                return False
            async with db.execute(
                "SELECT value FROM app_settings WHERE key = 'session_timeout_seconds'"
            ) as cursor:
                old_value = (await cursor.fetchone())[0]
            await db.execute(
                "UPDATE app_settings SET value = ? WHERE key = 'session_timeout_seconds'",
                (str(seconds),),
            )
            await db.execute(
                """INSERT INTO audit_log
                (user_id, role, chat_id, message_id, action, object_id, old_value, new_value, created_at)
                VALUES (?, ?, ?, ?, 'set_timeout', 'session_timeout_seconds', ?, ?, ?)""",
                (
                    actor.user_id,
                    actor.role.value,
                    chat_id,
                    message_id,
                    old_value,
                    str(seconds),
                    now,
                ),
            )
            await db.commit()
        return True

    @staticmethod
    def _new_id(chat_id: int, user_id: int) -> str:
        return f"telegram:{chat_id}:{user_id}:{uuid4().hex}"
