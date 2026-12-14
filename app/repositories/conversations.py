import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from app.access import Actor, Role
from app.models import LLMReply
from app.repositories.database import Database


@dataclass(frozen=True)
class UnansweredMessage:
    message_id: int
    text: str
    message_time: str
    checkpoint_id: str | None
    failure_code: str


@dataclass(frozen=True)
class Conversation:
    conversation_id: str
    is_new: bool
    unanswered: tuple[UnansweredMessage, ...] = ()

    @property
    def session_id(self) -> str:
        # A recovered checkpoint can use a new execution thread within the same session.
        return self.conversation_id.partition("/")[0].rsplit(":", 1)[-1]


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
        text: str | None = None,
        message_time: str | None = None,
    ) -> Conversation | None:
        """Claim delivery and update the conversation pointer atomically.

        Start and reset finish here. Ordinary messages are marked as processing
        until the reply is saved. Persist the input before invoking the graph.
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
                WHERE chat_id = ? AND user_id = ? AND message_id != ? AND status = 'processing'
                RETURNING NOT EXISTS (
                    SELECT 1 FROM unanswered_messages AS u
                    WHERE u.chat_id = processed_messages.chat_id AND u.message_id = processed_messages.message_id
                )""",
                (chat_id, user_id, message_id),
            )
            lost_input = any(record[0] for record in await cursor.fetchall())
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
            is_new = control == "reset" or row is None or lost_input or (now - last).total_seconds() >= timeout
            conversation_id = self._new_id(chat_id) if is_new else row["conversation_id"]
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
            unanswered = ()
            if text is not None:
                async with db.execute(
                    """SELECT message_id, text, message_time, checkpoint_id, failure_code
                    FROM unanswered_messages WHERE conversation_id = ? ORDER BY rowid""",
                    (conversation_id,),
                ) as cursor:
                    unanswered = tuple(UnansweredMessage(**record) for record in await cursor.fetchall())
                await db.execute(
                    """INSERT INTO unanswered_messages (chat_id, message_id, conversation_id, text, message_time)
                    VALUES (?, ?, ?, ?, ?)""",
                    (chat_id, message_id, conversation_id, text, message_time or now.isoformat()),
                )
            await db.commit()
        return Conversation(conversation_id, is_new, unanswered)

    async def remember_checkpoint(self, chat_id: int, message_id: int, checkpoint_id: str) -> None:
        """Pin the history before the first unanswered turn can write partial state."""
        async with self.database.connect() as db:
            await db.execute(
                """UPDATE unanswered_messages SET checkpoint_id = ?
                WHERE chat_id = ? AND message_id = ? AND checkpoint_id IS NULL""",
                (checkpoint_id, chat_id, message_id),
            )
            await db.commit()

    async def finish_message(
        self,
        chat_id: int,
        message_id: int,
        *,
        pending_reply: PendingReply,
        conversation_id: str,
        checkpoint_thread_id: str,
    ) -> bool:
        async with self.database.connect() as db:
            cursor = await db.execute(
                """UPDATE processed_messages SET status = 'done'
                WHERE chat_id = ? AND message_id = ? AND status = 'processing'""",
                (chat_id, message_id),
            )
            if cursor.rowcount == 0:
                return False
            actor = pending_reply.actor
            if checkpoint_thread_id != conversation_id:
                await db.execute(
                    """UPDATE conversation_sessions SET conversation_id = ?
                    WHERE chat_id = ? AND user_id = ? AND conversation_id = ?""",
                    (checkpoint_thread_id, chat_id, actor.user_id, conversation_id),
                )
            await db.execute("DELETE FROM unanswered_messages WHERE conversation_id = ?", (conversation_id,))
            await db.execute(
                """INSERT INTO pending_replies (chat_id, message_id, user_id, username, role, thread_id, reply)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    chat_id, message_id, actor.user_id, actor.username, actor.role.value,
                    pending_reply.thread_id, json.dumps(asdict(pending_reply.reply), ensure_ascii=False),
                ),
            )
            await db.commit()
        return True

    async def fail_message(self, chat_id: int, message_id: int, failure_code: str) -> None:
        async with self.database.connect() as db:
            cursor = await db.execute(
                """UPDATE processed_messages SET status = 'failed'
                WHERE chat_id = ? AND message_id = ? AND status = 'processing'""",
                (chat_id, message_id),
            )
            if cursor.rowcount:
                await db.execute(
                    "UPDATE unanswered_messages SET failure_code = ? WHERE chat_id = ? AND message_id = ?",
                    (failure_code, chat_id, message_id),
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

    @staticmethod
    def _new_id(chat_id: int) -> str:
        return f"telegram:{chat_id}:{uuid4().hex}"
