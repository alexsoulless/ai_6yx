import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._initialized = False
        self._init_lock = asyncio.Lock()

    async def initialize(self) -> None:
        async with self._init_lock:
            if self._initialized:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            async with self.connect() as db:
                await db.execute("PRAGMA journal_mode=WAL")
                await db.executescript("""
                    CREATE TABLE IF NOT EXISTS conversation_sessions (
                        chat_id INTEGER NOT NULL,
                        user_id INTEGER NOT NULL,
                        conversation_id TEXT NOT NULL UNIQUE,
                        created_at TEXT NOT NULL,
                        last_user_at TEXT NOT NULL,
                        PRIMARY KEY (chat_id, user_id)
                    );
                    CREATE TABLE IF NOT EXISTS app_settings (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS processed_messages (
                        chat_id INTEGER NOT NULL,
                        message_id INTEGER NOT NULL,
                        user_id INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (chat_id, message_id)
                    );
                    CREATE TABLE IF NOT EXISTS unanswered_messages (
                        chat_id INTEGER NOT NULL,
                        message_id INTEGER NOT NULL,
                        conversation_id TEXT NOT NULL,
                        text TEXT NOT NULL,
                        message_time TEXT NOT NULL,
                        checkpoint_id TEXT,
                        failure_code TEXT NOT NULL DEFAULT 'INTERRUPTED',
                        PRIMARY KEY (chat_id, message_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_unanswered_conversation
                        ON unanswered_messages (conversation_id);
                    CREATE TABLE IF NOT EXISTS pending_replies (
                        chat_id INTEGER NOT NULL,
                        message_id INTEGER NOT NULL,
                        user_id INTEGER NOT NULL,
                        username TEXT NOT NULL,
                        role TEXT NOT NULL,
                        thread_id INTEGER,
                        reply TEXT NOT NULL,
                        next_chunk INTEGER NOT NULL DEFAULT 0,
                        retry_at TEXT NOT NULL DEFAULT '',
                        PRIMARY KEY (chat_id, message_id)
                    );
                    CREATE TABLE IF NOT EXISTS trips (
                        trip_id TEXT PRIMARY KEY,
                        driver_user_id INTEGER,
                        driver_username TEXT,
                        data TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS operations (
                        operation_key TEXT PRIMARY KEY,
                        result TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS audit_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        chat_id INTEGER NOT NULL,
                        message_id INTEGER NOT NULL,
                        action TEXT NOT NULL,
                        object_id TEXT NOT NULL,
                        old_value TEXT,
                        new_value TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                """)
                await db.execute("BEGIN IMMEDIATE")
                async with db.execute("PRAGMA table_info(trips)") as cursor:
                    columns = {row["name"] for row in await cursor.fetchall()}
                if "driver_username" not in columns:
                    # Keep existing trips and numeric IDs when upgrading the ID-based schema.
                    await db.execute("""CREATE TABLE trips_username_migration (
                        trip_id TEXT PRIMARY KEY, driver_user_id INTEGER,
                        driver_username TEXT, data TEXT NOT NULL
                    )""")
                    await db.execute("""INSERT INTO trips_username_migration
                        SELECT trip_id, driver_user_id, NULL, data FROM trips""")
                    await db.execute("DROP TABLE trips")
                    await db.execute("ALTER TABLE trips_username_migration RENAME TO trips")
                await db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_trips_driver_username ON trips (driver_username)"
                )
                await db.execute("""
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_trips_document_package_number
                    ON trips (json_extract(data, '$.document_package_number'))
                """)
                await db.execute("""
                    WITH unnumbered AS (
                        SELECT trip_id,
                            ROW_NUMBER() OVER (
                                ORDER BY julianday(json_extract(data, '$.created_at')), rowid
                            ) + (
                                SELECT COALESCE(MAX(json_extract(data, '$.document_package_number')), 0)
                                FROM trips
                            ) AS package_number
                        FROM trips
                        WHERE json_extract(data, '$.document_package_number') IS NULL
                    )
                    UPDATE trips
                    SET data = json_set(data, '$.document_package_number', unnumbered.package_number)
                    FROM unnumbered WHERE unnumbered.trip_id = trips.trip_id
                """)
                await db.execute("""
                    UPDATE operations
                    SET result = json_set(result, '$.document_package_number',
                        json_extract(trips.data, '$.document_package_number'))
                    FROM trips
                    WHERE trips.trip_id = json_extract(result, '$.trip_id')
                        AND json_extract(result, '$.document_package_number') IS NULL
                """)
                await db.commit()
            self._initialized = True

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        async with aiosqlite.connect(self.path, timeout=10) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("PRAGMA busy_timeout=10000")
            yield db
