import asyncio
import hashlib
import json
from datetime import UTC, date, datetime
from typing import Any
from uuid import uuid4

from app.access import Actor, Role, normalize_username
from app.models import LEGACY_TRIP_FIELD_DEFAULTS, Trip, TripFields
from app.repositories.database import Database


class TripRepository:
    def __init__(self, database: Database, driver_username: str) -> None:
        self.database = database
        self.driver_username = normalize_username(driver_username)
        self._initialized = False
        self._init_lock = asyncio.Lock()

    async def initialize(self) -> None:
        await self.database.initialize()
        async with self._init_lock:
            if self._initialized:
                return
            async with self.database.connect() as db:
                await db.execute("BEGIN IMMEDIATE")
                # The previous version supported one configured driver. Bind those
                # existing records to the configured username without losing history.
                async with db.execute(
                    "SELECT trip_id, data FROM trips WHERE driver_username IS NULL"
                ) as cursor:
                    legacy_trips = await cursor.fetchall()
                for row in legacy_trips:
                    data = json.loads(row["data"])
                    data["driver_username"] = self.driver_username
                    trip = Trip.model_validate(data)
                    data.update(trip.model_dump(mode="json"))
                    await db.execute(
                        "UPDATE trips SET driver_username = ?, data = ? WHERE trip_id = ?",
                        (self.driver_username, json.dumps(data, ensure_ascii=False), trip.trip_id),
                    )
                await db.execute(
                    """UPDATE operations SET result = json_set(result, '$.driver_username', ?)
                    WHERE json_type(result, '$.trip_id') IS NOT NULL
                        AND json_type(result, '$.driver_username') IS NULL""",
                    (self.driver_username,),
                )
                await db.commit()
            self._initialized = True

    async def save(
        self,
        *,
        actor: Actor,
        chat_id: int,
        message_id: int,
        fields: TripFields,
        trip_id: str | None = None,
    ) -> Trip:
        """Validate, save, audit and deduplicate a mutation in one transaction."""
        if actor.role != Role.ADMIN and actor.username != self.driver_username:
            raise PermissionError("Рейс недоступен.")
        updating = trip_id is not None
        if trip_id is not None and not trip_id.strip():
            raise ValueError("Укажите идентификатор рейса для изменения.")
        changes = fields.model_dump(mode="json", exclude_unset=updating)
        if not changes:
            raise ValueError("Укажите данные рейса.")
        if not updating and not any(
            value is not None and value != ""
            for name, value in changes.items()
            if name != "status"
        ):
            raise ValueError("Укажите хотя бы одно известное поле рейса.")
        await self.initialize()
        action = "update_trip" if updating else "create_trip"
        # Keep retries compatible with keys generated from the old create defaults.
        operation_changes = changes if updating else LEGACY_TRIP_FIELD_DEFAULTS | changes
        identity = json.dumps(
            [actor.user_id, chat_id, message_id, action, trip_id, operation_changes],
            sort_keys=True,
            ensure_ascii=False,
        )
        operation_key = hashlib.sha256(identity.encode()).hexdigest()
        async with self.database.connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            old: Trip | None = None
            old_json: str | None = None
            if trip_id is not None:
                async with db.execute("SELECT data FROM trips WHERE trip_id = ?", (trip_id,)) as cursor:
                    row = await cursor.fetchone()
                if row is None:
                    raise ValueError("Рейс не найден. Уточните идентификатор.")
                old_json = row[0]
                old = Trip.model_validate_json(old_json)
                self._require_access(actor, old)
            async with db.execute(
                "SELECT result FROM operations WHERE operation_key = ?",
                (operation_key,),
            ) as cursor:
                prior = await cursor.fetchone()
            if prior:
                return Trip.model_validate_json(prior[0])
            now = datetime.now(UTC)
            if old:
                data = old.model_dump()
                data.update(changes)
                data["updated_at"] = now
                if actor.role == Role.DRIVER:
                    data["driver_user_id"] = actor.user_id
                trip = Trip.model_validate(data)
            else:
                # The write transaction serializes allocation with other trip creations.
                async with db.execute("""
                    SELECT COALESCE(MAX(json_extract(data, '$.document_package_number')), 0) + 1
                    FROM trips
                """) as cursor:
                    (document_package_number,) = await cursor.fetchone()
                trip = Trip(
                    **changes,
                    trip_id=f"TR-{uuid4().hex[:12].upper()}",
                    document_package_number=document_package_number,
                    driver_username=self.driver_username,
                    driver_user_id=actor.user_id if actor.role == Role.DRIVER else None,
                    created_at=now,
                    updated_at=now,
                )
            await db.execute(
                """INSERT INTO trips (trip_id, driver_user_id, driver_username, data) VALUES (?, ?, ?, ?)
                ON CONFLICT (trip_id) DO UPDATE SET
                    driver_user_id = excluded.driver_user_id, data = excluded.data""",
                (trip.trip_id, trip.driver_user_id, trip.driver_username, trip.model_dump_json()),
            )
            await db.execute(
                "INSERT INTO operations VALUES (?, ?)",
                (operation_key, trip.model_dump_json()),
            )
            await db.execute(
                """INSERT INTO audit_log
                (user_id, role, chat_id, message_id, action, object_id, old_value, new_value, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    actor.user_id,
                    actor.role.value,
                    chat_id,
                    message_id,
                    action,
                    trip.trip_id,
                    old_json,
                    trip.model_dump_json(),
                    now.isoformat(),
                ),
            )
            await db.commit()
        return trip

    async def find(
        self,
        *,
        actor: Actor,
        trip_id: str | None = None,
        document_package_number: int | None = None,
        query: str = "",
        date_from: date | None = None,
        date_to: date | None = None,
        limit: int = 20,
        after_trip_id: str | None = None,
    ) -> list[dict[str, Any]]:
        await self.initialize()
        if date_from and date_to and date_to < date_from:
            raise ValueError("Конец периода раньше начала.")
        conditions: list[str] = []
        parameters: list[Any] = []
        if actor.role != Role.ADMIN:
            conditions.append("driver_username = ?")
            parameters.append(actor.username)
        if trip_id:
            conditions.append("trip_id = ?")
            parameters.append(trip_id)
        if document_package_number is not None:
            if not 0 < document_package_number < 2**63:
                raise ValueError("Укажите допустимый положительный номер комплекта документации.")
            conditions.append("json_extract(data, '$.document_package_number') = ?")
            parameters.append(document_package_number)
        if query.strip():
            # Unicode casefold is performed by SQLite through this local function.
            conditions.append(
                "instr(casefold(COALESCE(json_extract(data, '$.origin'), '') || ' ' || "
                "COALESCE(json_extract(data, '$.destination'), '') || ' ' || "
                "COALESCE(json_extract(data, '$.customer_name'), '')), ?) > 0"
            )
            parameters.append(query.strip().casefold())
        if date_from:
            conditions.append("json_extract(data, '$.planned_loading_date') >= ?")
            parameters.append(date_from.isoformat())
        if date_to:
            conditions.append("json_extract(data, '$.planned_loading_date') <= ?")
            parameters.append(date_to.isoformat())
        async with self.database.connect() as db:
            if after_trip_id is not None:
                async with db.execute(
                    "SELECT json_extract(data, '$.created_at') AS created_at, driver_username "
                    "FROM trips WHERE trip_id = ?",
                    (after_trip_id,),
                ) as cursor:
                    anchor = await cursor.fetchone()
                if anchor is None or (actor.role != Role.ADMIN and anchor["driver_username"] != actor.username):
                    raise ValueError("Продолжение поиска недоступно. Начните поиск заново.")
                conditions.append("(json_extract(data, '$.created_at'), trip_id) < (?, ?)")
                parameters.extend((anchor["created_at"], after_trip_id))

            where = " AND ".join(conditions) or "1 = 1"
            parameters.append(max(1, min(limit, 50)))
            await db.create_function("casefold", 1, str.casefold)
            async with db.execute(
                f"SELECT data FROM trips WHERE {where} "
                "ORDER BY json_extract(data, '$.created_at') DESC, trip_id DESC LIMIT ?",
                parameters,
            ) as cursor:
                rows = await cursor.fetchall()
        return [Trip.model_validate_json(row[0]).model_dump(mode="json") for row in rows]

    @staticmethod
    def _require_access(actor: Actor, trip: Trip) -> None:
        if actor.role != Role.ADMIN and trip.driver_username != actor.username:
            raise PermissionError("Рейс недоступен.")
