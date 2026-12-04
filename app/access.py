import re
from dataclasses import dataclass
from enum import StrEnum


class Role(StrEnum):
    DRIVER = "driver"
    ADMIN = "admin"


def normalize_username(value: str) -> str:
    username = value.strip().removeprefix("@").lower()
    if re.fullmatch(r"[a-z0-9_]{1,32}", username) is None:
        raise ValueError("Укажите Telegram username, например @ivan_petrov, без ссылки или пробелов.")
    return username


@dataclass(frozen=True)
class Actor:
    user_id: int
    role: Role
    username: str

    def require_admin(self) -> None:
        if self.role != Role.ADMIN:
            raise PermissionError("Действие доступно только администратору.")


@dataclass(frozen=True)
class AccessPolicy:
    driver_username: str
    admin_username: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "driver_username", normalize_username(self.driver_username))
        object.__setattr__(self, "admin_username", normalize_username(self.admin_username))
        if self.driver_username == self.admin_username:
            raise ValueError("Водитель и администратор должны иметь разные Telegram username.")

    def require(self, user_id: int, username: str | None) -> Actor:
        if type(user_id) is not int or user_id <= 0 or not isinstance(username, str):
            raise PermissionError("Доступ к боту закрыт.")
        try:
            username = normalize_username(username)
        except ValueError:
            raise PermissionError("Доступ к боту закрыт.") from None
        if username == self.driver_username:
            return Actor(user_id, Role.DRIVER, username)
        if username == self.admin_username:
            return Actor(user_id, Role.ADMIN, username)
        raise PermissionError("Доступ к боту закрыт.")
