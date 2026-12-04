from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.access import normalize_username


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    telegram_bot_token: SecretStr
    telegram_proxy_url: SecretStr | None = None
    telegram_request_timeout_seconds: float = Field(default=60, gt=0)
    gemini_api_key: SecretStr = Field(validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    driver_telegram_username: str
    admin_telegram_username: str
    gemini_model: str = "gemini-3.6-flash"
    temperature: float = Field(default=0.2, ge=0, le=2)
    polling_timeout: int = Field(default=10, gt=0)
    request_timeout_seconds: float = Field(default=120, gt=0)
    max_model_calls: int = Field(default=6, gt=0, le=30)
    max_tool_calls: int = Field(default=12, gt=0, le=100)
    db_path: Path = Path("data/freight.sqlite")
    session_timeout_seconds: int = Field(default=1800, gt=0)
    timezone: str = "Europe/Moscow"
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "http://localhost:3000"

    @field_validator("telegram_proxy_url", mode="before")
    @classmethod
    def empty_proxy_is_none(cls, value):
        return None if value == "" else value

    @field_validator("driver_telegram_username", "admin_telegram_username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        return normalize_username(value)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as error:
            raise ValueError("Укажите часовой пояс IANA, например Europe/Moscow") from error
        return value

    @model_validator(mode="after")
    def validate_access(self) -> "Settings":
        if self.driver_telegram_username == self.admin_telegram_username:
            raise ValueError("Водитель и администратор должны иметь разные Telegram username")
        if bool(self.langfuse_public_key) != bool(self.langfuse_secret_key):
            raise ValueError("LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY задаются вместе")
        return self
