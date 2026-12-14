from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from app.config import Settings


def telegram_message_key(chat_id: int, message_id: int) -> str:
    return f"telegram:{chat_id}:{message_id}"


def create_langfuse(settings: Settings) -> tuple[Langfuse, CallbackHandler]:
    public_key = settings.langfuse_public_key.get_secret_value()
    client = Langfuse(
        public_key=public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        timeout=10,
    )
    return client, CallbackHandler(public_key=public_key)
