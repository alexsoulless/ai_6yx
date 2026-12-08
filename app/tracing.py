from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from app.config import Settings


class _ProxyCallbackHandler(CallbackHandler):
    @property
    def ignore_llm(self) -> bool:
        # LiteLLM exports a generation for each provider attempt.
        return True

    @property
    def ignore_chat_model(self) -> bool:
        return True


def create_langfuse(settings: Settings) -> tuple[Langfuse, CallbackHandler]:
    public_key = settings.langfuse_public_key.get_secret_value()
    client = Langfuse(
        public_key=public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        timeout=10,
    )
    handler = _ProxyCallbackHandler if settings.litellm_proxy_langfuse else CallbackHandler
    return client, handler(public_key=public_key)
