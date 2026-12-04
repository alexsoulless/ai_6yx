import asyncio
import logging
from contextlib import suppress

from aiogram import Dispatcher
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.access import AccessPolicy
from app.bot.connection import create_bot, prepare_bot
from app.bot.handlers import router
from app.bot.replies import ReplyDelivery
from app.config import Settings
from app.llm.agents import create_freight_agent
from app.llm.llm import AgentService, create_gemini_model
from app.llm.tools import create_freight_tools
from app.repositories import ConversationRepository, Database, TripRepository

logger = logging.getLogger(__name__)


def _create_langfuse(settings: Settings):
    if settings.langfuse_public_key is None:
        return None, []
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        public_key = settings.langfuse_public_key.get_secret_value()
        assert settings.langfuse_secret_key is not None
        client = Langfuse(
            public_key=public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
        )
        return client, [CallbackHandler(public_key=public_key)]
    except Exception as error:  # noqa: BLE001 - optional tracing must not stop the bot
        logger.warning("Langfuse is unavailable (%s); continuing without tracing", type(error).__name__)
        return None, []


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    settings = Settings()  # pyright: ignore[reportCallIssue]
    access = AccessPolicy(settings.driver_telegram_username, settings.admin_telegram_username)
    database = Database(settings.db_path)
    conversations = ConversationRepository(database, settings.session_timeout_seconds)
    trips = TripRepository(database, access.driver_username)
    await conversations.initialize()
    await trips.initialize()
    langfuse, callbacks = _create_langfuse(settings)
    bot = create_bot(settings)
    try:
        dispatcher = Dispatcher()
        dispatcher.include_router(router)
        model = create_gemini_model(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_model,
            temperature=settings.temperature,
            timeout=settings.request_timeout_seconds,
        )
        await prepare_bot(bot)
        async with AsyncSqliteSaver.from_conn_string(str(settings.db_path)) as checkpointer:
            agent = create_freight_agent(
                model,
                checkpointer,
                create_freight_tools(trips, access),
                max_model_calls=settings.max_model_calls,
                max_tool_calls=settings.max_tool_calls,
            )
            service = AgentService(
                agent=agent,
                conversations=conversations,
                access=access,
                timezone_name=settings.timezone,
                timeout=settings.request_timeout_seconds,
                max_model_calls=settings.max_model_calls,
                callbacks=callbacks,
            )
            reply_delivery = ReplyDelivery(bot, conversations, access)
            reply_retries = asyncio.create_task(reply_delivery.run())
            try:
                await dispatcher.start_polling(
                    bot,
                    llm_service=service,
                    conversations=conversations,
                    access_policy=access,
                    reply_delivery=reply_delivery,
                    polling_timeout=settings.polling_timeout,
                    close_bot_session=False,
                )
            finally:
                reply_retries.cancel()
                with suppress(asyncio.CancelledError):
                    await reply_retries
    finally:
        await bot.session.close()
        if langfuse is not None:
            try:
                langfuse.shutdown()
            except Exception:  # noqa: BLE001 - best-effort telemetry flush
                logger.warning("Could not flush Langfuse traces")


if __name__ == "__main__":
    asyncio.run(main())
