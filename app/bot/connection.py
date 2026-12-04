import logging

from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramNetworkError
from aiogram.utils.backoff import Backoff, BackoffConfig

from app.config import Settings

logger = logging.getLogger(__name__)


def create_bot(settings: Settings) -> Bot:
    session = AiohttpSession(
        proxy=settings.telegram_proxy_url.get_secret_value() if settings.telegram_proxy_url else None,
        timeout=settings.telegram_request_timeout_seconds,
    )
    return Bot(token=settings.telegram_bot_token.get_secret_value(), session=session)


async def prepare_bot(bot: Bot) -> None:
    """Retry startup network failures before aiogram's polling retries take over."""
    backoff = Backoff(BackoffConfig(min_delay=1, max_delay=30, factor=2, jitter=0.1))
    while True:
        try:
            # Polling calls me() before its retry loop; populate the cached result here.
            await bot.me()
            await bot.delete_webhook(drop_pending_updates=False)
        except TelegramNetworkError:
            # Proxy exceptions can contain credentials, so don't log their raw text.
            logger.warning(
                "Cannot connect to Telegram Bot API. Check network/VPN or TELEGRAM_PROXY_URL. "
                "Retrying in %.1f seconds.",
                backoff.next_delay,
            )
            await backoff.asleep()
        else:
            logger.info("Telegram Bot API connection established")
            return
