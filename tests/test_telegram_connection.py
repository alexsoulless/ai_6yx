import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from aiogram import Bot
from aiogram.exceptions import TelegramNetworkError, TelegramUnauthorizedError
from aiogram.methods import DeleteWebhook, GetMe
from aiogram.types import User
from pydantic import ValidationError

from app.bot.connection import create_bot, prepare_bot
from app.config import Settings

TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi"
BOT_USER = User(id=123456789, is_bot=True, first_name="Test", username="test_bot")


def settings(**overrides) -> Settings:
    with patch.dict("os.environ", {}, clear=True):
        return Settings(
            _env_file=None,
            telegram_bot_token=TOKEN,
            gemini_api_key="test-key",
            langfuse_public_key="pk-lf-test",
            langfuse_secret_key="sk-lf-test",
            driver_telegram_username="test_driver",
            admin_telegram_username="test_admin",
            **overrides,
        )


class TelegramConnectionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bot = Bot(token=TOKEN)
        self.addAsyncCleanup(self.bot.session.close)
        self.get_me = self.enterContext(patch.object(self.bot, "get_me", new=AsyncMock(return_value=BOT_USER)))
        self.delete_webhook = self.enterContext(
            patch.object(self.bot, "delete_webhook", new=AsyncMock(return_value=True)),
        )
        self.sleep = self.enterContext(patch("app.bot.connection.Backoff.asleep", new_callable=AsyncMock))

    async def test_get_me_recovers_and_is_cached_for_polling(self):
        self.get_me.side_effect = [TelegramNetworkError(method=GetMe(), message="offline"), BOT_USER]
        with self.assertLogs("app.bot.connection", level="WARNING"):
            await prepare_bot(self.bot)

        self.assertEqual(self.get_me.await_count, 2)
        self.sleep.assert_awaited_once()
        self.delete_webhook.assert_awaited_once_with(drop_pending_updates=False)
        self.assertIs(await self.bot.me(), BOT_USER)
        self.assertEqual(self.get_me.await_count, 2)

    async def test_webhook_retry_keeps_pending_updates_and_cached_identity(self):
        self.delete_webhook.side_effect = [
            TelegramNetworkError(method=DeleteWebhook(), message="offline"),
            True,
        ]
        with self.assertLogs("app.bot.connection", level="WARNING"):
            await prepare_bot(self.bot)

        self.get_me.assert_awaited_once()
        self.assertEqual(self.delete_webhook.await_count, 2)
        self.assertTrue(
            all(call.kwargs == {"drop_pending_updates": False} for call in self.delete_webhook.await_args_list),
        )
        self.sleep.assert_awaited_once()

    async def test_invalid_token_fails_without_retry(self):
        self.get_me.side_effect = TelegramUnauthorizedError(method=GetMe(), message="Unauthorized")
        with self.assertRaises(TelegramUnauthorizedError):
            await prepare_bot(self.bot)

        self.get_me.assert_awaited_once()
        self.delete_webhook.assert_not_awaited()
        self.sleep.assert_not_awaited()

    async def test_waiting_for_network_can_be_cancelled_without_logging_credentials(self):
        self.get_me.side_effect = TelegramNetworkError(
            method=GetMe(), message="socks5://user:secret@127.0.0.1:1080 failed",
        )
        self.sleep.side_effect = asyncio.CancelledError
        with (
            self.assertLogs("app.bot.connection", level="WARNING") as logs,
            self.assertRaises(asyncio.CancelledError),
        ):
            await prepare_bot(self.bot)

        self.assertNotIn("secret", " ".join(logs.output))
        self.assertIn("TELEGRAM_PROXY_URL", " ".join(logs.output))
        self.get_me.assert_awaited_once()
        self.delete_webhook.assert_not_awaited()

    async def test_direct_and_proxy_sessions_use_telegram_timeout(self):
        for proxy in (None, "http://user:secret@127.0.0.1:8080", "socks5://127.0.0.1:1080"):
            with self.subTest(proxy=proxy):
                config = settings(telegram_proxy_url=proxy, telegram_request_timeout_seconds=15)
                bot = create_bot(config)
                self.addAsyncCleanup(bot.session.close)
                self.assertEqual(bot.session.proxy, proxy)
                self.assertEqual(bot.session.timeout, 15)
                self.assertEqual(bot.token, TOKEN)

    def test_empty_proxy_and_invalid_timeout_settings(self):
        self.assertIsNone(settings(telegram_proxy_url="").telegram_proxy_url)
        for timeout in (0, -1):
            with self.subTest(timeout=timeout), self.assertRaises(ValidationError):
                settings(telegram_request_timeout_seconds=timeout)


if __name__ == "__main__":
    unittest.main()
