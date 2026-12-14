import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.config import Settings
from app.llm.llm import create_chat_model


class ModelTracingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.exporter = InMemorySpanExporter()
        self.public_key = f"pk-lf-{uuid4()}"
        self.client = Langfuse(
            public_key=self.public_key,
            secret_key="sk-lf-test",
            tracer_provider=TracerProvider(),
            span_exporter=self.exporter,
        )
        self.addCleanup(self.client.shutdown)

    def create_model(self, *, name, config=None):
        return create_chat_model(Settings(
            _env_file=None,
            telegram_bot_token="123:unit-test",
            langfuse_public_key=self.public_key,
            langfuse_secret_key="sk-lf-test",
            driver_telegram_username="driver",
            admin_telegram_username="admin",
            litellm_api_key="mock-key",
            litellm_api_base=None,
            litellm_config=config,
            litellm_model=name,
        ))

    async def assert_traced_model(self, model, expected, **kwargs):
        callback = CallbackHandler(public_key=self.public_key)
        reply = await model.ainvoke("test", config={"callbacks": [callback]}, **kwargs)
        self.assertEqual(reply.content, "test reply")
        self.client.flush()
        spans = self.exporter.get_finished_spans()
        self.assertEqual(
            [
                span.attributes.get("langfuse.observation.model.name")
                for span in spans
                if span.attributes.get("langfuse.observation.type") == "generation"
            ],
            [expected],
        )

    async def test_generation_uses_model_reported_by_provider(self):
        model = self.create_model(name="openai/gpt-4o")
        await self.assert_traced_model(
            model, "gpt-4o-2024-08-06", mock_response=self.response("gpt-4o-2024-08-06"),
        )

    async def test_generation_uses_fallback_deployment_when_response_returns_fallback_alias(self):
        config = {
            "model_list": [
                {
                    "model_name": "primary",
                    "litellm_params": {
                        "model": "openai/gpt-4o",
                        "api_key": "mock-key",
                        "mock_response": "litellm.RateLimitError",
                    },
                },
                {
                    "model_name": "fallback",
                    "litellm_params": {
                        "model": "openai/gpt-4o-mini",
                        "api_key": "mock-key",
                        "mock_response": self.response("fallback"),
                    },
                },
            ],
            "router_settings": {"num_retries": 0, "fallbacks": [{"primary": ["fallback"]}]},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "litellm.yaml"
            path.write_text(json.dumps(config), encoding="utf-8")
            model = self.create_model(name="primary", config=path)
        with self.assertLogs("LiteLLM Router", level="INFO") as router_logs:
            await self.assert_traced_model(
                model, "openai/gpt-4o-mini",
                litellm_metadata={"session_id": "test-conversation", "message_id": "telegram:101:1", "model_call": 1},
            )
        event, = [
            json.loads(record.getMessage().removeprefix("litellm_fallback "))
            for record in router_logs.records if record.getMessage().startswith("litellm_fallback ")
        ]
        self.assertEqual(event["session_id"], "test-conversation")
        self.assertEqual(event["message_id"], "telegram:101:1")
        self.assertEqual(event["model_call"], 1)
        self.assertEqual(event["from_model"], "primary")
        self.assertEqual(event["to_model"], "fallback")
        self.assertEqual(event["outcome"], "success")
        self.assertEqual(event["trigger_status_code"], 429)

    @staticmethod
    def response(model):
        return {
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "test reply",
            }}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
