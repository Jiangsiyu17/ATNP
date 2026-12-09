"""Dependency-free mock tests for the provider-neutral model client.

These tests deliberately replace requests and the surrounding ATNP modules so
they can run before the knowledge databases and the full Python environment are
restored. No network request is made.
"""

from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
import types
import unittest
from unittest.mock import Mock


MODULE_PATH = Path(__file__).resolve().parents[1] / "app" / "model_client.py"
ENVIRONMENT_KEYS = {
    "ATNP_LLM_BASE_URL",
    "ATNP_LLM_API_KEY",
    "ATNP_LLM_MODEL",
    "ATNP_LLM_CHAT_PATH",
    "ATNP_LLM_MODELS_PATH",
    "ATNP_LLM_TIMEOUT_SECONDS",
    "ATNP_LLM_CONNECT_TIMEOUT_SECONDS",
    "ATNP_LLM_MAX_CONCURRENCY",
    "ATNP_LLM_CONCURRENCY_WAIT_SECONDS",
    "ATNP_LLM_MODEL_DISCOVERY",
    "ATNP_LLM_HEALTHCHECK_MODE",
    "ATNP_LLM_ALLOWED_MODELS",
    "ATNP_LLM_ENABLE_THINKING",
    "ATNP_LLM_MAX_PRICED_INPUT_TOKENS",
    "ATNP_QUEUE_MAX_RUNNING",
    "VLLM_BASE_URL",
    "VLLM_API_KEY",
    "VLLM_MODEL",
}


class FakeTimeout(Exception):
    pass


class FakeRequestException(Exception):
    pass


class FakeResponse:
    def __init__(self, data=None, status_code=200, error=None, headers=None):
        self.data = data
        self.status_code = status_code
        self.error = error
        self.headers = headers or {}

    def raise_for_status(self):
        if self.error is not None:
            raise self.error

    def json(self):
        if isinstance(self.data, BaseException):
            raise self.data
        return self.data


def load_client(environment=None):
    environment = environment or {}
    old_environment = {key: os.environ.get(key) for key in ENVIRONMENT_KEYS}
    for key in ENVIRONMENT_KEYS:
        os.environ.pop(key, None)
    os.environ.update(environment)

    captured_spans = []
    performance = types.ModuleType("app.performance")

    @contextmanager
    def model_span(**metadata):
        captured_spans.append(metadata)
        yield metadata

    performance.model_span = model_span
    request_queue = types.ModuleType("app.request_queue")
    request_queue.check_cancelled = Mock()
    budget = types.ModuleType("app.budget")

    class DisabledBudgetConfig:
        enabled = False

        @classmethod
        def from_environment(cls):
            return cls()

    class DisabledBudgetManager:
        def __init__(self, config):
            raise AssertionError("disabled budget manager must not be created")

    class BudgetError(Exception):
        pass

    class BudgetUnavailableError(BudgetError):
        pass

    budget.BudgetConfig = DisabledBudgetConfig
    budget.BudgetError = BudgetError
    budget.BudgetManager = DisabledBudgetManager
    budget.BudgetUnavailableError = BudgetUnavailableError
    budget.conservative_input_token_estimate = (
        lambda text, overhead_tokens=32: len(text.encode("utf-8")) + overhead_tokens
    )
    provider_errors = types.ModuleType("app.provider_errors")

    class NonRetryableModelError(RuntimeError):
        pass

    class ModelInputLimitError(NonRetryableModelError):
        pass

    class ProviderPolicyError(NonRetryableModelError):
        pass

    provider_errors.NonRetryableModelError = NonRetryableModelError
    provider_errors.ModelInputLimitError = ModelInputLimitError
    provider_errors.ProviderPolicyError = ProviderPolicyError
    requests = types.ModuleType("requests")
    requests.Timeout = FakeTimeout
    requests.RequestException = FakeRequestException
    requests.post = Mock()
    requests.get = Mock()
    app_package = types.ModuleType("app")
    app_package.__path__ = []

    previous_modules = {
        name: sys.modules.get(name)
        for name in (
            "app", "app.budget", "app.performance", "app.provider_errors", "app.request_queue",
            "requests",
        )
    }
    sys.modules.update({
        "app": app_package,
        "app.budget": budget,
        "app.performance": performance,
        "app.provider_errors": provider_errors,
        "app.request_queue": request_queue,
        "requests": requests,
    })
    try:
        module_name = "model_client_under_test_" + str(id(requests))
        spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, requests, captured_spans, previous_modules, old_environment
    except Exception:
        restore_test_state(previous_modules, old_environment)
        raise


def restore_test_state(previous_modules, old_environment):
    for name, previous in previous_modules.items():
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    for key in ENVIRONMENT_KEYS:
        os.environ.pop(key, None)
    for key, value in old_environment.items():
        if value is not None:
            os.environ[key] = value


class ModelClientMockTests(unittest.TestCase):
    def load(self, environment=None):
        loaded = load_client(environment)
        self.addCleanup(restore_test_state, loaded[3], loaded[4])
        return loaded[:3]

    def test_normal_response_request_and_usage_are_preserved(self):
        client, requests, spans = self.load({
            "ATNP_LLM_BASE_URL": "https://example.invalid/openai",
            "ATNP_LLM_API_KEY": "test-secret",
            "ATNP_LLM_MODEL": "test-model",
            "ATNP_LLM_ALLOWED_MODELS": "test-model,other-model",
            "ATNP_LLM_CONNECT_TIMEOUT_SECONDS": "4",
        })
        usage = {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
            "prompt_tokens_details": {"cached_tokens": 3},
        }
        requests.post.return_value = FakeResponse(
            {
                "choices": [{
                    "message": {"content": "mock answer"},
                    "finish_reason": "stop",
                }],
                "usage": usage,
            },
            headers={"x-request-id": "request-123"},
        )

        answer = client.call_llm(
            "mock prompt", temperature=0.2, max_tokens=321, timeout=37
        )

        self.assertEqual(answer, "mock answer")
        requests.post.assert_called_once()
        call = requests.post.call_args
        self.assertEqual(
            call.args[0],
            "https://example.invalid/openai/v1/chat/completions",
        )
        self.assertEqual(call.kwargs["timeout"], (4.0, 37.0))
        self.assertEqual(
            call.kwargs["headers"]["Authorization"], "Bearer test-secret"
        )
        self.assertEqual(call.kwargs["json"], {
            "model": "test-model",
            "messages": [{"role": "user", "content": "mock prompt"}],
            "temperature": 0.2,
            "max_tokens": 321,
        })
        self.assertNotIn("enable_thinking", call.kwargs["json"])
        self.assertEqual(client.get_last_response_metadata(), {
            "model": "test-model",
            "usage": usage,
            "finish_reason": "stop",
            "provider_request_id": "request-123",
        })
        self.assertEqual(spans[0]["usage"], usage)
        self.assertEqual(spans[0]["prompt_tokens"], 11)
        self.assertEqual(spans[0]["completion_tokens"], 7)
        self.assertEqual(spans[0]["total_tokens"], 18)

    def test_custom_path_timeout_concurrency_and_missing_key(self):
        client, requests, _ = self.load({
            "ATNP_LLM_BASE_URL": "https://example.invalid/v1",
            "ATNP_LLM_MODEL": "neutral-model",
            "ATNP_LLM_CHAT_PATH": "/chat/completions",
            "ATNP_LLM_TIMEOUT_SECONDS": "45",
            "ATNP_LLM_MAX_CONCURRENCY": "3",
        })
        requests.post.return_value = FakeResponse({
            "choices": [{"message": {"content": "ok"}}]
        })

        self.assertEqual(client.call_llm("prompt"), "ok")
        call = requests.post.call_args
        self.assertEqual(
            call.args[0], "https://example.invalid/v1/chat/completions"
        )
        self.assertEqual(call.kwargs["timeout"], (10.0, 45.0))
        self.assertNotIn("Authorization", call.kwargs["headers"])
        self.assertEqual(client.LLM_MAX_CONCURRENCY, 3)
        self.assertEqual(client.get_last_response_metadata()["usage"], {})

    def test_new_configuration_takes_precedence_over_legacy_vllm(self):
        client, _, _ = self.load({
            "ATNP_LLM_BASE_URL": "https://new.invalid",
            "ATNP_LLM_API_KEY": "new-key",
            "ATNP_LLM_MODEL": "new-model",
            "VLLM_BASE_URL": "http://legacy.invalid",
            "VLLM_API_KEY": "legacy-key",
            "VLLM_MODEL": "legacy-model",
        })
        self.assertEqual(client.LLM_BASE_URL, "https://new.invalid")
        self.assertEqual(client.LLM_API_KEY, "new-key")
        self.assertEqual(client.LLM_MODEL, "new-model")
        self.assertEqual(client.VLLM_MODEL, "new-model")

    def test_legacy_vllm_configuration_remains_supported(self):
        client, requests, _ = self.load({
            "VLLM_BASE_URL": "http://127.0.0.1:18000",
            "VLLM_API_KEY": "legacy-local-key",
            "VLLM_MODEL": "qwen-local",
        })
        requests.post.return_value = FakeResponse({
            "choices": [{"message": {"content": "legacy ok"}}]
        })

        self.assertEqual(client.call_llm("prompt"), "legacy ok")
        call = requests.post.call_args
        self.assertEqual(
            call.args[0], "http://127.0.0.1:18000/v1/chat/completions"
        )
        self.assertEqual(call.kwargs["json"]["model"], "qwen-local")
        self.assertEqual(
            call.kwargs["headers"]["Authorization"],
            "Bearer legacy-local-key",
        )

    def test_timeout_is_propagated_without_retry(self):
        client, requests, _ = self.load()
        requests.post.side_effect = FakeTimeout("mock timeout")

        with self.assertRaises(FakeTimeout):
            client.call_llm("prompt")
        requests.post.assert_called_once()

    def test_configured_concurrency_limit_serialises_requests(self):
        client, requests, _ = self.load({
            "ATNP_LLM_MAX_CONCURRENCY": "1",
            "ATNP_LLM_CONCURRENCY_WAIT_SECONDS": "2",
        })
        first_entered = threading.Event()
        release_first = threading.Event()
        answers = []

        def response_for_call(*args, **kwargs):
            if not first_entered.is_set():
                first_entered.set()
                release_first.wait(1)
            return FakeResponse({
                "choices": [{"message": {"content": "ok"}}]
            })

        requests.post.side_effect = response_for_call
        first = threading.Thread(target=lambda: answers.append(
            client.call_llm("first")
        ))
        second = threading.Thread(target=lambda: answers.append(
            client.call_llm("second")
        ))
        first.start()
        self.assertTrue(first_entered.wait(1))
        second.start()
        time.sleep(0.05)
        self.assertEqual(requests.post.call_count, 1)
        release_first.set()
        first.join(1)
        second.join(1)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(requests.post.call_count, 2)
        self.assertEqual(sorted(answers), ["ok", "ok"])

    def test_http_error_is_propagated_without_retry(self):
        client, requests, _ = self.load()
        requests.post.return_value = FakeResponse(
            {}, status_code=429, error=FakeRequestException("429")
        )

        with self.assertRaises(FakeRequestException):
            client.call_llm("prompt")
        requests.post.assert_called_once()

    def test_autodl_explicitly_disables_thinking(self):
        client, requests, _ = self.load({
            "ATNP_LLM_BASE_URL": "https://www.autodl.art/api/v1",
            "ATNP_LLM_MODEL": "Qwen3.5-397B-A17B",
            "ATNP_LLM_ALLOWED_MODELS": "Qwen3.5-397B-A17B",
            "ATNP_LLM_CHAT_PATH": "/chat/completions",
            "ATNP_LLM_MODELS_PATH": "/models",
            "ATNP_LLM_ENABLE_THINKING": "false",
        })
        requests.post.return_value = FakeResponse({
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        })

        self.assertEqual(client.call_llm("prompt", max_tokens=64), "ok")
        call = requests.post.call_args
        self.assertEqual(
            call.args[0],
            "https://www.autodl.art/api/v1/chat/completions",
        )
        self.assertIs(call.kwargs["json"]["enable_thinking"], False)
        self.assertEqual(call.kwargs["json"]["max_tokens"], 64)

    def test_sensitive_words_error_is_safe_and_never_retried(self):
        client, requests, _ = self.load({
            "ATNP_LLM_API_KEY": "mock-private-key",
        })
        requests.post.return_value = FakeResponse(
            {
                "error": {
                    "code": "sensitive_words_detected",
                    "message": "private provider response body",
                }
            },
            status_code=400,
            error=FakeRequestException("raw provider error"),
        )

        with self.assertRaises(client.ProviderPolicyError) as raised:
            client.call_llm("ordinary biomedical question")
        requests.post.assert_called_once()
        rendered = str(raised.exception)
        self.assertNotIn("private provider response body", rendered)
        self.assertNotIn("mock-private-key", rendered)

    def test_priced_input_limit_blocks_before_http(self):
        client, requests, _ = self.load({
            "ATNP_LLM_MAX_PRICED_INPUT_TOKENS": "64",
        })
        with self.assertRaises(client.ModelInputLimitError):
            client.call_llm("x" * 33)
        requests.post.assert_not_called()

    def test_default_128k_pricing_boundary_is_conservative(self):
        client, requests, _ = self.load()
        requests.post.return_value = FakeResponse({
            "choices": [{"message": {"content": "ok"}}]
        })
        within_limit = "x" * (128_000 - 32)

        self.assertEqual(client.call_llm(within_limit, max_tokens=1), "ok")
        with self.assertRaises(client.ModelInputLimitError):
            client.call_llm(within_limit + "x", max_tokens=1)
        requests.post.assert_called_once()
        self.assertEqual(client.LLM_MAX_PRICED_INPUT_TOKENS, 128_000)

    def test_invalid_provider_response_has_sanitised_error(self):
        client, requests, _ = self.load()
        requests.post.return_value = FakeResponse({
            "secret-provider-field": "must-not-appear"
        })

        with self.assertRaises(client.ModelResponseError) as raised:
            client.call_llm("prompt")
        self.assertNotIn("must-not-appear", str(raised.exception))
        requests.post.assert_called_once()

    def test_model_allowlist_rejects_before_http_request(self):
        client, requests, _ = self.load({
            "ATNP_LLM_MODEL": "allowed-model",
            "ATNP_LLM_ALLOWED_MODELS": "allowed-model,second-model",
        })

        with self.assertRaises(ValueError):
            client.call_llm("prompt", model="expensive-unlisted-model")
        requests.post.assert_not_called()
        self.assertEqual(
            [item["id"] for item in client.configured_model_items()],
            ["allowed-model", "second-model"],
        )

    def test_configurable_model_health_endpoint(self):
        client, requests, _ = self.load({
            "ATNP_LLM_BASE_URL": "https://example.invalid/api",
            "ATNP_LLM_MODELS_PATH": "/compatible/models",
            "ATNP_LLM_API_KEY": "health-key",
        })
        expected = {"data": [{"id": "qwen32b-atnp"}]}
        requests.get.return_value = FakeResponse(expected)

        self.assertEqual(client.check_model_server(timeout=2), expected)
        requests.get.assert_called_once_with(
            "https://example.invalid/api/compatible/models",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer health-key",
            },
            timeout=(10.0, 2.0),
        )


if __name__ == "__main__":
    unittest.main()
