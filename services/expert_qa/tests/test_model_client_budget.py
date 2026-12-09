"""Integration tests for the model client and persistent API budget.

All provider traffic is mocked. Set ATNP_TEST_TMPDIR to keep temporary SQLite
ledgers on the desired data volume (the local test command uses D:).
"""

from contextlib import contextmanager
from datetime import timedelta, timezone
import importlib.util
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock

from services.expert_qa.app.budget import (
    BudgetConfig,
    BudgetError,
    BudgetExceededError,
    BudgetManager,
    BudgetUnavailableError,
    MissingPriceError,
    ModelPrice,
    conservative_input_token_estimate,
)
from services.expert_qa.app import provider_errors


MODULE_PATH = Path(__file__).resolve().parents[1] / "app" / "model_client.py"
SHANGHAI_FIXED = timezone(timedelta(hours=8), "Asia/Shanghai-test")
ENVIRONMENT_KEYS = {
    "ATNP_LLM_BASE_URL",
    "ATNP_LLM_MODEL",
    "ATNP_LLM_ALLOWED_MODELS",
    "ATNP_LLM_MAX_CONCURRENCY",
    "ATNP_LLM_CONCURRENCY_WAIT_SECONDS",
    "ATNP_LLM_ENABLE_THINKING",
    "ATNP_LLM_MAX_PRICED_INPUT_TOKENS",
    "ATNP_API_BUDGET_ENABLED",
    "ATNP_API_DAILY_BUDGET_CNY",
    "ATNP_API_BUDGET_TIMEZONE",
    "ATNP_API_BUDGET_DB",
    "ATNP_API_INPUT_PRICE_CNY_PER_MILLION_TOKENS",
    "ATNP_API_OUTPUT_PRICE_CNY_PER_MILLION_TOKENS",
    "ATNP_API_MODEL_PRICES_JSON",
}


class FakeRequestException(Exception):
    pass


class FakeTimeout(FakeRequestException):
    pass


class FakeConnectionError(FakeRequestException):
    pass


class RequestCancelled(BaseException):
    pass


class FakeResponse:
    def __init__(self, data=None, status_code=200, error=None):
        self.data = data
        self.status_code = status_code
        self.error = error
        self.headers = {}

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

    performance = types.ModuleType("app.performance")

    @contextmanager
    def model_span(**metadata):
        yield metadata

    performance.model_span = model_span
    request_queue = types.ModuleType("app.request_queue")
    request_queue.check_cancelled = Mock()
    request_queue.RequestCancelled = RequestCancelled
    budget = types.ModuleType("app.budget")
    budget.BudgetConfig = BudgetConfig
    budget.BudgetError = BudgetError
    budget.BudgetManager = BudgetManager
    budget.BudgetUnavailableError = BudgetUnavailableError
    budget.conservative_input_token_estimate = conservative_input_token_estimate
    requests = types.ModuleType("requests")
    requests.RequestException = FakeRequestException
    requests.Timeout = FakeTimeout
    requests.ConnectionError = FakeConnectionError
    requests.post = Mock()
    requests.get = Mock()
    app_package = types.ModuleType("app")
    app_package.__path__ = []

    names = (
        "app", "app.budget", "app.performance", "app.provider_errors", "app.request_queue",
        "requests",
    )
    previous_modules = {name: sys.modules.get(name) for name in names}
    sys.modules.update({
        "app": app_package,
        "app.budget": budget,
        "app.performance": performance,
        "app.provider_errors": provider_errors,
        "app.request_queue": request_queue,
        "requests": requests,
    })
    try:
        module_name = "model_client_budget_test_" + str(id(requests))
        spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return (
            module, requests, request_queue, previous_modules,
            old_environment,
        )
    except BaseException:
        restore_state(previous_modules, old_environment)
        raise


def restore_state(previous_modules, old_environment):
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


class ModelClientBudgetIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp_root = os.environ.get("ATNP_TEST_TMPDIR") or None
        self.temporary_directory = tempfile.TemporaryDirectory(dir=temp_root)
        self.database_path = (
            Path(self.temporary_directory.name) / "client-budget.sqlite3"
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def load(self, environment=None):
        loaded = load_client(environment)
        self.addCleanup(restore_state, loaded[3], loaded[4])
        return loaded[:3]

    def manager(self, *, daily_micros=50_000_000, price=None):
        price = price if price is not None else ModelPrice("1", "1")
        config = BudgetConfig(
            enabled=True,
            daily_budget_micros=daily_micros,
            timezone_name="Asia/Shanghai",
            database_path=self.database_path,
            default_price=price,
            model_prices={},
        )
        return BudgetManager(config, timezone_info=SHANGHAI_FIXED)

    @staticmethod
    def response(usage=None, content="ok"):
        data = {"choices": [{"message": {"content": content}}]}
        if usage is not None:
            data["usage"] = usage
        return FakeResponse(data)

    @staticmethod
    def install_manager(client, manager):
        client._budget_manager = manager
        client._budget_manager_initialized = True

    def test_normal_reservation_and_actual_usage_settlement(self):
        client, requests, _ = self.load()
        manager = self.manager(price=ModelPrice("2", "4"))
        self.install_manager(client, manager)
        requests.post.return_value = self.response({
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        })

        self.assertEqual(client.call_llm("prompt", max_tokens=20), "ok")
        status = manager.status()
        self.assertEqual(status.consumed_micros, 40)
        self.assertEqual(status.reserved_micros, 0)
        self.assertFalse(requests.post.call_args.kwargs["allow_redirects"])

    def test_exhausted_budget_sends_no_http_request(self):
        client, requests, _ = self.load()
        self.install_manager(client, self.manager(daily_micros=1))

        with self.assertRaises(BudgetExceededError):
            client.call_llm("prompt", max_tokens=1)
        requests.post.assert_not_called()

    def test_multiple_calls_share_one_daily_ledger(self):
        client, requests, _ = self.load()
        # Each call initially reserves 258 micro-CNY, then settles to 7.
        # Two calls fit after settlement; the third reservation does not.
        manager = self.manager(daily_micros=270)
        self.install_manager(client, manager)
        requests.post.return_value = self.response({
            "prompt_tokens": 4, "completion_tokens": 3
        })

        client.call_llm("a", max_tokens=1)
        client.call_llm("b", max_tokens=1)
        self.assertEqual(manager.status().consumed_micros, 14)
        with self.assertRaises(BudgetExceededError):
            client.call_llm("c", max_tokens=1)
        self.assertEqual(requests.post.call_count, 2)

    def test_concurrent_calls_cannot_claim_the_same_budget(self):
        client, requests, _ = self.load({"ATNP_LLM_MAX_CONCURRENCY": "2"})
        # One call reserves len('x') + 256 input tokens plus one output token.
        manager = self.manager(daily_micros=258)
        self.install_manager(client, manager)
        entered = threading.Event()
        release = threading.Event()

        def delayed_response(*args, **kwargs):
            entered.set()
            release.wait(2)
            return self.response({"prompt_tokens": 1, "completion_tokens": 1})

        requests.post.side_effect = delayed_response
        results = []

        def invoke():
            try:
                client.call_llm("x", max_tokens=1)
                results.append("ok")
            except BudgetExceededError:
                results.append("exhausted")

        first = threading.Thread(target=invoke)
        second = threading.Thread(target=invoke)
        first.start()
        self.assertTrue(entered.wait(1))
        second.start()
        second.join(1)
        release.set()
        first.join(2)
        second.join(2)

        self.assertEqual(sorted(results), ["exhausted", "ok"])
        self.assertEqual(requests.post.call_count, 1)

    def test_missing_or_incomplete_usage_charges_full_reserve(self):
        for usage in (None, {"prompt_tokens": 3}):
            with self.subTest(usage=usage):
                client, requests, _ = self.load()
                manager = self.manager()
                self.install_manager(client, manager)
                requests.post.return_value = self.response(usage)
                client.call_llm("prompt", max_tokens=5)
                reservation = next(iter(self._reservations(manager)))
                self.assertEqual(reservation.status, "conservative")
                self.assertEqual(
                    reservation.charged_micros,
                    reservation.reserved_micros,
                )

    def test_timeout_disconnect_and_cancel_after_send_are_conservative(self):
        cases = (
            (FakeTimeout("timeout"), FakeTimeout),
            (FakeConnectionError("disconnect"), FakeConnectionError),
            (RequestCancelled(), RequestCancelled),
        )
        for failure, expected in cases:
            with self.subTest(expected=expected.__name__):
                client, requests, queue = self.load()
                manager = self.manager()
                self.install_manager(client, manager)
                if expected is RequestCancelled:
                    requests.post.return_value = self.response()
                    queue.check_cancelled.side_effect = [None, None, None, failure]
                else:
                    requests.post.side_effect = failure
                with self.assertRaises(expected):
                    client.call_llm("prompt", max_tokens=5)
                reservation = next(iter(self._reservations(manager)))
                self.assertEqual(reservation.status, "conservative")
                self.assertEqual(requests.post.call_count, 1)

    def test_cancel_before_send_releases_reservation(self):
        client, requests, queue = self.load()
        manager = self.manager()
        self.install_manager(client, manager)
        queue.check_cancelled.side_effect = [None, None, RequestCancelled()]

        with self.assertRaises(RequestCancelled):
            client.call_llm("prompt", max_tokens=5)
        reservation = next(iter(self._reservations(manager)))
        self.assertEqual(reservation.status, "released")
        self.assertEqual(manager.status().remaining_micros, 50_000_000)
        requests.post.assert_not_called()

    def test_malformed_response_with_usage_records_actual_charge(self):
        client, requests, _ = self.load()
        manager = self.manager()
        self.install_manager(client, manager)
        requests.post.return_value = FakeResponse({
            "usage": {"prompt_tokens": 8, "completion_tokens": 2},
            "choices": [],
        })

        with self.assertRaises(client.ModelResponseError):
            client.call_llm("prompt", max_tokens=5)
        reservation = next(iter(self._reservations(manager)))
        self.assertEqual(reservation.status, "settled")
        self.assertEqual(reservation.charged_micros, 10)

    def test_actual_cost_above_reserve_is_recorded(self):
        client, requests, _ = self.load()
        manager = self.manager(daily_micros=300)
        self.install_manager(client, manager)
        requests.post.return_value = self.response({
            "prompt_tokens": 1000, "completion_tokens": 1000
        })

        client.call_llm("x", max_tokens=1)
        reservation = next(iter(self._reservations(manager)))
        self.assertEqual(reservation.charged_micros, 2000)
        self.assertEqual(reservation.actual_output_tokens, 1000)
        self.assertIn("actual_exceeded_reservation", reservation.outcome)
        self.assertEqual(manager.status().consumed_micros, 2000)
        self.assertEqual(manager.status().overspent_micros, 1700)
        with self.assertRaises(BudgetExceededError):
            client.call_llm("second", max_tokens=1)
        self.assertEqual(requests.post.call_count, 1)

    def test_autodl_usage_uses_configured_prices(self):
        client, requests, _ = self.load()
        manager = self.manager(price=ModelPrice("1.20", "7.20"))
        self.install_manager(client, manager)
        requests.post.return_value = self.response({
            "prompt_tokens": 100,
            "completion_tokens": 20,
        })

        client.call_llm("prompt", max_tokens=64)
        reservation = next(iter(self._reservations(manager)))
        self.assertEqual(reservation.charged_micros, 264)
        self.assertEqual(reservation.actual_input_tokens, 100)
        self.assertEqual(reservation.actual_output_tokens, 20)

    def test_sensitive_words_error_is_conservatively_settled_once(self):
        client, requests, _ = self.load()
        manager = self.manager()
        self.install_manager(client, manager)
        requests.post.return_value = FakeResponse(
            {
                "error": {
                    "code": "sensitive_words_detected",
                    "message": "provider-private-message",
                }
            },
            status_code=400,
        )

        with self.assertRaises(provider_errors.ProviderPolicyError):
            client.call_llm("biomedical prompt", max_tokens=5)
        reservation = next(iter(self._reservations(manager)))
        self.assertEqual(reservation.status, "conservative")
        self.assertIn("ProviderPolicyError_after_send", reservation.outcome)
        requests.post.assert_called_once()

    def test_missing_price_configuration_blocks_http(self):
        client, requests, _ = self.load()
        config = BudgetConfig(
            enabled=True,
            daily_budget_micros=50_000_000,
            timezone_name="Asia/Shanghai",
            database_path=self.database_path,
            default_price=None,
            model_prices={},
        )
        manager = BudgetManager(config, timezone_info=SHANGHAI_FIXED)
        self.install_manager(client, manager)

        with self.assertRaises(MissingPriceError):
            client.call_llm("prompt")
        requests.post.assert_not_called()

    def test_budget_database_error_blocks_http(self):
        client, requests, _ = self.load()

        class BrokenManager:
            def reserve_for_call(self, **kwargs):
                raise sqlite3.OperationalError("mock budget database failure")

        self.install_manager(client, BrokenManager())
        with self.assertRaises(BudgetUnavailableError):
            client.call_llm("prompt")
        requests.post.assert_not_called()

    def test_disabled_budget_preserves_previous_client_behaviour(self):
        client, requests, _ = self.load({
            "ATNP_API_BUDGET_ENABLED": "false",
            "ATNP_API_BUDGET_DB": str(self.database_path),
        })
        requests.post.return_value = self.response()

        self.assertEqual(client.call_llm("prompt"), "ok")
        self.assertFalse(self.database_path.exists())
        requests.post.assert_called_once()

    def test_budget_error_never_triggers_fallback_provider_call(self):
        client, requests, _ = self.load()
        self.install_manager(client, self.manager(daily_micros=1))

        for _ in range(2):
            with self.assertRaises(BudgetExceededError):
                client.call_llm("prompt")
        requests.post.assert_not_called()

    def test_redirect_is_not_followed_and_is_conservatively_charged(self):
        client, requests, _ = self.load()
        manager = self.manager()
        self.install_manager(client, manager)
        requests.post.return_value = FakeResponse({}, status_code=307)

        with self.assertRaises(client.ModelResponseError):
            client.call_llm("prompt", max_tokens=5)
        self.assertFalse(requests.post.call_args.kwargs["allow_redirects"])
        reservation = next(iter(self._reservations(manager)))
        self.assertEqual(reservation.status, "conservative")

    @staticmethod
    def _reservations(manager):
        import sqlite3 as sqlite

        with sqlite.connect(str(manager.config.database_path)) as connection:
            identifiers = [
                row[0] for row in connection.execute(
                    "SELECT reservation_id FROM budget_reservations ORDER BY created_at"
                )
            ]
        return [manager.get_reservation(identifier) for identifier in identifiers]


if __name__ == "__main__":
    unittest.main()
