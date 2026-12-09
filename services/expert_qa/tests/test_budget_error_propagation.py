"""Dependency-light tests for budget error propagation and public contracts."""

from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock


SERVICE_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVICE_DIR.parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from app.budget import (  # noqa: E402
    BudgetConfigurationError,
    BudgetExceededError,
)
from app.budget_errors import (  # noqa: E402
    BUDGET_SERVICE_UNAVAILABLE_CODE,
    DAILY_BUDGET_EXHAUSTED_CODE,
    public_budget_error,
    public_budget_sse_error,
)
from app.provider_errors import (  # noqa: E402
    MODEL_CONTENT_REJECTED_CODE,
    ProviderPolicyError,
    public_model_error,
    public_model_sse_error,
)
from app.claim_validator import validate_answer_claims  # noqa: E402
from app.relation_multihop import verify_compound_relations  # noqa: E402
from app.search_agent import run_search_agent  # noqa: E402
from app.task_router import route_question  # noqa: E402


RESET_AT = datetime(2026, 12, 10, tzinfo=timezone(timedelta(hours=8)))


def exhausted():
    return BudgetExceededError(
        requested_micros=10,
        remaining_micros=1,
        budget_day="2026-12-09",
        next_reset_at=RESET_AT,
    )


class BudgetPropagationTests(unittest.TestCase):
    def test_public_http_429_payload_is_stable_and_safe(self):
        status, payload = public_budget_error(exhausted())
        self.assertEqual(status, 429)
        self.assertEqual(payload["code"], DAILY_BUDGET_EXHAUSTED_CODE)
        self.assertFalse(payload["retryable"])
        self.assertEqual(payload["reset_at"], "2026-12-10T00:00:00+08:00")
        encoded = json.dumps(payload)
        for secret in ("sqlite", "API key", "micro-CNY", "provider"):
            self.assertNotIn(secret, encoded)

    def test_public_http_503_is_not_reported_as_exhaustion(self):
        status, payload = public_budget_error(
            BudgetConfigurationError("private database path")
        )
        self.assertEqual(status, 503)
        self.assertEqual(payload["code"], BUDGET_SERVICE_UNAVAILABLE_CODE)
        self.assertFalse(payload["retryable"])
        self.assertNotIn("reset_at", payload)
        self.assertNotIn("private database path", json.dumps(payload))

    def test_sse_error_after_start_is_structured_and_not_a_result(self):
        payload = public_budget_sse_error(exhausted(), "req_test")
        self.assertEqual(payload["request_id"], "req_test")
        self.assertEqual(payload["status_code"], 429)
        self.assertEqual(payload["code"], DAILY_BUDGET_EXHAUSTED_CODE)
        self.assertFalse(payload["retryable"])
        self.assertIn("reset_at", payload)
        self.assertNotIn("answer", payload)
        self.assertNotIn("status", payload)

    def test_search_agent_propagates_without_retry_or_fallback(self):
        judge = Mock(side_effect=exhausted())
        kg_search = Mock(return_value={"edges": [], "evidence": []})
        with self.assertRaises(BudgetExceededError):
            run_search_agent(
                question="What does curcumin target?",
                compound="Curcumin",
                intent="mechanism",
                judge=judge,
                kg_search=kg_search,
                max_rounds=2,
                max_recovery_attempts=2,
            )
        judge.assert_called_once()
        kg_search.assert_not_called()

    def test_multihop_relation_judge_propagates_budget_error(self):
        judge = Mock(side_effect=exhausted())
        row = {
            "compound": "Curcumin",
            "linked_relation": "targets",
            "linked_entity": "STAT3",
            "linked_entity_type": "Gene",
            "title": "Mock title",
            "evidence_sentence": "Curcumin inhibited STAT3.",
        }
        with self.assertRaises(BudgetExceededError):
            verify_compound_relations([row], judge)
        judge.assert_called_once()

    def test_claim_validation_propagates_instead_of_marking_unverified(self):
        judge = Mock(side_effect=exhausted())
        references = [{
            "id": "R1",
            "title": "Mock paper",
            "evidence": [{
                "evidence_id": "E1",
                "sentence": "Curcumin inhibited STAT3.",
                "relation": "targets",
                "target": "STAT3",
            }],
        }]
        with self.assertRaises(BudgetExceededError):
            validate_answer_claims(
                "Curcumin inhibits STAT3 [R1].",
                references,
                judge,
                compound="Curcumin",
            )
        judge.assert_called_once()

    def test_task_router_does_not_convert_budget_error_to_fallback(self):
        judge = Mock(side_effect=exhausted())
        with self.assertRaises(BudgetExceededError):
            route_question("What does curcumin target?", None, judge)
        judge.assert_called_once()

    def test_provider_policy_error_is_public_safe_and_non_retryable(self):
        error = ProviderPolicyError("private provider response")
        status, payload = public_model_error(error)
        self.assertEqual(status, 422)
        self.assertEqual(payload["code"], MODEL_CONTENT_REJECTED_CODE)
        self.assertFalse(payload["retryable"])
        self.assertNotIn("private provider response", json.dumps(payload))
        stream = public_model_sse_error(error, "req_policy")
        self.assertEqual(stream["status_code"], 422)
        self.assertEqual(stream["code"], MODEL_CONTENT_REJECTED_CODE)
        self.assertNotIn("answer", stream)

    def test_provider_policy_error_is_not_swallowed_or_retried(self):
        error = ProviderPolicyError("policy")
        judge = Mock(side_effect=error)
        kg_search = Mock(return_value={"edges": [], "evidence": []})
        with self.assertRaises(ProviderPolicyError):
            run_search_agent(
                question="What does curcumin target?",
                compound="Curcumin",
                intent="mechanism",
                judge=judge,
                kg_search=kg_search,
                max_rounds=2,
                max_recovery_attempts=2,
            )
        judge.assert_called_once()
        kg_search.assert_not_called()

        router = Mock(side_effect=error)
        with self.assertRaises(ProviderPolicyError):
            route_question("What does curcumin target?", None, router)
        router.assert_called_once()

        validator = Mock(side_effect=error)
        references = [{
            "id": "R1",
            "title": "Mock paper",
            "evidence": [{
                "evidence_id": "E1",
                "sentence": "Curcumin inhibited STAT3.",
                "relation": "targets",
                "target": "STAT3",
            }],
        }]
        with self.assertRaises(ProviderPolicyError):
            validate_answer_claims(
                "Curcumin inhibits STAT3 [R1].",
                references,
                validator,
                compound="Curcumin",
            )
        validator.assert_called_once()

    def test_provider_policy_frontend_and_api_contracts_are_safe(self):
        api_source = (SERVICE_DIR / "app" / "api.py").read_text(encoding="utf-8")
        frontend = (
            REPOSITORY_ROOT / "web" / "static" / "js" / "expert-qa.js"
        ).read_text(encoding="utf-8")
        self.assertIn("public_model_error", api_source)
        self.assertIn("public_model_sse_error", api_source)
        self.assertIn("model_content_rejected", frontend)
        self.assertIn("CONTENT_REJECTED_MESSAGE", frontend)
        self.assertIn("contentRejected", frontend)


class FakeJsonResponse:
    def __init__(self, data, status=200):
        self.data = data
        self.status_code = status


class FakeStreamingHttpResponse:
    def __init__(self, content, content_type=None):
        self.streaming_content = content
        self.content_type = content_type
        self.headers = {}
        self.status_code = 200

    def __setitem__(self, key, value):
        self.headers[key] = value


class FakeUpstream:
    def __init__(self, *, status_code, data=None, chunks=()):
        self.status_code = status_code
        self._data = data
        self._chunks = chunks
        self.text = ""
        self.closed = False

    def json(self):
        return self._data

    def iter_content(self, chunk_size=1024):
        yield from self._chunks

    def close(self):
        self.closed = True


def load_agent_views():
    django = types.ModuleType("django")
    django_http = types.ModuleType("django.http")
    django_http.JsonResponse = FakeJsonResponse
    django_http.StreamingHttpResponse = FakeStreamingHttpResponse
    shortcuts = types.ModuleType("django.shortcuts")
    shortcuts.render = lambda request, template: (request, template)
    decorators = types.ModuleType("django.views.decorators.csrf")
    decorators.csrf_exempt = lambda function: function
    django_views = types.ModuleType("django.views")
    django_views_decorators = types.ModuleType("django.views.decorators")
    names = {
        "django": django,
        "django.http": django_http,
        "django.shortcuts": shortcuts,
        "django.views": django_views,
        "django.views.decorators": django_views_decorators,
        "django.views.decorators.csrf": decorators,
    }
    previous = {name: sys.modules.get(name) for name in names}
    sys.modules.update(names)
    try:
        path = REPOSITORY_ROOT / "web" / "agent_views.py"
        spec = importlib.util.spec_from_file_location(
            "agent_views_budget_test", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, previous
    except BaseException:
        restore_modules(previous)
        raise


def restore_modules(previous):
    for name, value in previous.items():
        if value is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = value


class ProxyAndFrontendContractTests(unittest.TestCase):
    def setUp(self):
        self.views, self.previous = load_agent_views()

    def tearDown(self):
        restore_modules(self.previous)

    @staticmethod
    def request():
        return types.SimpleNamespace(
            method="POST",
            body=b'{}',
            headers={},
        )

    def test_django_proxy_preserves_budget_http_status_and_body(self):
        detail = {
            "code": DAILY_BUDGET_EXHAUSTED_CODE,
            "message": "safe",
            "retryable": False,
            "reset_at": "2026-12-10T00:00:00+08:00",
        }
        upstream = FakeUpstream(status_code=429, data={"detail": detail})
        self.views.requests.post = Mock(return_value=upstream)
        response = self.views.agent_chat_stream(self.request())
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.data, {"detail": detail})
        self.assertTrue(upstream.closed)

    def test_django_proxy_preserves_sse_budget_error_event(self):
        event = (
            b'event: error\n'
            b'data: {"code":"daily_api_budget_exhausted",'
            b'"retryable":false,"reset_at":"2026-12-10T00:00:00+08:00"}\n\n'
        )
        upstream = FakeUpstream(status_code=200, chunks=(event,))
        self.views.requests.post = Mock(return_value=upstream)
        response = self.views.agent_chat_stream(self.request())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(b"".join(response.streaming_content), event)
        self.assertTrue(upstream.closed)

    def test_frontend_has_safe_quota_messages_and_hides_partial_answer(self):
        source = (REPOSITORY_ROOT / "web" / "static" / "js" / "expert-qa.js").read_text(encoding="utf-8")
        self.assertIn(
            "Today's Expert Q&A service quota has been reached. Please try again tomorrow.",
            source,
        )
        self.assertIn("Service quota resets daily at 00:00 (UTC+8).", source)
        self.assertIn(
            "The Expert Q&A service is temporarily unavailable. Please try again later.",
            source,
        )
        self.assertIn("els.answer.hidden = true", source)
        self.assertNotIn("setInterval", source)

    def test_external_provider_startup_defaults_budget_to_enabled(self):
        source = (REPOSITORY_ROOT / "deploy" / "start_expert_qa_api.sh").read_text(encoding="utf-8")
        self.assertIn('BUDGET_ENABLED_DEFAULT="true"', source)
        self.assertIn('BUDGET_ENABLED_DEFAULT="false"', source)
        self.assertIn(
            'ATNP_API_BUDGET_ENABLED="${ATNP_API_BUDGET_ENABLED:-$BUDGET_ENABLED_DEFAULT}"',
            source,
        )


if __name__ == "__main__":
    unittest.main()
