"""Lightweight tests for rules and optional HTTP reranker integration."""

from pathlib import Path
import math
import os
import sys
import unittest
from unittest.mock import Mock, patch


SERVICE_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = SERVICE_DIR.parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from app.budget import BudgetConfigurationError  # noqa: E402
from app.dynamic_reranker import rerank_evidence  # noqa: E402
from app.neural_reranker import (  # noqa: E402
    MODEL_ID,
    REVISION,
    rerank_rows,
)
from app.request_queue import RequestCancelled  # noqa: E402
from app.reranker_config import (  # noqa: E402
    RerankerClientConfig,
    RerankerConfigurationError,
    RerankerServerConfig,
)


class FakeResponse:
    def __init__(self, data, status_code=200, error=None):
        self.data = data
        self.status_code = status_code
        self.error = error

    def raise_for_status(self):
        if self.error is not None:
            raise self.error

    def json(self):
        if isinstance(self.data, BaseException):
            raise self.data
        return self.data


def rows(count=3):
    return [
        {
            "item": {
                "evidence_id": f"E{index}",
                "edge_id": f"edge-{index}",
                "title": f"Paper {index}",
                "evidence_sentence": f"Evidence sentence {index}",
            },
            "edge": {"edge_id": f"edge-{index}"},
            "rerank_score": 1.0 - index * 0.1,
            "matched_terms": ["evidence"],
            "original_index": index,
        }
        for index in range(count)
    ]


def response_for(scores):
    return FakeResponse({
        "model": MODEL_ID,
        "revision": REVISION,
        "max_length": 384,
        "elapsed_ms": 4,
        "results": [
            {"index": index, "score": score}
            for index, score in enumerate(scores)
        ],
    })


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {
            "ATNP_RERANK_URL": "http://127.0.0.1:18081",
            "ATNP_RERANK_CONNECT_TIMEOUT_SECONDS": "3",
            "ATNP_RERANK_TIMEOUT_SECONDS": "17",
            "ATNP_RERANK_MAX_CANDIDATES": "40",
        }, clear=False)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_rules_mode_runs_without_neural_packages_or_http(self):
        evidence = [
            {
                "evidence_id": "E1",
                "edge_id": "edge-1",
                "title": "Curcumin cancer study",
                "evidence_sentence": "Curcumin inhibited cancer cell growth.",
                "confidence": "high",
            },
            {
                "evidence_id": "E2",
                "edge_id": "edge-2",
                "title": "Background",
                "evidence_sentence": "A general pharmacology observation.",
                "confidence": "medium",
            },
        ]
        edges = [
            {"edge_id": "edge-1", "relation": "inhibits", "paper_count": 2},
            {"edge_id": "edge-2", "relation": "associated_with", "paper_count": 1},
        ]
        with patch("app.neural_reranker.requests.post") as post:
            selected, stats = rerank_evidence(
                "What cancer effect does curcumin have?",
                evidence,
                edges,
                min_evidence=1,
                max_evidence=2,
                rerank_backend="rules",
            )
        self.assertTrue(selected)
        self.assertEqual(stats["reranker"]["effective_backend"], "rules")
        self.assertEqual(stats["reranker"]["status"], "disabled")
        post.assert_not_called()
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_cpu_server_and_client_configuration(self):
        server = RerankerServerConfig.from_environment({
            "ATNP_RERANK_MODEL_PATH": "/models/bge",
            "ATNP_RERANK_DEVICE": "cpu",
            "ATNP_RERANK_BATCH_SIZE": "3",
            "ATNP_RERANK_MAX_LENGTH": "256",
            "ATNP_RERANK_MAX_CANDIDATES": "24",
            "ATNP_RERANK_CPU_THREADS": "2",
            "ATNP_RERANK_CONCURRENCY": "1",
            "ATNP_RERANK_QUEUE_WAIT_SECONDS": "1.5",
        })
        self.assertEqual(server.device, "cpu")
        self.assertEqual(server.batch_size, 3)
        self.assertEqual(server.max_length, 256)
        self.assertEqual(server.max_documents, 24)
        self.assertEqual(server.cpu_threads, 2)
        self.assertEqual(server.concurrency, 1)

        client = RerankerClientConfig.from_environment({
            "ATNP_RERANK_URL": "http://localhost:19000/",
            "ATNP_RERANK_CONNECT_TIMEOUT_SECONDS": "4",
            "ATNP_RERANK_TIMEOUT_SECONDS": "21",
            "ATNP_RERANK_MAX_CANDIDATES": "24",
        })
        self.assertEqual(client.url, "http://localhost:19000")
        self.assertEqual(client.connect_timeout_seconds, 4)
        self.assertEqual(client.timeout_seconds, 21)
        self.assertEqual(client.max_candidates, 24)
        with self.assertRaises(RerankerConfigurationError):
            RerankerClientConfig.from_environment({
                "ATNP_RERANK_URL": "http://localhost:19000",
                "ATNP_RERANK_TIMEOUT_SECONDS": "NaN",
            })

    def test_neural_and_hybrid_apply_valid_scores(self):
        for backend in ("neural", "hybrid"):
            with self.subTest(backend=backend), patch(
                "app.neural_reranker.requests.post",
                return_value=response_for([0.1, 0.9, 0.5]),
            ) as post:
                output, info = rerank_rows("query", rows(), backend=backend)
            self.assertEqual(output[0]["item"]["evidence_id"], "E1")
            self.assertEqual(info["status"], "applied")
            self.assertEqual(info["effective_backend"], backend)
            self.assertIsNone(info["fallback_reason"])
            self.assertEqual(post.call_args.kwargs["timeout"], (3.0, 17.0))
            self.assertFalse(post.call_args.kwargs["allow_redirects"])

    def test_connection_failure_and_timeout_fall_back_to_rules(self):
        import requests

        cases = (
            (requests.ConnectionError("offline"), "connection_failed"),
            (requests.Timeout("slow"), "request_timeout"),
        )
        for failure, reason in cases:
            original = rows()
            with self.subTest(reason=reason), patch(
                "app.neural_reranker.requests.post", side_effect=failure
            ):
                output, info = rerank_rows("query", original, backend="hybrid")
            self.assertEqual(output, original)
            self.assertEqual(info["effective_backend"], "rules")
            self.assertEqual(info["status"], "fallback")
            self.assertEqual(info["fallback_reason"], reason)

    def test_invalid_nonfinite_or_incomplete_scores_fall_back(self):
        invalid_responses = (
            response_for([0.1, 0.2]),
            response_for([0.1, math.nan, 0.3]),
            FakeResponse({"model": MODEL_ID, "revision": REVISION, "results": "bad"}),
        )
        for response in invalid_responses:
            original = rows()
            with self.subTest(data=response.data), patch(
                "app.neural_reranker.requests.post", return_value=response
            ):
                output, info = rerank_rows("query", original, backend="neural")
            self.assertEqual(output, original)
            self.assertEqual(info["effective_backend"], "rules")
            self.assertEqual(info["fallback_reason"], "invalid_response")

    def test_candidate_tail_and_provenance_are_preserved(self):
        original = rows(4)
        with patch.dict(os.environ, {"ATNP_RERANK_MAX_CANDIDATES": "2"}), patch(
            "app.neural_reranker.requests.post",
            return_value=response_for([0.1, 0.9]),
        ):
            output, info = rerank_rows("query", original, backend="neural")
        self.assertEqual(len(output), len(original))
        self.assertEqual(
            {row["item"]["evidence_id"] for row in output},
            {row["item"]["evidence_id"] for row in original},
        )
        self.assertEqual(info["scored_count"], 2)
        self.assertEqual(info["truncated_count"], 2)
        self.assertEqual(
            [row["rerank_score"] for row in output],
            sorted(
                [row["rerank_score"] for row in output],
                reverse=True,
            ),
        )

    def test_budget_and_cancellation_control_flow_are_not_swallowed(self):
        failures = (
            BudgetConfigurationError("budget unavailable"),
            RequestCancelled(),
        )
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), patch(
                "app.neural_reranker.requests.post", side_effect=failure
            ):
                with self.assertRaises(type(failure)):
                    rerank_rows("query", rows(), backend="hybrid")

    def test_main_service_dependencies_do_not_include_neural_packages(self):
        requirements = (
            SERVICE_DIR / "requirements.txt"
        ).read_text(encoding="utf-8").casefold()
        self.assertNotIn("torch", requirements)
        self.assertNotIn("transformers", requirements)
        api_source = (SERVICE_DIR / "app" / "api.py").read_text(encoding="utf-8")
        self.assertNotIn("reranker_server", api_source)

    def test_cpu_deployment_defaults_to_rules(self):
        start_script = (
            REPOSITORY_ROOT / "deploy" / "start_expert_qa_api.sh"
        ).read_text(encoding="utf-8")
        environment_example = (
            REPOSITORY_ROOT / "deploy" / "expert-qa.env.example"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'ATNP_RERANK_BACKEND="${ATNP_RERANK_BACKEND:-rules}"',
            start_script,
        )
        self.assertIn("ATNP_RERANK_BACKEND=rules", environment_example)

    def test_frontend_disables_only_daily_budget_retry(self):
        source = (
            REPOSITORY_ROOT / "web" / "static" / "js" / "expert-qa.js"
        ).read_text(encoding="utf-8")
        self.assertIn("els.retry.hidden = dailyBudgetExhausted", source)
        self.assertIn("els.retry.hidden = false", source)
        self.assertIn("daily_api_budget_exhausted", source)
        self.assertNotIn("setInterval", source)


if __name__ == "__main__":
    unittest.main()
