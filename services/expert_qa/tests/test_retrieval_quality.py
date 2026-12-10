"""Tests for dynamic pharmacological coverage and Agent sufficiency."""

import json
from pathlib import Path
import sys
from unittest.mock import patch


SERVICE_DIR = Path(__file__).resolve().parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from app.evidence_compactor import (  # noqa: E402
    assess_intent_evidence,
    compact_intent_evidence,
)
from app.qa_pipeline import _assess_agent_need  # noqa: E402
from app.search_agent import run_search_agent  # noqa: E402


def item(identifier, sentence, *, score=0.8, paper_id=None, title="Study"):
    return {
        "evidence_id": identifier,
        "edge_id": f"edge-{identifier}",
        "paper_id": paper_id or f"paper-{identifier}",
        "title": title,
        "evidence_sentence": sentence,
        "rerank_score": score,
        "confidence": "high",
        "section": "ABSTRACT",
    }


def edges(rows):
    return [
        {
            "edge_id": row["edge_id"],
            "relation": "has_pharmacological_effect",
            "tail_name": "pharmacological activity",
        }
        for row in rows
    ]


def test_broad_activity_lists_are_not_strong_experimental_results():
    cases = {
        "EVIDENCE_b95a737123271345": (
            "Artemisinin is an endoperoxide bond-containing sesquiterpene "
            "lactone showing potent antimalarial effect as well as antitumor "
            "and antivirus activities.",
            "established_activity",
            "moderate",
        ),
        "EVIDENCE_5d622cd6375bc82f": (
            "Further research showed that artemisinin not only has antimalaria "
            "pharmacological effects but also antitumor, antifibrosis, "
            "anti-inflammatory, and bactericidal effects.",
            "review",
            "supporting",
        ),
    }
    for identifier, (sentence, role, strength) in cases.items():
        assessment = assess_intent_evidence(
            "pharmacological_effect", item(identifier, sentence), {}
        )
        assert assessment["eligible"]
        assert assessment["evidence_role"] == role
        assert assessment["strength"] == strength


def test_open_question_uses_dynamic_coverage_beyond_six_rows():
    rows = [
        item("malaria", "Compound X inhibited Plasmodium and showed antimalarial activity."),
        item("virus", "Compound X inhibited viral replication and showed antiviral activity."),
        item("bacteria", "Compound X showed antibacterial activity."),
        item("fungus", "Compound X exhibited antifungal activity."),
        item("inflammation", "Compound X inhibited inflammatory signaling."),
        item("oxidant", "Compound X showed antioxidant activity."),
        item("cancer", "Compound X induced apoptosis and showed anticancer activity."),
        item("metabolic", "Compound X attenuated insulin resistance."),
    ]
    selected, stats = compact_intent_evidence(
        "pharmacological_effect",
        rows,
        edges(rows),
        question="What pharmacological activities does Compound X have?",
        max_evidence=12,
        token_budget=4000,
    )

    assert len(selected) == 8
    assert stats["question_mode"] == "open"
    assert len(stats["covered_effect_keys"]) == 8
    assert stats["selection_estimated_tokens"] <= 4000


def test_targeted_question_keeps_only_requested_effect_and_depth():
    rows = [
        item("inflammation-1", "Curcumin inhibited inflammatory signaling."),
        item("inflammation-2", "Curcumin showed anti-inflammatory activity."),
        item("virus", "Curcumin exhibited antiviral activity."),
        item("cancer", "Curcumin showed anticancer activity."),
    ]
    selected, stats = compact_intent_evidence(
        "pharmacological_effect",
        rows,
        edges(rows),
        question="What is the anti-inflammatory activity of curcumin?",
        max_evidence=10,
        token_budget=4000,
    )

    assert {row["evidence_id"] for row in selected} == {
        "inflammation-1", "inflammation-2"
    }
    assert stats["question_mode"] == "targeted"
    assert stats["target_effect_keys"] == ["anti-inflammatory"]


def test_selection_never_exceeds_token_budget():
    rows = [
        item("one", "Compound X showed antiviral activity. " + "result " * 80),
        item("two", "Compound X showed antifungal activity. " + "result " * 80),
    ]
    selected, stats = compact_intent_evidence(
        "pharmacological_effect", rows, edges(rows),
        question="What pharmacological activities does Compound X have?",
        max_evidence=10, token_budget=130,
    )

    assert len(selected) <= 1
    assert stats["selection_estimated_tokens"] <= 130


def test_final_open_coverage_prevents_unnecessary_agent_call():
    rows = [
        item("malaria", "Artemisinin inhibited Plasmodium and showed antimalarial activity."),
        item("virus", "Artemisinin inhibited viral replication and showed antiviral activity."),
    ]
    selected, compaction = compact_intent_evidence(
        "pharmacological_effect", rows, edges(rows),
        question="青蒿素具有哪些药理活性？", max_evidence=10, token_budget=2000,
    )
    stats = {"score_threshold": 0.45, "evidence_compaction": compaction}
    assessment = _assess_agent_need(
        "pharmacological_effect", selected, stats, edges(rows),
        question="青蒿素具有哪些药理活性？",
    )

    assert assessment["sufficient"]
    assert assessment["reason"] == "final_pharmacological_coverage_sufficient"
    assert set(assessment["strong_effect_keys"]) == {"antimalarial", "antiviral"}


def test_targeted_established_activity_does_not_trigger_agent():
    row = item(
        "known-malaria",
        "Artemisinin is well known for its antimalarial activity.",
        score=0.8,
    )
    selected, compaction = compact_intent_evidence(
        "pharmacological_effect", [row], edges([row]),
        question="Does artemisinin have antimalarial activity?",
        max_evidence=10, token_budget=2000,
    )
    stats = {"score_threshold": 0.45, "evidence_compaction": compaction}
    assessment = _assess_agent_need(
        "pharmacological_effect", selected, stats, edges([row]),
        question="Does artemisinin have antimalarial activity?",
    )

    assert assessment["sufficient"]
    assert assessment["strong_evidence_count"] == 0


@patch("app.search_agent.filter_evidence_by_compound_attribution")
def test_agent_stops_after_deterministic_evaluator_closes_gap(attribution):
    new_row = item("new", "Curcumin inhibited inflammatory signaling.")
    attribution.return_value = ([new_row], [], {})
    decisions = []

    def judge(_prompt):
        decisions.append(1)
        return json.dumps({
            "tool": "search_kg",
            "keywords": ["inflammation"],
            "evidence_ids": [],
            "reason": "fill targeted gap",
        })

    def evaluator(_evidence, _edges):
        selected = [dict(new_row, evidence_assessment={
            "eligible": True,
            "evidence_role": "experimental_result",
            "polarity": "positive",
            "attribution_scope": "parent_compound",
            "effect_keys": ["anti-inflammatory"],
            "strength": "strong",
            "reason": "positive_experimental_result",
        })]
        return selected, {
            "selected_count": 1,
            "evidence_compaction": {"eligible_evidence_ids": ["new"]},
            "coverage_assessment": {
                "sufficient": True,
                "strong_evidence_ids": ["new"],
            },
        }

    result = run_search_agent(
        question="Does curcumin have anti-inflammatory activity?",
        compound="Curcumin",
        intent="pharmacological_effect",
        judge=judge,
        kg_search=lambda _keywords: {"evidence": [new_row], "edges": []},
        evaluator=evaluator,
        max_rounds=2,
    )

    assert len(decisions) == 1
    assert result["agent"]["stop_reason"] == "sufficient"
    assert any(
        row.get("event") == "deterministic_coverage_sufficient"
        for row in result["agent"]["trace"]
    )
