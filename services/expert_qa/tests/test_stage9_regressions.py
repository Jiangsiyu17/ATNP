"""Stage 9 regressions built from sanitized production log shapes.

All retrieval and model boundaries are local mocks; no paid API is used.
"""

import json
from pathlib import Path
import re
import sys
from unittest.mock import patch


SERVICE_DIR = Path(__file__).resolve().parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from app.clinical_assessment import run_clinical_assessment  # noqa: E402
from app.evidence_compactor import (  # noqa: E402
    assess_plant_source_evidence,
    compact_intent_evidence,
)
from app.qa_pipeline import _assess_agent_need, run_qa  # noqa: E402
from app.relation_multihop import (  # noqa: E402
    _seed_relation_candidates,
    run_condition_compound_target,
)
from app.retrieval_diagnostics import describe_retrieval  # noqa: E402
from app.search_agent import run_search_agent  # noqa: E402
from app.source_answer import build_source_answer  # noqa: E402


def evidence(identifier, sentence, *, compound="Compound X", title="Study", edge_id=None,
             paper_id=None, score=0.2, **extra):
    return {
        "evidence_id": identifier,
        "edge_id": edge_id or f"edge-{identifier}",
        "paper_id": paper_id or identifier,
        "title": title,
        "evidence_sentence": sentence,
        "compound": compound,
        "rerank_score": score,
        "section": "ABSTRACT",
        **extra,
    }


def source_edge(identifier, plant, relation="isolated_from", raw_names=None):
    return {
        "edge_id": f"edge-{identifier}",
        "relation": relation,
        "tail_name": plant,
        "tail_type": "Plant",
        "plant_entity": {
            "canonical_name": plant,
            "scientific_name": plant if " " in plant else None,
            "raw_names": raw_names or [],
        },
    }


@patch("app.relation_multihop.get_unambiguous_compound_terms")
@patch("app.relation_multihop._resolve_kg_entities_in_text")
def test_first_hop_target_reuse_is_exact_condition_scoped_and_rejects_purpose(
        resolve_entities, compound_terms):
    compound_terms.side_effect = lambda value: [value]
    names = {"BFAR": "T1", "HMGB1": "T2", "SENP1": "T3", "COX-2": "T4"}
    resolve_entities.side_effect = lambda text, _types: [
        {"tail_id": node_id, "tail_name": name, "tail_type": "Protein"}
        for name, node_id in names.items() if name in text
    ]
    rows = [
        evidence("bfar", "Bufalin targeting BFAR inhibits the occurrence and metastasis of GC through PI3K/AKT/mTOR signal pathway.",
                 compound="Bufalin", title="Bufalin in gastric cancer"),
        evidence("hmgb1", "Vitexin inhibits gastric cancer cell migration by downregulating the expression of HMGB1.",
                 compound="Vitexin"),
        evidence("senp1", "Either SENP1 knockdown or its pharmacological inhibition with Momordin Ic impaired gastric cancer cell proliferation.",
                 compound="Momordin Ic"),
        evidence("purpose", "Hispidulin inhibited AGS gastric adenocarcinoma cells; therefore, we aimed to establish if the mechanism is the downregulation of COX-2 expression.",
                 compound="Hispidulin", title="Hispidulin in gastric cancer"),
    ]
    accepted = []
    rejected = {}
    for row in rows:
        result, _edges, reasons = _seed_relation_candidates(
            [row], row["compound"], {"Protein"}, ["gastric cancer"])
        accepted.extend(result)
        rejected.update(reasons)
    assert {(row["compound"], row["linked_entity"]) for row in accepted} == {
        ("Bufalin", "BFAR"), ("Vitexin", "HMGB1"), ("Momordin Ic", "SENP1")
    }
    assert rejected["research_purpose_only"] == 1


@patch("app.relation_multihop.get_unambiguous_compound_terms", return_value=["Compound X"])
@patch("app.relation_multihop._resolve_kg_entities_in_text")
def test_one_first_hop_sentence_keeps_multiple_target_ids(resolve_entities, _terms):
    resolve_entities.return_value = [
        {"tail_id": "T1", "tail_name": "TARGET1", "tail_type": "Protein"},
        {"tail_id": "T2", "tail_name": "TARGET2", "tail_type": "Protein"},
    ]
    row = evidence("multi", "Compound X downregulated TARGET1 and TARGET2 in gastric cancer.")
    rows, _edges, _reasons = _seed_relation_candidates(
        [row], "Compound X", {"Protein"}, ["gastric cancer"])
    assert len(rows) == 2
    assert len({item["evidence_id"] for item in rows}) == 2
    assert {item["linked_entity_id"] for item in rows} == {"T1", "T2"}


@patch("app.relation_multihop.run_discovery")
@patch("app.relation_multihop.resolve_compound_name")
@patch("app.relation_multihop.get_unambiguous_compound_terms")
@patch("app.relation_multihop._resolve_kg_entities_in_text")
@patch("app.relation_multihop.retrieve_qa_candidates")
@patch("app.relation_multihop.search_passages")
@patch("app.relation_multihop.rerank_evidence")
def test_condition_compound_target_end_to_end_reuses_first_hop(
        rerank, passages, retrieve, resolve_entities, terms, resolve, discovery):
    first_rows = [
        evidence("A1", "Bufalin targeting BFAR inhibits the occurrence and metastasis of GC.",
                 compound="Bufalin", title="Bufalin in gastric cancer", evidence_role="experimental_result",
                 intent_groups=["pharmacological_effect"]),
        evidence("A2", "Hispidulin inhibited AGS gastric adenocarcinoma cells; we aimed to establish if this involves downregulation of COX-2.",
                 compound="Hispidulin", title="Hispidulin in gastric cancer", evidence_role="experimental_result",
                 intent_groups=["pharmacological_effect"]),
    ]
    first_edges = [
        {"edge_id": row["edge_id"], "relation": "has_antitumor_activity",
         "tail_name": "gastric cancer", "tail_type": "Disease"}
        for row in first_rows
    ]
    discovery.return_value = {
        "status": "ok", "parsed": {}, "relevant_evidence": first_rows,
        "relevant_edges": first_edges, "candidate_evidence": first_rows,
        "candidate_edges": first_edges, "references": [], "retrieval": {},
    }
    resolve.return_value = {"status": "resolved", "compound_node_ids": [1]}
    terms.side_effect = lambda value: [value]
    resolve_entities.side_effect = lambda text, _types: [
        {"tail_id": "T-BFAR", "tail_name": "BFAR", "tail_type": "Protein"}
    ] if "BFAR" in text else ([
        {"tail_id": "T-COX2", "tail_name": "COX-2", "tail_type": "Protein"}
    ] if "COX-2" in text else [])
    retrieve.return_value = {"edges": [], "evidence": []}
    passages.return_value = {"tool_status": "ok", "evidence": []}
    rerank.side_effect = lambda _question, rows, _edges, **_kwargs: (rows, {})

    def approve(prompt):
        payload = json.loads(prompt.split("\n", 1)[1])
        ids = [row["evidence_id"] for row in payload["records"]]
        return json.dumps({"supported_evidence_ids": ids})

    plan = {
        "discovery_question": "Which compounds have anti-gastric-cancer activity?",
        "discovery_plan": {"condition": {"label": "gastric cancer", "terms": ["gastric cancer"]}},
    }
    result = run_condition_compound_target(
        "Which compounds act against gastric cancer and what are their targets?",
        plan, relation_judge=approve)
    paths = {path["compound"]: path for path in result["retrieval"]["paths"]}
    assert paths["Bufalin"]["targets"][0]["name"] == "BFAR"
    assert paths["Bufalin"]["targets"][0]["reference_ids"]
    assert paths["Hispidulin"]["target_status"] == "not_found"
    compounds = result["retrieval"]["second_hop"]["compounds"]
    assert compounds["Bufalin"]["first_hop_reuse_count"] == 1
    assert compounds["Hispidulin"]["first_hop_rejection_reasons"]["research_purpose_only"] == 1


def test_explicit_plant_source_is_strong_even_with_low_rerank_score():
    row = evidence("S1", "Momordin Ic is a triterpenoid saponin derived from Kochia scoparia (L.) Schrad.",
                   compound="Momordin Ic", score=0.36)
    edge = source_edge("S1", "Kochia scoparia", "derived_from")
    assessment = assess_plant_source_evidence(row, edge)
    selected, stats = compact_intent_evidence(
        "plant_source", [row], [edge], question="What is its plant source?",
        max_evidence=3, token_budget=500)
    sufficiency = _assess_agent_need("plant_source", selected, stats, [edge])
    assert assessment["eligible"] and assessment["strength"] == "strong"
    assert selected[0]["evidence_id"] == "S1"
    assert sufficiency["sufficient"]


def test_source_answer_merges_evidenced_aliases_and_preserves_plant_part():
    plant = {"canonical_name": "Curcuma longa", "scientific_name": "Curcuma longa",
             "raw_names": ["turmeric", "Turmeric (Curcuma longa L.)"]}
    references = []
    for identifier, label in (("R1", "Curcuma longa"), ("R2", "turmeric"),
                              ("R3", "Turmeric (Curcuma longa L.)")):
        references.append({
            "id": identifier, "title": "Source", "intent_groups": ["plant_source"],
            "evidence": [{
                "sentence": f"Curcumin was isolated from the rhizome of {label}.",
                "intent_groups": ["plant_source"],
                "relations": [{"relation": "isolated_from", "target": label,
                               "plant_entity": plant}],
            }],
        })
    answer = build_source_answer(references, "en")
    assert answer.count("- ") == 1
    assert "rhizome" in answer
    assert all(f"[{identifier}]" in answer for identifier in ("R1", "R2", "R3"))


@patch("app.search_agent.INDEX_PATH")
@patch("app.search_agent.filter_evidence_by_compound_attribution")
def test_premature_finish_executes_one_controlled_search_and_stops_when_sufficient(
        attribution, index_path):
    index_path.is_file.return_value = True
    new = evidence("NEW", "Compound X was isolated from Plantus example.")
    attribution.side_effect = lambda rows, *_args, **_kwargs: (rows, [], {})
    tool_calls = []

    def evaluator(rows, _edges):
        sufficient = any(row["evidence_id"] == "NEW" for row in rows)
        selected = rows if sufficient else []
        return selected, {
            "selected_count": len(selected),
            "evidence_compaction": {"eligible_evidence_ids": [row["evidence_id"] for row in selected]},
            "coverage_assessment": {"sufficient": sufficient,
                                    "strong_evidence_ids": ["NEW"] if sufficient else []},
        }

    result = run_search_agent(
        question="Where is Compound X found?", compound="Compound X", intent="plant_source",
        judge=lambda _prompt: json.dumps({"tool": "finish", "keywords": [],
                                          "evidence_ids": [], "reason": "finished too early"}),
        kg_search=lambda _keywords: {"evidence": [], "edges": []},
        text_search=lambda _compound, keywords: (
            tool_calls.append(keywords) or {"tool_status": "ok", "evidence": [new], "edges": []}),
        evaluator=evaluator, initial_feedback={"sufficient": False}, max_rounds=2,
    )
    assert len(tool_calls) == 1
    assert result["agent"]["controlled_supplement_used"]
    assert result["agent"]["stop_reason"] == "sufficient"


@patch("app.search_agent.INDEX_PATH")
@patch("app.search_agent.filter_evidence_by_compound_attribution", return_value=([], [], {}))
def test_controlled_search_with_no_new_evidence_remains_insufficient(_attribution, index_path):
    index_path.is_file.return_value = True
    result = run_search_agent(
        question="What target is supported?", compound="Compound X", intent="target_mechanism",
        judge=lambda _prompt: json.dumps({"tool": "finish", "keywords": [],
                                          "evidence_ids": [], "reason": "no evidence"}),
        kg_search=lambda _keywords: {"evidence": [], "edges": []},
        text_search=lambda _compound, _keywords: {"tool_status": "ok", "evidence": [], "edges": []},
        evaluator=lambda _rows, _edges: ([], {
            "evidence_compaction": {"eligible_evidence_ids": []},
            "coverage_assessment": {"sufficient": False, "strong_evidence_ids": []},
        }),
        initial_feedback={"sufficient": False}, max_rounds=1,
    )
    assert result["agent"]["tool_call_count"] == 1
    assert result["agent"]["stop_reason"] == "insufficient"


@patch("app.qa_pipeline.parse_multihop_question", return_value=None)
@patch("app.qa_pipeline.parse_discovery_question", return_value=None)
@patch("app.qa_pipeline.parse_question")
def test_unknown_english_compound_uses_english_pipeline_boundary(parse, _discovery, _multihop):
    parse.return_value = {
        "compound": None, "compound_node_id": None, "compound_node_ids": [],
        "ambiguous_compound": None, "unresolved_compound_mention": "XYZ987654",
        "compound_suggestions": [], "intent": "plant_source", "intents": ["plant_source"],
        "relations": [], "keywords": [], "intent_queries": [], "query_constraints": {},
    }
    result = run_qa("What are the plant sources of XYZ987654?", call_model=False)
    assert result["status"] == "needs_clarification"
    assert result["message"].startswith("The possible compound name")
    assert not re.search(r"[\u4e00-\u9fff]", result["message"])


def test_english_no_evidence_boundary_is_not_chinese():
    result = describe_retrieval(
        [{"intent": "plant_source", "selected_count": 0}], [],
        response_language="en")
    assert result["evidence_status"] == "no_supporting_evidence"
    assert result["evidence_message"].startswith("This bounded retrieval")
    assert not re.search(r"[\u4e00-\u9fff]", result["evidence_message"])


@patch("app.clinical_assessment.assessment_condition")
@patch("app.clinical_assessment.retrieve_qa_candidates")
@patch("app.clinical_assessment.search_passages")
def test_clinical_no_evidence_has_no_empty_heading_and_is_completed(
        passages, retrieve, condition):
    condition.return_value = {"label": "gastric cancer", "terms": ["gastric cancer"]}
    retrieve.return_value = {"edges": [], "evidence": []}
    passages.return_value = {"tool_status": "ok", "evidence": []}
    parsed = {"compound": "Compound X", "compound_node_ids": [1]}
    result = run_clinical_assessment(
        "Can Compound X cure gastric cancer?", parsed, judge=lambda _prompt: "{}")
    assert result["status"] == "no_evidence"
    assert "Matching clinical-intervention evidence:" not in result["answer"]
    assert "bounded search retrieved no" in result["answer"]
    assert result["answer_coverage_validation"]["valid"]
    assert result["retrieval"]["stop_reason"] == "no_matching_clinical_evidence"
