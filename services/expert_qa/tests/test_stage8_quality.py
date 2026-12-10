"""Focused Stage 8 regression tests; all model and retrieval calls are local mocks."""

import json
from pathlib import Path
import sys
from unittest.mock import patch


SERVICE_DIR = Path(__file__).resolve().parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from app.claim_validator import validate_answer_claims  # noqa: E402
from app.clinical_assessment import is_clinical_extrapolation  # noqa: E402
from app.condition_resolver import match_condition_in_question  # noqa: E402
from app.evidence_compactor import compact_intent_evidence  # noqa: E402
from app.evidence_grounding import assess_compound_attribution  # noqa: E402
from app.multihop import (  # noqa: E402
    excluded_source_context,
    parse_multihop_question,
    verify_sources,
)
from app.pharmacological_evidence import (  # noqa: E402
    assess_pharmacological_evidence,
    classify_pharmacological_question,
)
from app.question_parser import detect_intents  # noqa: E402
from app.relation_multihop import (  # noqa: E402
    _explicit_target_pathway_link,
    retrieve_compound_relations,
    verify_target_pathway_pairs,
)
from app.search_agent import run_search_agent  # noqa: E402
from app.source_answer import build_source_answer, _merge_sources, _source_aliases  # noqa: E402
from app.task_router import apply_routing, direct_response  # noqa: E402


def row(identifier, sentence, **extra):
    return {
        "evidence_id": identifier,
        "edge_id": f"edge-{identifier}",
        "paper_id": extra.pop("paper_id", identifier),
        "title": extra.pop("title", "Study"),
        "evidence_sentence": sentence,
        "rerank_score": 0.9,
        "section": "ABSTRACT",
        **extra,
    }


def edge(identifier):
    return {"edge_id": f"edge-{identifier}",
            "relation": "has_pharmacological_effect", "tail_name": "effect"}


def test_directed_effects_and_mechanisms_do_not_become_open_queries():
    fibrotic = classify_pharmacological_question("青蒿素具有哪些抗纤维化作用？")
    neural = classify_pharmacological_question("青蒿素的神经保护机制是什么？")
    open_query = classify_pharmacological_question("青蒿素具有哪些药理活性？")
    assert fibrotic["mode"] == "targeted"
    assert fibrotic["target_effect_keys"] == ["antifibrotic"]
    assert neural["mode"] == "targeted"
    assert neural["target_effect_keys"] == ["neuroprotective"]
    assert open_query["mode"] == "open"


def test_single_target_question_does_not_gain_pharmacological_intent():
    intents = detect_intents("甲基泼尼松龙有哪些分子作用靶点？")
    assert "target_mechanism" in intents
    assert "pharmacological_effect" not in intents


def test_router_cannot_add_an_unrequested_intent_but_keeps_real_multi_intent():
    parsed = {"intent": "plant_source", "intents": ["plant_source", "pharmacological_effect"],
              "query_constraints": {}, "intent_queries": [], "relations": [], "keywords": []}
    route = {"status": "ok", "intents": ["plant_source", "pharmacological_effect", "toxicity"]}
    result = apply_routing(parsed, route)
    assert result["intents"] == ["plant_source", "pharmacological_effect"]
    assert route["rejected_unrequested_intents"] == ["toxicity"]


def test_disease_constraint_rejects_other_cancers_from_generation_context():
    rows = [
        row("gastric", "Curcumin inhibited growth of gastric cancer cells and showed anticancer activity."),
        row("colon", "Curcumin inhibited growth of colorectal cancer cells and showed anticancer activity."),
    ]
    constraints = {"diseases": [{"mention": "胃癌", "canonical_name": "gastric cancer",
                                  "terms": ["胃癌", "gastric cancer", "stomach cancer"]}]}
    selected, stats = compact_intent_evidence(
        "pharmacological_effect", rows, [edge("gastric"), edge("colon")],
        question="姜黄素能治愈胃癌吗？", max_evidence=5, token_budget=1000,
        query_constraints=constraints,
    )
    assert [item["evidence_id"] for item in selected] == ["gastric"]
    assert stats["disease_context_rejected_count"] == 1


def test_existing_condition_vocabulary_keeps_distinct_cancers_distinct():
    breast = match_condition_in_question("Curcumin 对乳腺癌有治疗作用吗？")
    assert len(breast) == 1
    assert "breast cancer" in breast[0]["terms"]
    assert "gastric cancer" not in breast[0]["terms"]


def test_evidence_stage_and_parent_attribution_are_explicit():
    animal = assess_pharmacological_evidence(row(
        "animal", "Curcumin inhibited tumor growth in a mouse xenograft and showed anticancer activity."))
    review = assess_pharmacological_evidence(row(
        "review", "This review summarizes antiviral and anti-inflammatory activities.",
        title="Review"))
    assert animal["study_stage"] == "animal"
    assert animal["attribution_scope"] == "parent_compound"
    assert review["evidence_role"] == "review"
    assert review["strength"] == "supporting"


@patch("app.evidence_grounding.get_unambiguous_compound_terms", return_value=["curcumin"])
def test_derivative_complex_and_probe_are_not_transferred_to_parent(_terms):
    for sentence in (
        "A metal-curcumin complex inhibited tumor growth.",
        "Curcumin glycosides showed anticancer activity.",
        "A curcumin-based fluorescent probe detected tumor cells.",
    ):
        result = assess_compound_attribution(
            {"title": "Study", "evidence_sentence": sentence}, "Curcumin",
            intent="pharmacological_effect")
        assert not result["accepted"]


def test_target_pathway_prefilter_rejects_parallel_comention_and_keeps_chain():
    linked = "Curcumin activated miR-130a, which inhibited the Wnt/beta-catenin pathway."
    parallel = "Curcumin independently regulated p53 and NF-kB signaling."
    assert _explicit_target_pathway_link(
        row("t1", linked, linked_entity="miR-130a"),
        row("p1", linked, linked_entity="Wnt/beta-catenin"),
    )
    assert not _explicit_target_pathway_link(
        row("t2", parallel, linked_entity="p53"),
        row("p2", parallel, linked_entity="NF-kB"),
    )


def test_pair_judge_never_receives_plain_comention():
    sentence = "Curcumin independently regulated p53 and NF-kB signaling."
    target = row("t", sentence, paper_id="P", compound="Curcumin",
                 linked_entity="p53", linked_entity_id="T", linked_entity_type="Gene")
    pathway = row("p", sentence, paper_id="P", compound="Curcumin",
                  linked_entity="NF-kB", linked_entity_id="W", linked_entity_type="Pathway")
    calls = []
    accepted, stats = verify_target_pathway_pairs(target and [target], [pathway],
                                                   lambda prompt: calls.append(prompt))
    assert accepted == []
    assert stats["status"] == "no_candidates"
    assert calls == []


@patch("app.multihop.resolve_compound_in_text")
def test_english_target_pathway_question_is_parsed(resolve):
    resolve.return_value = {"status": "resolved", "canonical_name": "Curcumin",
                            "compound_node_ids": [1], "mention": "curcumin"}
    plan = parse_multihop_question(
        "What are the targets of curcumin and their associated pathways?")
    assert plan["mode"] == "compound_target_pathway"


@patch("app.relation_multihop.rerank_evidence")
@patch("app.relation_multihop.search_passages")
@patch("app.relation_multihop.retrieve_qa_candidates")
@patch("app.relation_multihop.resolve_compound_name")
def test_condition_is_used_for_second_hop_and_linked_fulltext(
        resolve, retrieve, passages, rerank):
    resolve.return_value = {"status": "resolved", "compound_node_ids": [1]}
    graph_row = row("kg", "Bufalin targets PARP in gastric cancer.")
    retrieve.return_value = {"edges": [{"edge_id": graph_row["edge_id"], "tail_type": "Protein",
                                         "tail_name": "PARP", "tail_id": "T1", "relation": "targets"}],
                             "evidence": [graph_row]}
    passages.return_value = {"tool_status": "ok", "evidence": [
        row("passage:1", "Bufalin inhibited PARP in gastric cancer.", edge_id="passage:1")
    ]}
    captured = {}
    def select(question, evidence, _edges, **kwargs):
        captured.update(question=question, evidence=evidence, keywords=kwargs["keywords"])
        return evidence, {"backend": "rules"}
    rerank.side_effect = select
    rows, candidates, _edges, stats = retrieve_compound_relations(
        "Bufalin", "target", condition={"label": "gastric cancer", "terms": ["gastric cancer"]})
    assert "gastric cancer" in captured["question"]
    assert "gastric cancer" in captured["keywords"]
    assert stats["supplementary_candidate_count"] == 1
    assert any(item.get("retrieval_source") == "local_fulltext_linked_to_kg_entity"
               for item in candidates)
    assert rows


@patch("app.relation_multihop._resolve_kg_entities_in_text")
@patch("app.relation_multihop.rerank_evidence")
@patch("app.relation_multihop.search_passages")
@patch("app.relation_multihop.retrieve_qa_candidates")
@patch("app.relation_multihop.resolve_compound_name")
def test_fulltext_can_add_only_an_exact_kg_resolved_entity(
        resolve, retrieve, passages, rerank, resolve_text):
    resolve.return_value = {"status": "resolved", "compound_node_ids": [1]}
    retrieve.return_value = {"edges": [], "evidence": []}
    passages.return_value = {"tool_status": "ok", "evidence": [
        row("passage:2", "Vitexin downregulated HMGB1 and SENP1 in gastric cancer.", edge_id="passage:2")
    ]}
    resolve_text.return_value = [
        {"tail_id": "T-HMGB1", "tail_name": "HMGB1", "tail_type": "Protein"},
        {"tail_id": "T-OTHER", "tail_name": "SENP1", "tail_type": "Protein"},
    ]
    rerank.side_effect = lambda _question, evidence, _edges, **_kwargs: (evidence, {})
    selected, candidates, edges, stats = retrieve_compound_relations(
        "Vitexin", "target", condition={"label": "gastric cancer", "terms": ["gastric cancer"]})
    assert selected and candidates
    assert edges[0]["tail_name"] == "HMGB1"
    assert stats["fulltext_resolved_entity_count"] == 2
    assert len({item["evidence_id"] for item in candidates}) == 2


@patch("app.multihop.filter_evidence_by_compound_attribution")
def test_source_verifier_supports_multiple_plants_with_unique_ids(attribution):
    source = row("source", "Compound X was isolated from celery and parsley.", compound="Compound X")
    attribution.side_effect = lambda rows, *_args, **_kwargs: (
        [{**item, "compound_attribution": {"mode": "evidence_sentence"}} for item in rows], [], {})
    verified, stats = verify_sources([source], lambda _prompt: json.dumps({
        "sources": {"S1": ["celery", "parsley"]}
    }))
    assert stats["supported_count"] == 2
    assert {item["plant"] for item in verified} == {"celery", "parsley"}
    assert len({item["evidence_id"] for item in verified}) == 2


def test_non_natural_source_contexts_are_rejected():
    assert excluded_source_context(row("microbe", "Compound X was obtained by microbial transformation."))
    assert excluded_source_context(row("vendor", "Compound X was purchased from a commercial supplier."))


def test_botanical_author_suffix_merges_only_on_conservative_binomial_key():
    groups = _merge_sources([
        {"name": "Curcuma longa", "ids": {"R1"}, "aliases": _source_aliases("Curcuma longa")},
        {"name": "Curcuma longa L.", "ids": {"R2"}, "aliases": _source_aliases("Curcuma longa L.")},
        {"name": "Turmeric", "ids": {"R3"}, "aliases": _source_aliases("Turmeric")},
    ])
    assert len(groups) == 2
    assert next(group for group in groups if "R1" in group["ids"])["ids"] == {"R1", "R2"}


def test_structured_plant_aliases_merge_citations_without_a_hardcoded_map():
    plant = {"canonical_name": "Curcuma longa", "scientific_name": "Curcuma longa",
             "raw_names": ["Turmeric"]}
    references = []
    for identifier, label in (("R1", "Turmeric"), ("R2", "Curcuma longa")):
        references.append({
            "id": identifier, "title": "Source", "intent_groups": ["plant_source"],
            "evidence": [{"sentence": f"Curcumin was isolated from {label}.",
                          "intent_groups": ["plant_source"],
                          "relations": [{"relation": "isolated_from", "target": label,
                                         "plant_entity": plant}]}],
        })
    answer = build_source_answer(references, "en")
    assert answer.count("- ") == 1
    assert "[R1][R2]" in answer


def _references():
    return [{"id": "R1", "title": "Study", "intent_groups": ["pharmacological_effect"],
             "evidence": [{"evidence_id": "E1", "sentence": "Curcumin inhibited inflammation.",
                            "relations": [], "intent_groups": ["pharmacological_effect"]}]}]


def _verdict():
    return {"claim_id": "C1", "verdict": "supported",
            "supporting_reference_ids": ["R1"], "unsupported_reference_ids": [],
            "reason": "The cited sentence supports the claim."}


def test_claim_validator_recovers_safe_python_dict_without_retry():
    result = validate_answer_claims(
        "Curcumin inhibited inflammation [R1].", _references(),
        lambda _prompt: repr({"claims": [_verdict()]}), compound="Curcumin")
    assert result["supported_claims"] == 1
    assert result["format_recovered"]
    assert result["judge_attempts"] == 1


def test_claim_validator_retries_format_once_and_fails_closed():
    responses = iter(["not json", json.dumps({"claims": [_verdict()]})])
    result = validate_answer_claims(
        "Curcumin inhibited inflammation [R1].", _references(),
        lambda _prompt: next(responses), compound="Curcumin")
    assert result["supported_claims"] == 1
    assert result["judge_attempts"] == 2
    assert result["format_retry_count"] == 1


def test_agent_finish_cannot_override_deterministic_insufficiency():
    initial = row("E1", "Curcumin may affect inflammation.")
    decisions = iter([
        json.dumps({"tool": "finish", "keywords": [], "evidence_ids": ["E1"], "reason": "enough"}),
        json.dumps({"tool": "finish", "keywords": [], "evidence_ids": [], "reason": "gap remains"}),
    ])
    result = run_search_agent(
        question="Does curcumin treat inflammation?", compound="Curcumin",
        intent="pharmacological_effect", judge=lambda _prompt: next(decisions),
        kg_search=lambda _keywords: {"evidence": [], "edges": []},
        evaluator=lambda evidence, edges: ([], {"coverage_assessment": {"sufficient": False}}),
        initial_evidence=[initial], initial_eligible_ids=["E1"],
        initial_feedback={"sufficient": False}, max_rounds=0,
    )
    assert result["agent"]["stop_reason"] != "sufficient"
    assert any(item.get("event") == "insufficient_after_filter"
               for item in result["agent"]["trace"])


@patch("app.clinical_assessment.match_condition_in_question")
def test_direct_cure_question_uses_clinical_evidence_route(match):
    match.return_value = [{"mention": "胃癌", "canonical_name": "gastric cancer",
                           "terms": ["胃癌", "gastric cancer"]}]
    assert is_clinical_extrapolation("姜黄素能治愈胃癌吗？")


def test_english_boundary_message_remains_english():
    route = {"task": "out_of_scope"}
    assert direct_response(route, "en").startswith("This request")
