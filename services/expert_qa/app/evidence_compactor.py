"""Compact reranked evidence into a small, diverse generation context."""

import re
import unicodedata
from collections import Counter

from app.pharmacological_evidence import (
    assess_pharmacological_evidence,
    classify_pharmacological_question,
)


OBSERVED_RESULT = re.compile(
    r"\b(?:showed|demonstrated|exhibited|inhibited|reduced|increased|"
    r"induced|suppressed|improved|attenuated|downregulat(?:ed|es)|"
    r"upregulat(?:ed|es)|restored|prevented|potentiat(?:ed|es)|"
    r"blocked|activated|regulated|controlled|scaveng(?:ed|es))\b",
    re.IGNORECASE
)
INDIRECT_STUDY = re.compile(
    r"\b(?:review|perspective|overview|potential|promising|known to|"
    r"has been reported|is reported)\b",
    re.IGNORECASE
)
FORMULATION = re.compile(
    r"\b(?:nano(?:particle|conjugate|emulsion|medicine)?|encapsulat|"
    r"formulat|complex(?:es)?|conjugate(?:s)?|phytosom|liposome)\b",
    re.IGNORECASE
)
IDENTITY_EVIDENCE = re.compile(
    r"\b(?:classified as|defined as|pro[- ]?drug|"
    r"selective .{0,20} inhibitor|drug class|coxib)\b|"
    r"(?:是一种|属于|前药|抑制剂|药物类别)",
    re.IGNORECASE
)


def _normalize(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    value = re.sub(r"[^0-9a-z㐀-鿿]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _estimated_tokens(items):
    text = " ".join(
        " ".join([
            str(item.get("title") or ""),
            str(item.get("evidence_sentence") or "")
        ])
        for item in items
    )
    ascii_count = sum(character.isascii() for character in text)
    return max(0, round(ascii_count / 4 + len(text) - ascii_count))


def _edge_map(edges):
    return {
        source_id: edge
        for edge in edges
        for source_id in (
            edge.get("source_edge_ids") or [edge.get("edge_id")]
        )
        if source_id
    }


def _quality(item, assessment=None):
    text = " ".join([
        str(item.get("title") or ""),
        str(item.get("evidence_sentence") or "")
    ])
    score = float(item.get("rerank_score") or 0.0)
    if str(item.get("confidence") or "").casefold() == "high":
        score += 0.12
    if assessment:
        score += {
            "strong": 0.22,
            "moderate": 0.10,
            "supporting": 0.0,
        }.get(assessment.get("strength"), 0.0)
    elif OBSERVED_RESULT.search(str(item.get("evidence_sentence") or "")):
        score += 0.22
    if INDIRECT_STUDY.search(text):
        score -= 0.10
    if FORMULATION.search(text):
        score -= 0.18
    if str(item.get("section") or "").upper() in {"RESULTS", "ABSTRACT"}:
        score += 0.06
    if str(item.get("section") or "").upper().startswith("DISCUSS"):
        score -= 0.08
    return score


def _effect_keys(item, edge, assessment):
    keys = list(assessment.get("effect_keys") or [])
    if keys:
        return keys
    # Unknown effects must not all collapse into one bucket. Graph/title text
    # is retained only as a diagnostic key and never creates a normalized
    # pharmacological label.
    fallback = (
        _normalize(edge.get("tail_name"))
        or _normalize(item.get("evidence_sentence"))[:120]
        or str(item.get("evidence_id") or id(item))
    )
    return [f"unclassified:{fallback}:{item.get('evidence_id') or ''}"]


def _source_key(item, edge):
    plant = edge.get("plant_entity") or {}
    value = (
        plant.get("scientific_name")
        or plant.get("canonical_name")
        or edge.get("tail_name")
    )
    return _normalize(value)


def is_direct_intent_evidence(intent, item, edge=None):
    """Whether one row can directly support an answer for ``intent``.

    Ranking relevance alone is deliberately insufficient here: a matching
    paper title, a methods sentence, or a constituent-detection sentence may
    rank highly without supporting the claim that the compound has an effect.
    This predicate is used both by Agent gating and final context compaction.
    """

    edge = edge or {}
    sentence = str(item.get("evidence_sentence") or "").strip()
    title = str(item.get("title") or "").strip()
    if not sentence:
        return False

    if intent == "plant_source":
        if edge.get("relation") not in {
            "isolated_from", "extracted_from", "derived_from",
            "produced_by", "biosynthesized_in", "contains"
        }:
            return False
        plant = edge.get("plant_entity") or {}
        name = str(
            plant.get("scientific_name")
            or plant.get("canonical_name")
            or edge.get("tail_name")
            or ""
        ).strip()
        searchable = f"{title} {sentence}".casefold()
        return bool(name and name.casefold() in searchable)

    if intent == "pharmacological_effect":
        assessment = assess_intent_evidence(intent, item, edge)
        # Agent gating historically uses this predicate as its strong-evidence
        # boundary. Supporting reviews and clinical/background evidence may be
        # retained for generation but must not silently satisfy that boundary.
        return assessment["eligible"] and assessment["strength"] == "strong"

    return True


def assess_intent_evidence(intent, item, edge=None):
    """Return a stable structured assessment for one intent/evidence pair."""

    edge = edge or {}
    if intent == "pharmacological_effect":
        return assess_pharmacological_evidence(item, edge)
    eligible = is_direct_intent_evidence(intent, item, edge)
    return {
        "eligible": eligible,
        "evidence_role": "direct" if eligible else "ambiguous",
        "polarity": "positive" if eligible else "unknown",
        "attribution_scope": "parent_compound" if eligible else "unknown",
        "effect_keys": [],
        "strength": "strong" if eligible else "none",
        "reason": "direct_intent_evidence" if eligible else "unsupported_intent_evidence",
    }


def _reference_key(item):
    for field in ("doi", "pmid", "paper_id", "title"):
        value = _normalize(item.get(field))
        if value:
            return (field, value)
    return ("evidence_id", str(item.get("evidence_id") or id(item)))


def _contains_term(text, term):
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    term = unicodedata.normalize("NFKC", str(term or "")).casefold().strip()
    if not term:
        return False
    if term.isascii():
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(term)
                              + r"(?![a-z0-9])", text))
    return term in text


def _matches_disease_constraints(item, disease_constraints):
    """Require the evidence sentence itself to name the requested disease."""

    if not disease_constraints:
        return True
    sentence = item.get("evidence_sentence") or ""
    return any(
        _contains_term(sentence, term)
        for disease in disease_constraints
        for term in disease.get("terms", [])
    )


def _take_pharmacological(ranked, question, max_evidence, token_budget,
                          query_constraints=None):
    selected = []
    selected_ids = set()
    effect_counts = Counter()
    paper_counts = Counter()
    estimated_tokens = 0
    question_type = classify_pharmacological_question(question, query_constraints)
    target_keys = set(question_type["target_effect_keys"])
    target_terms = list(question_type.get("target_effect_terms") or [])
    disease_constraints = question_type["disease_constraints"]

    def keys_for(row):
        return _effect_keys(row[0], row[1], row[2])

    def try_select(row, *, require_new_effect=False, max_effect_support=2):
        nonlocal estimated_tokens
        item, _edge, assessment = row
        identifier = item.get("evidence_id") or id(item)
        if identifier in selected_ids or len(selected) >= max_evidence:
            return False
        if not _matches_disease_constraints(item, disease_constraints):
            return False
        if target_terms and not target_keys and not any(
                _contains_term(item.get("evidence_sentence"), term)
                for term in target_terms):
            return False
        keys = keys_for(row)
        if target_keys and not target_keys.intersection(keys):
            return False
        capacity_keys = list(target_keys.intersection(keys)) if target_keys else keys
        if require_new_effect and not any(
            effect_counts[key] == 0 for key in capacity_keys
        ):
            return False
        if not require_new_effect and all(
            effect_counts[key] >= max_effect_support for key in capacity_keys
        ):
            return False
        paper_key = _reference_key(item)
        if paper_counts[paper_key] >= 2:
            return False
        item_tokens = _estimated_tokens([item])
        if estimated_tokens + item_tokens > token_budget:
            return False
        annotated = dict(item)
        annotated["evidence_assessment"] = assessment
        selected.append(annotated)
        selected_ids.add(identifier)
        paper_counts[paper_key] += 1
        estimated_tokens += item_tokens
        effect_counts.update(keys)
        return True

    strength_order = {"strong": 0, "moderate": 1, "supporting": 2}
    quality_ranked = sorted(
        ranked,
        key=lambda row: (
            strength_order.get(row[2].get("strength"), 3),
            len(keys_for(row)),
            -_quality(row[0], row[2]),
        )
    )

    if question_type["mode"] == "open":
        # Cover categories with narrow direct/established evidence before a
        # broad review is allowed to represent several effects at once.
        for row in quality_ranked:
            try_select(row, require_new_effect=True)
        # Add at most one independent supporting row per covered effect.
        for row in sorted(ranked, key=lambda value: -_quality(value[0], value[2])):
            try_select(row, max_effect_support=2)
    else:
        # Targeted questions prefer depth for the requested function only.
        for row in quality_ranked:
            try_select(row, max_effect_support=4)

    return selected, {
        "question_mode": question_type["mode"],
        "target_effect_keys": sorted(target_keys),
        "target_effect_terms": target_terms,
        "disease_constraints": [
            disease.get("canonical_name") or disease.get("mention")
            for disease in disease_constraints
        ],
        "covered_effect_keys": sorted(
            key for key in effect_counts if not key.startswith("unclassified:")
        ),
        "effect_support_counts": dict(sorted(effect_counts.items())),
        "selected_paper_count": len(paper_counts),
        "selection_token_budget": token_budget,
        "selection_estimated_tokens": estimated_tokens,
        "selection_max_evidence": max_evidence,
    }


def _diverse_take(ranked, key_function, limit, fill=False):
    selected = []
    used_keys = set()

    for item, edge in ranked:
        key = key_function(item, edge)
        if key in used_keys:
            continue
        selected.append(item)
        used_keys.add(key)
        if len(selected) >= limit:
            return selected

    if fill:
        for item, _edge in ranked:
            if item in selected:
                continue
            selected.append(item)
            if len(selected) >= limit:
                break
    return selected


def compact_intent_evidence(
    intent,
    evidence,
    edges,
    question=None,
    max_evidence=None,
    token_budget=None,
    query_constraints=None,
):
    """Return representative evidence and auditable compaction statistics."""

    evidence = list(evidence or [])
    edge_by_id = _edge_map(edges)
    ranked = sorted(
        (
            (item, edge_by_id.get(item.get("edge_id"), {}))
            for item in evidence
        ),
        key=lambda pair: -_quality(pair[0])
    )
    disease_constraints = list((query_constraints or {}).get("diseases") or [])
    disease_sensitive = intent in {
        "pharmacological_effect", "anticancer_activity",
        "anticancer_mechanism", "disease_association", "target_mechanism",
    }
    disease_rejected = 0
    if disease_sensitive and disease_constraints:
        before = len(ranked)
        ranked = [pair for pair in ranked
                  if _matches_disease_constraints(pair[0], disease_constraints)]
        disease_rejected = before - len(ranked)

    if intent == "plant_source":
        direct_ranked = [
            pair for pair in ranked
            if is_direct_intent_evidence(intent, pair[0], pair[1])
        ]
        selected = _diverse_take(direct_ranked, _source_key, 3, fill=True)
        strategy = "representative_plant_sources"
    elif intent == "pharmacological_effect":
        assessed = [
            (item, edge, assess_intent_evidence(intent, item, edge))
            for item, edge in ranked
        ]
        eligible_ranked = sorted(
            (row for row in assessed if row[2]["eligible"]),
            key=lambda row: -_quality(row[0], row[2])
        )
        selection_limit = max(1, int(max_evidence or 6))
        selection_budget = max(
            1,
            int(token_budget or _estimated_tokens(evidence) or 1)
        )
        selected, selection_stats = _take_pharmacological(
            eligible_ranked,
            question=question,
            max_evidence=selection_limit,
            token_budget=selection_budget,
            query_constraints=query_constraints,
        )
        strategy = "dynamic_pharmacological_coverage"
    elif intent == "compound_identity":
        identity_ranked = [
            pair for pair in ranked
            if IDENTITY_EVIDENCE.search(" ".join([
                str(pair[0].get("title") or ""),
                str(pair[0].get("evidence_sentence") or "")
            ]))
        ]
        selected = [
            item for item, _edge in (identity_ranked or ranked)[:3]
        ]
        strategy = "representative_compound_identity"
    else:
        selected = evidence
        strategy = "not_compacted"

    stats = {
        "strategy": strategy,
        "before_count": len(evidence),
        "after_count": len(selected),
        "removed_count": len(evidence) - len(selected),
        "before_estimated_tokens": _estimated_tokens(evidence),
        "after_estimated_tokens": _estimated_tokens(selected)
    }
    if disease_sensitive:
        stats["disease_context_rejected_count"] = disease_rejected
        stats["disease_constraints"] = [
            disease.get("canonical_name") or disease.get("mention")
            for disease in disease_constraints
        ]
    if intent == "pharmacological_effect":
        reason_counts = {}
        role_counts = {}
        for _item, _edge, assessment in assessed:
            reason = assessment["reason"]
            role = assessment["evidence_role"]
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            role_counts[role] = role_counts.get(role, 0) + 1
        stats["assessment_reasons"] = dict(sorted(reason_counts.items()))
        stats["evidence_roles"] = dict(sorted(role_counts.items()))
        stats["selected_effect_keys"] = sorted({
            key
            for item in selected
            for key in item.get("evidence_assessment", {}).get("effect_keys", [])
        })
        stats.update(selection_stats)
        stats["eligible_evidence_ids"] = [
            item.get("evidence_id") for item in selected
        ]
        stats["strong_evidence_ids"] = [
            item.get("evidence_id") for item in selected
            if item.get("evidence_assessment", {}).get("strength") == "strong"
        ]
    return selected, stats
