"""Deterministic pharmacological evidence assessment and normalization.

The rules in this module intentionally classify only claims stated in the
evidence sentence.  Titles and graph edges may describe the paper or retrieval
route, but they must not turn an unrelated sentence into a pharmacological
claim.
"""

import re


_RESULT = re.compile(
    r"\b(?:show(?:s|ed|ing)?|demonstrat(?:e|es|ed|ing)|"
    r"exhibit(?:s|ed|ing)?|inhibit(?:s|ed|ing)?|reduc(?:e|es|ed|ing)|"
    r"decreas(?:e|es|ed|ing)|increas(?:e|es|ed|ing)|"
    r"induc(?:e|es|ed|ing)|suppress(?:es|ed|ing)?|"
    r"improv(?:e|es|ed|ing)|attenuat(?:e|es|ed|ing)|"
    r"restor(?:e|es|ed|ing)|prevent(?:s|ed|ing)?|"
    r"potentiat(?:e|es|ed|ing)|block(?:s|ed|ing)?|"
    r"activat(?:e|es|ed|ing)|regulat(?:e|es|ed|ing)|"
    r"modulat(?:e|es|ed|ing)|control(?:s|led|ling)?|"
    r"scaveng(?:e|es|ed|ing)|protect(?:s|ed|ing)?|"
    r"promot(?:e|es|ed|ing)|indicat(?:e|es|ed|ing)|"
    r"result(?:s|ed|ing)?\s+in|"
    r"(?:is|are|was|were)\s+(?:highly\s+|potently\s+|effectively\s+)?"
    r"(?:active|effective|cytotoxic)|"
    r"(?:has|have|had)\s+(?:potent\s+|significant\s+|strong\s+)?activity)\b",
    re.IGNORECASE,
)
_ESTABLISHED = re.compile(
    r"\b(?:is|are)\s+(?:well\s+)?(?:known|recognized)\s+for\b|"
    r"\b(?:well[- ]established|established)\s+(?:pharmacological\s+)?"
    r"(?:activity|effect|property)\b|"
    r"\b(?:possess(?:es)?|has|have)\s+(?:a\s+)?(?:well[- ]known\s+)?"
    r"(?:pharmacological|therapeutic|biological|anti[- ]?[a-z]+)\s+"
    r"(?:activity|effect|properties)\b|"
    r"\b(?:is|are)\s+(?:a\s+)?(?:potent\s+)?anti[- ]?[a-z]+\s+"
    r"(?:drug|agent|compound)\b",
    re.IGNORECASE,
)
_CLINICAL_USE = re.compile(
    r"\b(?:clinically\s+used|widely\s+used|commonly\s+used|approved)\b"
    r".{0,100}\b(?:treat(?:ment|ing)?|therapy|therapeutic|management)\b|"
    r"\b(?:first|second)[- ]line\s+(?:drug|treatment|therapy)\b|"
    r"\b(?:used|administered)\s+(?:as\s+[^.]{0,60}\s+)?(?:for|to)\s+"
    r"(?:the\s+)?(?:treatment|treat|manage)\b",
    re.IGNORECASE,
)
_REVIEW = re.compile(
    r"\b(?:review|overview|perspective|systematic review|meta-analysis|"
    r"summari(?:s|z)(?:e|es|ed|ing))\b",
    re.IGNORECASE,
)
_BROAD_REVIEW_SUMMARY = re.compile(
    r"\b(?:further|previous|many|multiple)\s+(?:research|studies|reports?)\s+"
    r"(?:has|have|had|also\s+)?(?:shown|showed|reported|described)\b|"
    r"\b(?:the\s+)?literature\s+(?:shows|reports|describes)\b",
    re.IGNORECASE,
)
_BROAD_BACKGROUND_SUMMARY = re.compile(
    r"\b(?:is|are)\s+an?\b.{0,100}\b(?:showing|possessing|with)\b"
    r".{0,160}\b(?:as\s+well\s+as|not\s+only|and)\b"
    r".{0,120}\b(?:activit(?:y|ies)|effects?|properties)\b",
    re.IGNORECASE,
)
_ACTIVITY_ASSERTION = re.compile(
    r"\b(?:pharmacological|therapeutic|biological|clinical|protective|"
    r"wound[- ]healing|anti[- ]?[a-z]+)\s+(?:activity|activities|effect|"
    r"effects|property|properties|use|uses)\b",
    re.IGNORECASE,
)
_STUDY_DESIGN = re.compile(
    r"\b(?:aim(?:s|ed)?|objective|purpose)\s+(?:of\s+[^.]{0,80}\s+)?"
    r"(?:is|was|were|to)\b|"
    r"\b(?:we\s+)?(?:investigat(?:e|ed)|evaluat(?:e|ed)|assess(?:ed)?|"
    r"test(?:ed)?)\b.{0,80}\b(?:whether|potential|activity|effect)\b",
    re.IGNORECASE,
)
_NEGATIVE = re.compile(
    r"\b(?:no|without)\s+(?:statistically\s+)?(?:significant\s+)?"
    r"(?:[a-z-]+\s+){0,3}(?:activity|effect|inhibition|reduction|"
    r"improvement|difference|response)\b|"
    r"\b(?:did|does|do)\s+not\s+(?:significantly\s+)?"
    r"(?:inhibit|reduce|improve|affect|show|exhibit|demonstrate)\b|"
    r"\b(?:failed|fails)\s+to\s+(?:inhibit|reduce|improve|show|demonstrate)\b|"
    r"\b(?:inactive|ineffective|non[- ]?active|lack(?:s|ed|ing)?\s+activity|"
    r"negligible\s+activity)\b|"
    r"\bno\s+(?:zone\s+of\s+inhibition|inhibition\s+zone)\b",
    re.IGNORECASE,
)
_UNCERTAIN = re.compile(
    r"\b(?:may|might|could|possibly|potential(?:ly)?|promising|"
    r"remains?\s+uncertain|requires?\s+further\s+study|"
    r"warrants?\s+further\s+investigation)\b",
    re.IGNORECASE,
)
_FORMULATION = re.compile(
    r"\b(?:nano(?:particle|conjugate|emulsion|medicine)?s?|"
    r"encapsulat(?:e|ed|ion)|formulat(?:e|ed|ion)s?|"
    r"(?:inclusion|metal|drug)[ -]complex(?:es)?|"
    r"complex(?:es)?\s+(?:formulation|delivery)|"
    r"conjugate(?:s)?|phytosom(?:e|es)?|"
    r"liposom(?:e|al|es)|micelles?|delivery system)\b",
    re.IGNORECASE,
)
_DERIVATIVE = re.compile(
    r"\b(?:derivatives?|analog(?:ue)?s?|metabolites?|precursors?|"
    r"glycosides?|molecular\s+probes?|semi[- ]synthetic\s+"
    r"(?:compound|product)s?)\s+(?:of\s+)?\b|"
    r"\b[a-z0-9-]+[- ]derived\s+(?:compound|product|analog)s?\b",
    re.IGNORECASE,
)
_COMBINATION = re.compile(
    r"\b(?:combination(?:\s+therapy|\s+treatment)?|combined\s+with|"
    r"co-?administration|co-?treatment|co-?therapy|"
    r"synerg(?:y|istic|istically)|adjunct(?:ive)?\s+therapy|plus|"
    r"enhanc(?:e|es|ed|ing)\s+.{0,35}(?:effect|activity)\s+of)\b",
    re.IGNORECASE,
)
_RESISTANCE_BACKGROUND = re.compile(
    r"\b(?:resistan(?:ce|t)|drug[- ]resistant|multidrug[- ]resistant)\b",
    re.IGNORECASE,
)
_NON_RESULT = re.compile(
    r"\b(?:source of support\s*:\s*nil|for determination of|"
    r"was dissolved in|transferred to a .{0,30} flask|"
    r"structural annotation|putative .{0,80} detected|"
    r"identified as (?:a )?(?:constituent|component|marker)|"
    r"patterns? of variation|correlation between|associated with the "
    r"accumulation)\b",
    re.IGNORECASE,
)


# Explicit activity names are safe across grammatical forms. Contextual
# patterns require an outcome predicate and therefore do not turn a disease,
# pathogen, or resistance mention into an activity by themselves.
_EXPLICIT_EFFECTS = (
    ("antimalarial", re.compile(
        r"\banti[- ]?malar(?:ia|ial|ic)|malaricidal\b|\u6297\u759f", re.I)),
    ("antiparasitic", re.compile(
        r"\banti[- ]?parasit(?:ic|al)?|anti[- ]?protozoal|"
        r"antileishmanial|trypanocidal|schistosomicidal\b|\u6297\u5bc4\u751f\u866b", re.I)),
    ("antiviral", re.compile(r"\banti[- ]?viral|antivirus\b|\u6297\u75c5\u6bd2", re.I)),
    ("antibacterial", re.compile(
        r"\banti[- ]?bacterial|bactericidal\b|\u6297\u7ec6\u83cc", re.I)),
    ("antifungal", re.compile(r"\banti[- ]?fungal|fungicidal\b|\u6297\u771f\u83cc", re.I)),
    ("antimicrobial", re.compile(r"\banti[- ]?microbial\b", re.I)),
    ("anti-inflammatory", re.compile(
        r"\banti[- ]?inflammator(?:y|ies)\b|\u6297\u708e", re.I)),
    ("antioxidant", re.compile(r"\banti[- ]?oxidant\b|\u6297\u6c27\u5316", re.I)),
    ("anticancer", re.compile(
        r"\banti[- ]?(?:cancer|tumou?r)|antineoplastic\b|\u6297(?:\u764c|\u80bf\u7624)", re.I)),
    ("metabolic-regulation", re.compile(
        r"\banti[- ]?diabet(?:ic|es)|hypoglyc(?:a?emic|aemia)|"
        r"insulin[- ]sensiti(?:s|z)(?:ing|er)|glucose[- ]lowering\b|"
        r"\u6297\u7cd6\u5c3f\u75c5|\u964d\u7cd6", re.I)),
    ("neuroprotective", re.compile(
        r"\bneuroprotect(?:ive|ion)\b|\u795e\u7ecf\u4fdd\u62a4", re.I)),
    ("cardioprotective", re.compile(r"\bcardioprotect(?:ive|ion)\b", re.I)),
    ("immunomodulatory", re.compile(r"\bimmunomodulat(?:ory|ion|es?|ed)\b", re.I)),
    ("antifibrotic", re.compile(
        r"\banti[- ]?fibrotic|antifibrosis\b|\u6297\u7ea4\u7ef4\u5316", re.I)),
)

_ACTIVE_AGAINST = re.compile(
    r"\b(?:activit(?:y|ies)\s+against|active\s+against|effective\s+against|"
    r"inhibit(?:s|ed|ing)?|suppress(?:es|ed|ing)?)\b",
    re.IGNORECASE,
)
_CONTEXTUAL_EFFECTS = (
    ("antimalarial", re.compile(r"\b(?:malaria|plasmodi(?:um|al))\b", re.I)),
    ("antiparasitic", re.compile(
        r"\b(?:parasites?|leishmania|trypanosom(?:a|iasis)|schistosom(?:a|iasis))\b", re.I)),
    ("antiviral", re.compile(
        r"\b(?:virus|viruses|viral|flavivirus|coronavirus|adenovirus|"
        r"had?v[- ]?\d*|sars[- ]?cov[- ]?2|hiv|influenza)\b", re.I)),
    ("antibacterial", re.compile(
        r"\b(?:bacteri(?:a|al|um)|staphylococcus|streptococcus|"
        r"escherichia\s+coli|e\.?\s*coli|pseudomonas|bacillus)\b", re.I)),
    ("antifungal", re.compile(
        r"\b(?:fung(?:us|i|al)|candida|aspergillus|cryptococcus)\b", re.I)),
)
_INFLAMMATION_CONTEXT = re.compile(
    r"\b(?:inflammation|inflammatory|cytokines?|nf[- ]?kappa[- ]?b|nf[- ]?kb)\b",
    re.IGNORECASE,
)
_OXIDANT_OUTCOME = re.compile(
    r"\b(?:scaveng(?:e|es|ed|ing).{0,50}(?:radicals?|reactive oxygen|ros)|"
    r"reduc(?:e|es|ed|ing).{0,40}oxidative stress)\b",
    re.IGNORECASE,
)
_CANCER_CONTEXT = re.compile(
    r"\b(?:cancer|tumou?r|carcinoma|leukemia|leukaemia|lymphoma|"
    r"melanoma|glioma|neoplasm)\b",
    re.IGNORECASE,
)
_CANCER_OUTCOME = re.compile(
    r"\b(?:cytotoxic|apoptosis|inhibit(?:s|ed|ing)?.{0,35}(?:growth|"
    r"proliferation|migration|invasion)|suppress(?:es|ed|ing)?.{0,35}"
    r"(?:tumou?r|growth|metastasis))\b",
    re.IGNORECASE,
)
_METABOLIC_OUTCOME = re.compile(
    r"\b(?:attenuat(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|improv(?:e|es|ed|ing))"
    r".{0,50}insulin resistance\b|"
    r"\brestor(?:e|es|ed|ing).{0,50}(?:beta[- ]cell|islet)\b|"
    r"\b(?:lower(?:s|ed|ing)?|reduc(?:e|es|ed|ing)).{0,35}(?:blood )?glucose\b",
    re.IGNORECASE,
)


def normalize_effect_keys(sentence):
    """Return ordered, distinct effect labels explicitly supported by a sentence."""

    text = str(sentence or "")
    keys = []

    def add(key):
        if key not in keys:
            keys.append(key)

    for key, pattern in _EXPLICIT_EFFECTS:
        if pattern.search(text):
            add(key)

    if _ACTIVE_AGAINST.search(text):
        for key, pattern in _CONTEXTUAL_EFFECTS:
            if pattern.search(text):
                add(key)
    if _RESULT.search(text) and _INFLAMMATION_CONTEXT.search(text):
        add("anti-inflammatory")
    if _OXIDANT_OUTCOME.search(text):
        add("antioxidant")
    if _CANCER_CONTEXT.search(text) and _CANCER_OUTCOME.search(text):
        add("anticancer")
    if _METABOLIC_OUTCOME.search(text):
        add("metabolic-regulation")
    if _CLINICAL_USE.search(text):
        if re.search(r"\b(?:malaria|plasmodi(?:um|al))\b", text, re.I):
            add("antimalarial")

    return keys


def classify_pharmacological_question(question, constraints=None):
    """Classify a pharmacological question without an LLM."""

    text = str(question or "")
    targets = normalize_effect_keys(text)
    contextual_targets = (
        ("antimalarial", r"\bmalaria\b|\u759f\u75be"),
        ("anticancer", r"\b(?:cancer|tumou?r|carcinoma)\b|\u764c\u75c7|\u80bf\u7624"),
        ("anti-inflammatory", r"\b(?:inflammation|inflammatory)\b|\u708e\u75c7"),
        ("metabolic-regulation", r"\b(?:diabetes|insulin resistance)\b|\u7cd6\u5c3f\u75c5"),
        ("antiviral", r"\b(?:virus|viral infection)\b|\u75c5\u6bd2"),
        ("antibacterial", r"\b(?:bacterial infection|bacteria)\b|\u7ec6\u83cc"),
        ("antifungal", r"\b(?:fungal infection|fungus|candida)\b|\u771f\u83cc"),
        ("antiparasitic", r"\b(?:parasite|parasitic infection)\b|\u5bc4\u751f\u866b"),
    )
    for key, pattern in contextual_targets:
        if re.search(pattern, text, re.IGNORECASE) and key not in targets:
            targets.append(key)
    raw_target_terms = []
    if not targets:
        for match in re.finditer(
                r"(?:具有|有|的|哪些|什么)([\u3400-\u9fff]{2,10})(?:作用|活性|机制)",
                text):
            term = match.group(1).strip()
            term = re.sub(r"^(?:哪些|什么|主要|相关|具体)", "", term)
            if term and term not in {"药理", "功能", "生物", "治疗", "临床", "分子"}:
                raw_target_terms.append(term)
    disease_constraints = list((constraints or {}).get("diseases") or [])
    return {
        "mode": "targeted" if targets or raw_target_terms else "open",
        "target_effect_keys": targets,
        "target_effect_terms": list(dict.fromkeys(raw_target_terms)),
        "disease_constraints": disease_constraints,
        "clinical_efficacy": bool((constraints or {}).get("clinical_efficacy")),
    }


def _result(eligible, role, polarity, scope, keys, strength, reason):
    return {
        "eligible": bool(eligible),
        "evidence_role": role,
        "polarity": polarity,
        "attribution_scope": scope,
        "effect_keys": list(keys),
        "strength": strength,
        "reason": reason,
    }


def _study_stage(text, role):
    if role == "review":
        return "review"
    if role == "clinical_use":
        return "clinical"
    if re.search(r"\b(?:randomi[sz]ed|clinical trial|patients?|participants?|"
                 r"human subjects?|phase\s+[iIvV]+)\b", text, re.I):
        return "clinical"
    if re.search(r"\b(?:in silico|molecular docking|network pharmacology|predicted?)\b", text, re.I):
        return "computational"
    if re.search(r"\b(?:mice|mouse|rats?|xenografts?|animal model|in vivo)\b", text, re.I):
        return "animal"
    if re.search(r"\b(?:in vitro|cells?|cell line|culture[sd]?)\b", text, re.I):
        return "in_vitro"
    return "unspecified"


def _with_stage(result, sentence):
    return {**result, "study_stage": _study_stage(sentence, result["evidence_role"])}


def assess_pharmacological_evidence(item, edge=None):
    """Classify one candidate without using a model or trusting its title/KG edge."""

    del edge  # Reserved for diagnostics; graph metadata never creates a claim.
    sentence = str(item.get("evidence_sentence") or "").strip()
    title = str(item.get("title") or "").strip()
    attribution = item.get("compound_attribution") or {}
    attribution_mode = attribution.get("mode")

    def assessed(*args):
        return _with_stage(_result(*args), sentence)

    if not sentence:
        return assessed(False, "ambiguous", "unknown", "unknown", [], "none", "missing_evidence_sentence")
    if attribution and not attribution.get("accepted", False):
        mode = attribution_mode or "compound_attribution_rejected"
        role = "derivative" if mode == "derivative_only" else "ambiguous"
        scope = {
            "derivative_only": "derivative",
            "extract_or_mixture_only": "mixture",
            "resistance_context_only": "resistance_background",
        }.get(mode, "other_or_unverified_compound")
        return assessed(False, role, "unknown", scope, [], "none", mode)
    if attribution_mode == "paper_title":
        return assessed(False, "ambiguous", "unknown", "title_only", [], "none", "compound_not_in_evidence_sentence")

    keys = normalize_effect_keys(sentence)
    if _NON_RESULT.search(sentence):
        return assessed(False, "study_design", "unknown", "parent_compound", keys, "none", "non_result_evidence")
    if _NEGATIVE.search(sentence):
        return assessed(False, "negative_result", "negative", "parent_compound", keys, "none", "negative_or_no_effect")
    if _DERIVATIVE.search(sentence):
        return assessed(False, "derivative", "unknown", "derivative", keys, "none", "derivative_specific_result")
    if _FORMULATION.search(sentence):
        return assessed(False, "formulation", "unknown", "formulation", keys, "none", "formulation_specific_result")
    if _COMBINATION.search(sentence):
        role = "clinical_use" if _CLINICAL_USE.search(sentence) else "combination_result"
        return assessed(False, role, "positive" if keys else "unknown", "combination_therapy", keys, "none", "qualified_combination_not_supported_by_answer_context")
    if attribution_mode == "resistance_context_only":
        return assessed(False, "resistance_context", "unknown", "resistance_background", keys, "none", "resistance_context_only")
    if _RESISTANCE_BACKGROUND.search(sentence) and not keys:
        return assessed(False, "resistance_context", "unknown", "resistance_background", [], "none", "resistance_context_without_effect")

    review = bool(_REVIEW.search(f"{title} {sentence}"))
    clinical = bool(_CLINICAL_USE.search(sentence))
    established = bool(_ESTABLISHED.search(sentence))
    observed = bool(_RESULT.search(sentence))
    design = bool(_STUDY_DESIGN.search(sentence))

    if design and not observed:
        return assessed(False, "study_design", "unknown", "parent_compound", keys, "none", "study_design_without_result")
    if _UNCERTAIN.search(sentence) and not (observed or established or clinical):
        return assessed(False, "ambiguous", "uncertain", "parent_compound", keys, "none", "uncertain_or_potential_effect")
    if len(keys) > 1 and _BROAD_REVIEW_SUMMARY.search(sentence):
        return assessed(True, "review", "positive", "parent_compound", keys, "supporting", "broad_literature_summary")
    if len(keys) > 1 and _BROAD_BACKGROUND_SUMMARY.search(sentence):
        return assessed(True, "established_activity", "positive", "parent_compound", keys, "moderate", "broad_established_activity_summary")
    if review and (keys or _ACTIVITY_ASSERTION.search(sentence)):
        return assessed(True, "review", "positive", "parent_compound", keys, "supporting", "review_summary_with_explicit_activities")
    if clinical:
        return assessed(True, "clinical_use", "positive", "parent_compound", keys, "moderate", "established_clinical_use")
    if established:
        return assessed(True, "established_activity", "positive", "parent_compound", keys, "moderate", "explicit_established_activity")
    if observed and (keys or not design):
        return assessed(True, "experimental_result", "positive", "parent_compound", keys, "strong", "positive_experimental_result")
    if design:
        return assessed(False, "study_design", "unknown", "parent_compound", keys, "none", "study_design_without_result")
    if keys:
        # A bare activity label can be useful for retrieval diagnostics, but it
        # is not enough to enter answer generation without an assertion.
        return assessed(False, "ambiguous", "unknown", "parent_compound", keys, "none", "activity_label_without_supported_assertion")
    return assessed(False, "ambiguous", "unknown", "parent_compound", [], "none", "unsupported_or_ambiguous_claim")
