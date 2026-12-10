"""Regression tests for pharmacological evidence assessment and compaction."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch


SERVICE_DIR = Path(__file__).resolve().parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from app.evidence_compactor import (  # noqa: E402
    assess_intent_evidence,
    compact_intent_evidence,
    is_direct_intent_evidence,
)
from app.evidence_grounding import assess_compound_attribution  # noqa: E402


def _item(identifier, sentence, *, title="Pharmacological study", score=0.8):
    return {
        "evidence_id": identifier,
        "edge_id": f"edge-{identifier}",
        "title": title,
        "evidence_sentence": sentence,
        "rerank_score": score,
        "confidence": "high",
        "section": "ABSTRACT",
    }


def _edge(identifier, tail="pharmacological activity"):
    return {
        "edge_id": f"edge-{identifier}",
        "relation": "has_pharmacological_effect",
        "tail_name": tail,
        "tail_type": "PharmacologicalEffect",
    }


class LegacyDefectRegressionTests(unittest.TestCase):
    def test_known_antimalarial_activity_is_not_rejected_for_lacking_past_tense_verb(self):
        item = _item(
            "known-antimalarial",
            "Artemisinin is well known for its antimalarial activity.",
        )

        assessment = assess_intent_evidence(
            "pharmacological_effect", item,
            _edge("known-antimalarial", "antimalarial")
        )

        self.assertTrue(assessment["eligible"])
        self.assertEqual(assessment["evidence_role"], "established_activity")
        self.assertEqual(assessment["strength"], "moderate")
        self.assertEqual(assessment["effect_keys"], ["antimalarial"])
        self.assertFalse(is_direct_intent_evidence(
            "pharmacological_effect", item,
            _edge("known-antimalarial", "antimalarial")
        ))

    def test_clinical_treatment_use_is_retained_as_pharmacological_evidence(self):
        item = _item(
            "clinical-use",
            "Quinine is widely used as a first-line treatment of malaria.",
        )

        selected, _stats = compact_intent_evidence(
            "pharmacological_effect",
            [item],
            [_edge("clinical-use", "antimalarial")],
        )

        self.assertEqual(
            [row["evidence_id"] for row in selected], ["clinical-use"]
        )

    def test_present_tense_and_base_form_results_are_retained(self):
        present = _item(
            "present",
            "Curcumin inhibits inflammatory signaling in activated macrophages.",
        )
        base_form = _item(
            "base-form",
            "Curcumin can attenuate insulin resistance and restore beta-cell function.",
        )

        selected, _stats = compact_intent_evidence(
            "pharmacological_effect",
            [present, base_form],
            [_edge("present", "anti-inflammatory"), _edge("base-form", "metabolic")],
        )

        self.assertEqual(
            {row["evidence_id"] for row in selected}, {"present", "base-form"}
        )

    def test_antimalarial_and_antioxidant_evidence_are_not_collapsed_together(self):
        antimalarial = _item(
            "antimalarial",
            "Quinine exhibits potent antimalarial activity against Plasmodium falciparum.",
        )
        antioxidant = _item(
            "antioxidant",
            "Curcumin exhibited antioxidant activity and scavenged reactive oxygen species.",
        )

        selected, _stats = compact_intent_evidence(
            "pharmacological_effect",
            [antimalarial, antioxidant],
            [_edge("antimalarial", "antimalarial"), _edge("antioxidant", "antioxidant")],
        )

        self.assertEqual(
            {row["evidence_id"] for row in selected},
            {"antimalarial", "antioxidant"}
        )


class StructuredPharmacologicalAssessmentTests(unittest.TestCase):
    def assess(self, sentence, *, title="Pharmacological study", attribution=None):
        item = _item("sample", sentence, title=title)
        if attribution is not None:
            item["compound_attribution"] = attribution
        return assess_intent_evidence(
            "pharmacological_effect", item, _edge("sample")
        )

    def test_clinical_use_has_moderate_strength_and_is_not_direct(self):
        item = _item(
            "clinical",
            "Quinine is widely used as a first-line treatment of malaria.",
        )
        assessment = assess_intent_evidence(
            "pharmacological_effect", item, _edge("clinical")
        )

        self.assertEqual(assessment, {
            "eligible": True,
            "evidence_role": "clinical_use",
            "polarity": "positive",
            "attribution_scope": "parent_compound",
            "effect_keys": ["antimalarial"],
            "strength": "moderate",
            "reason": "established_clinical_use",
            "study_stage": "clinical",
        })
        self.assertFalse(is_direct_intent_evidence(
            "pharmacological_effect", item, _edge("clinical")
        ))

    def test_present_tense_result_is_strong_direct_evidence(self):
        assessment = self.assess(
            "Curcumin inhibits inflammatory signaling in activated macrophages."
        )

        self.assertTrue(assessment["eligible"])
        self.assertEqual(assessment["evidence_role"], "experimental_result")
        self.assertEqual(assessment["strength"], "strong")
        self.assertEqual(assessment["effect_keys"], ["anti-inflammatory"])

    def test_multiple_review_activities_are_preserved_but_not_strong(self):
        assessment = self.assess(
            "This review summarizes the known antimalarial, anticancer, "
            "anti-inflammatory and antiviral activities of the compound.",
            title="A comprehensive pharmacological review",
        )

        self.assertTrue(assessment["eligible"])
        self.assertEqual(assessment["evidence_role"], "review")
        self.assertEqual(assessment["strength"], "supporting")
        self.assertEqual(set(assessment["effect_keys"]), {
            "antimalarial", "anticancer", "anti-inflammatory", "antiviral"
        })

    def test_negative_result_is_never_positive_evidence(self):
        assessment = self.assess(
            "Curcumin showed no significant antiviral activity in infected cells."
        )

        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["polarity"], "negative")
        self.assertEqual(assessment["evidence_role"], "negative_result")

    def test_no_inhibition_zone_is_negative(self):
        assessment = self.assess(
            "No inhibition zone was observed for curcumin against Candida albicans."
        )

        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["reason"], "negative_or_no_effect")

    def test_study_aim_without_result_is_rejected(self):
        assessment = self.assess(
            "The aim of this study was to evaluate the antimalarial activity of curcumin."
        )

        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["evidence_role"], "study_design")

    def test_potential_claim_without_result_remains_ineligible(self):
        assessment = self.assess(
            "Curcumin may have potential antiviral activity, but further study is required."
        )

        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["polarity"], "uncertain")

    def test_later_potential_word_does_not_erase_direct_result(self):
        assessment = self.assess(
            "Curcumin attenuates insulin resistance and restores beta-cell function, "
            "and it may have potential applications in related complications."
        )

        self.assertTrue(assessment["eligible"])
        self.assertEqual(assessment["strength"], "strong")

    def test_membrane_potential_measurement_is_not_epistemic_uncertainty(self):
        assessment = self.assess(
            "Resveratrol showed neuroprotective effects and restored mitochondrial "
            "membrane potential in injured neurons."
        )

        self.assertTrue(assessment["eligible"])
        self.assertEqual(assessment["effect_keys"], ["neuroprotective"])

    def test_derivative_result_is_diagnosed_but_not_retained(self):
        assessment = self.assess(
            "Curcumin derivatives exhibited potent anticancer activity."
        )

        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["attribution_scope"], "derivative")

    def test_formulation_result_is_diagnosed_but_not_retained(self):
        assessment = self.assess(
            "Liposomal curcumin inhibited tumor growth in mice."
        )

        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["evidence_role"], "formulation")

    def test_complex_mechanism_is_not_mistaken_for_a_formulation(self):
        assessment = self.assess(
            "Curcumin inhibited inflammation through a complex mechanism."
        )

        self.assertTrue(assessment["eligible"])
        self.assertEqual(assessment["effect_keys"], ["anti-inflammatory"])

    def test_combination_and_synergy_require_qualified_answer_support(self):
        for sentence in (
            "Curcumin combined with cisplatin inhibited tumor growth.",
            "Curcumin and cisplatin acted synergistically against cancer cells.",
        ):
            with self.subTest(sentence=sentence):
                assessment = self.assess(sentence)
                self.assertFalse(assessment["eligible"])
                self.assertEqual(assessment["attribution_scope"], "combination_therapy")
                self.assertEqual(assessment["evidence_role"], "combination_result")

    def test_act_is_recognized_as_qualified_clinical_context_only(self):
        assessment = self.assess(
            "Artemisinin combination therapy is widely used for treatment of malaria."
        )

        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["evidence_role"], "clinical_use")
        self.assertEqual(assessment["effect_keys"], ["antimalarial"])
        self.assertEqual(
            assessment["reason"], "qualified_combination_not_supported_by_answer_context"
        )

    def test_resistance_oxidative_stress_is_not_antioxidant_activity(self):
        assessment = self.assess(
            "Oxidative stress induced artemisinin resistance in Plasmodium.",
            attribution={
                "accepted": False,
                "mode": "resistance_context_only",
                "matched_term": "artemisinin",
            },
        )

        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["effect_keys"], [])
        self.assertEqual(assessment["attribution_scope"], "resistance_background")

    def test_title_topic_does_not_override_sentence_effect(self):
        assessment = self.assess(
            "Curcumin attenuates insulin resistance and restores beta-cell function.",
            title="Recent advances in antiviral natural products",
        )

        self.assertEqual(assessment["effect_keys"], ["metabolic-regulation"])
        self.assertNotIn("antiviral", assessment["effect_keys"])

    def test_kg_tail_does_not_override_sentence_effect(self):
        item = _item(
            "tail-mismatch",
            "Curcumin attenuates insulin resistance and restores beta-cell function.",
        )
        assessment = assess_intent_evidence(
            "pharmacological_effect", item,
            _edge("tail-mismatch", "antiviral activity")
        )

        self.assertEqual(assessment["effect_keys"], ["metabolic-regulation"])

    def test_common_antimalarial_spellings_share_one_key(self):
        sentences = (
            "Quinine showed antimalarial activity.",
            "Quinine exhibits anti-malarial activity.",
            "Quinine is an anti malarial drug.",
        )

        for sentence in sentences:
            with self.subTest(sentence=sentence):
                self.assertEqual(self.assess(sentence)["effect_keys"], ["antimalarial"])

    def test_antibacterial_antifungal_and_antiviral_remain_distinct(self):
        cases = {
            "Resveratrol showed antibacterial activity.": "antibacterial",
            "Resveratrol exhibited antifungal activity.": "antifungal",
            "Resveratrol demonstrated antiviral activity.": "antiviral",
        }

        for sentence, expected in cases.items():
            with self.subTest(sentence=sentence):
                self.assertEqual(self.assess(sentence)["effect_keys"], [expected])

    def test_unclassified_positive_results_do_not_share_one_deduplication_key(self):
        first = _item("unknown-1", "Compound A inhibited enzyme X activity.")
        second = _item("unknown-2", "Compound A reduced pathological marker Y.")
        selected, _stats = compact_intent_evidence(
            "pharmacological_effect", [first, second],
            [_edge("unknown-1", "effect X"), _edge("unknown-2", "effect Y")]
        )

        self.assertEqual(
            {row["evidence_id"] for row in selected}, {"unknown-1", "unknown-2"}
        )

    def test_unknown_but_explicit_activity_is_retained_without_forced_category(self):
        assessment = self.assess(
            "Centella asiatica is well known for its wound-healing activity."
        )

        self.assertTrue(assessment["eligible"])
        self.assertEqual(assessment["evidence_role"], "established_activity")
        self.assertEqual(assessment["effect_keys"], [])

    @patch("app.evidence_grounding.get_unambiguous_compound_terms", return_value=["artemisinin"])
    def test_other_drugs_against_artemisinin_resistant_parasites_are_not_attributed(
        self, _terms
    ):
        attribution = assess_compound_attribution({
            "title": "Combination screening",
            "evidence_sentence": (
                "Triclosan and atovaquone showed high activity against "
                "artemisinin-resistant Plasmodium parasites."
            ),
        }, "Artemisinin", intent="pharmacological_effect")

        self.assertFalse(attribution["accepted"])
        self.assertEqual(attribution["mode"], "resistance_context_only")

    @patch("app.evidence_grounding.get_unambiguous_compound_terms", return_value=["artemisinin"])
    def test_direct_second_mention_survives_resistance_descriptor(self, _terms):
        attribution = assess_compound_attribution({
            "title": "Artemisinin activity",
            "evidence_sentence": (
                "Artemisinin-resistant parasites remained susceptible when "
                "artemisinin inhibited the secondary pathway."
            ),
        }, "Artemisinin", intent="pharmacological_effect")

        self.assertTrue(attribution["accepted"])
        self.assertEqual(attribution["mode"], "evidence_sentence")

    @patch("app.evidence_grounding.get_unambiguous_compound_terms", return_value=["artemisinin"])
    def test_artemisinin_based_combination_therapy_is_not_called_a_derivative(
        self, _terms
    ):
        attribution = assess_compound_attribution({
            "title": "Malaria treatment",
            "evidence_sentence": (
                "Artemisinin-based combination therapy is widely used for "
                "the treatment of malaria."
            ),
        }, "Artemisinin", intent="pharmacological_effect")

        self.assertTrue(attribution["accepted"])
        assessment = self.assess(
            "Artemisinin-based combination therapy is widely used for the "
            "treatment of malaria.",
            attribution=attribution,
        )
        self.assertFalse(assessment["eligible"])
        self.assertEqual(assessment["attribution_scope"], "combination_therapy")


if __name__ == "__main__":
    unittest.main()
