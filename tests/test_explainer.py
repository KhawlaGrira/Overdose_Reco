"""Tests for Explainer + Validator — 12 tests."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.agents.llm.validator import LegalValidator, DISCLAIMERS
from src.agents.llm.prompts import PromptTemplates
from src.agents.llm.explainer import ExplainabilityAgent


class TestLegalValidator:
    def test_valid_text(self):
        ok, issues = LegalValidator.validate_response("Ce produit contient des parabènes.")
        assert ok and len(issues) == 0

    def test_prohibited_diagnosis(self):
        ok, _ = LegalValidator.validate_response("Ce produit cause le cancer.")
        assert not ok

    def test_prohibited_treatment(self):
        ok, _ = LegalValidator.validate_response("Arrêtez immédiatement votre traitement.")
        assert not ok

    def test_sanitize(self):
        out = LegalValidator.sanitize_response("Ce produit cause le cancer.")
        assert "cause" not in out.lower() or "pourrait" in out.lower()

    def test_disclaimer_default(self):
        out = LegalValidator.add_disclaimers("Test")
        assert "informatif" in out.lower() or "avertissement" in out.lower()

    def test_disclaimer_pregnant(self):
        out = LegalValidator.add_disclaimers("Test", {"is_pregnant": True})
        assert "grossesse" in out.lower() or "enceinte" in out.lower()

    def test_disclaimer_child(self):
        out = LegalValidator.add_disclaimers("Test", {"is_child": True})
        assert "enfant" in out.lower() or "pédiatrique" in out.lower()

    def test_validate_and_fix(self):
        out = LegalValidator.validate_and_fix("Ce produit cause le cancer.", {"is_pregnant": True}, True)
        assert "avertissement" in out.lower() or "informatif" in out.lower()


class TestPromptTemplates:
    def test_system_prompt_exists(self):
        assert len(PromptTemplates.SYSTEM_PROMPT) > 100

    def test_explain_product_risk(self):
        prompt = PromptTemplates.explain_product_risk(
            "Crème X", [{"edc_name": "BPA", "cas": "80-05-7", "category": "bisphenol",
                         "mechanism": "E", "severity": "critical", "risk_score": 90}],
            {"action": "ELIMINATE", "risk_level": 0.9},
        )
        assert "BPA" in prompt and "ELIMINATE" in prompt

    def test_explain_alternative(self):
        prompt = PromptTemplates.explain_alternative(
            {"name": "A"}, {"name": "B"},
            {"edc_free": 0.9, "category_match": 0.8, "ingredient_similarity": 0.5,
             "brand_trust": 0.7, "price_ratio": 0.8, "tunisia_available": 1.0,
             "eco_score": 0.6, "label_safety": 0.7, "cross_toxicity": 0.9},
        )
        assert "Alternative" in prompt or "alternative" in prompt


class TestExplainabilityAgent:
    def test_init(self):
        agent = ExplainabilityAgent()
        assert agent is not None

    def test_fallback(self):
        agent = ExplainabilityAgent()
        out = agent._template_fallback("test")
        assert len(out) > 50
