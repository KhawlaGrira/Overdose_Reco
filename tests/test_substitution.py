"""Tests for SubstitutionEngine — 15 tests."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.engines.substitution_engine import SubstitutionEngine, WEIGHTS


EDC_DB = [
    {"name": "Methylparaben", "inci": "METHYLPARABEN", "cas": "99-76-3",
     "category": "paraben", "mechanism": "E", "severity": "moderate", "risk_score": 40},
    {"name": "BPA", "inci": "BISPHENOL A", "cas": "80-05-7",
     "category": "bisphenol", "mechanism": "E+T", "severity": "critical", "risk_score": 90},
]


class TestSubstitutionEngine:
    def setup_method(self):
        self.engine = SubstitutionEngine(EDC_DB)

    def test_weights_sum_one(self):
        assert abs(sum(WEIGHTS.values()) - 1.0) < 0.01

    def test_weights_nine_dimensions(self):
        assert len(WEIGHTS) == 9

    def test_edc_free_clean(self):
        score = self.engine._score_edc_free({"ingredients_text": "AQUA, GLYCERIN"})
        assert score == 1.0

    def test_edc_free_dirty(self):
        score = self.engine._score_edc_free({"ingredients_text": "AQUA, METHYLPARABEN, BISPHENOL A"})
        assert score < 0.5

    def test_edc_free_unknown(self):
        score = self.engine._score_edc_free({"ingredients_text": ""})
        assert score == 0.5

    def test_category_match_same(self):
        a = {"categories": "moisturizers, face-creams"}
        b = {"categories": "moisturizers, face-creams"}
        assert self.engine._score_category_match(a, b) == 1.0

    def test_category_match_different(self):
        a = {"categories": "shampoos"}
        b = {"categories": "lipsticks"}
        assert self.engine._score_category_match(a, b) == 0.0

    def test_brand_trust_known(self):
        assert self.engine._score_brand_trust({"brand": "bioderma"}) == 1.0

    def test_brand_trust_unknown(self):
        assert self.engine._score_brand_trust({"brand": "unknownbrand123"}) == 0.4

    def test_price_cheaper(self):
        orig = {"tunisia": {"price_tnd": 30}}
        cand = {"tunisia": {"price_tnd": 25}}
        assert self.engine._score_price_ratio(orig, cand) == 1.0

    def test_price_much_expensive(self):
        orig = {"tunisia": {"price_tnd": 20}}
        cand = {"tunisia": {"price_tnd": 50}}
        assert self.engine._score_price_ratio(orig, cand) < 0.3

    def test_tunisia_available(self):
        assert self.engine._score_tunisia_available({"tunisia": {"available": True, "price_tnd": 30}}) == 1.0
        assert self.engine._score_tunisia_available({"tunisia": {"available": False}}) == 0.1

    def test_cross_tox_allergy_zero(self):
        score = self.engine._score_cross_toxicity(
            {"ingredients_text": "AQUA, NICKEL"},
            {"allergies": ["NICKEL"]},
        )
        assert score == 0.0

    def test_find_alternatives_returns_list(self):
        product = {"barcode": "X", "name": "P", "detected_edcs": [EDC_DB[0]],
                   "ingredients_text": "METHYLPARABEN", "ingredients_tags": [], "categories": "cream"}
        candidates = [
            {"barcode": "Y", "name": "Alt", "brand": "bioderma", "ingredients_text": "AQUA, GLYCERIN",
             "ingredients_tags": [], "categories": "cream", "labels": "bio", "ecoscore": "a",
             "tunisia": {"available": True, "price_tnd": 25}},
        ]
        alts = self.engine.find_alternatives(product, candidates, top_k=3)
        assert isinstance(alts, list)

    def test_reasons_generated(self):
        scores = {"edc_free": 1.0, "category_match": 0.8, "ingredient_similarity": 0.5,
                  "brand_trust": 1.0, "price_ratio": 0.9, "tunisia_available": 1.0,
                  "eco_score": 0.8, "label_safety": 0.7, "cross_toxicity": 1.0}
        reasons = self.engine._generate_reasons(scores, {"brand": "bioderma", "tunisia": {"price_tnd": 20, "store": "coquette.tn"}})
        assert len(reasons) > 0
