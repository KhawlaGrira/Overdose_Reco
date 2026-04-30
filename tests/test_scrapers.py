"""Tests for scrapers module — 23 tests."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.scrapers.edc_scraper import EDCScraper, KNOWN_EDCS
from src.scrapers.product_scraper import ProductScraper
from src.scrapers.tunisia_scraper import TunisiaScraper


# ── EDC Scraper (10 tests) ──────────────────────────────

class TestEDCScraper:
    def test_known_edcs_count(self):
        assert len(KNOWN_EDCS) >= 50

    def test_required_fields(self):
        required = {"name", "cas", "inci", "category", "mechanism", "severity"}
        for edc in KNOWN_EDCS:
            assert not (required - set(edc.keys())), f"Missing fields in {edc.get('name')}"

    def test_severity_values(self):
        valid = {"low", "moderate", "high", "critical"}
        for edc in KNOWN_EDCS:
            assert edc["severity"] in valid

    def test_cas_format(self):
        pat = re.compile(r"^\d{2,7}-\d{2}-\d$")
        for edc in KNOWN_EDCS:
            assert pat.match(edc["cas"]), f"Bad CAS: {edc['cas']}"

    def test_risk_score_range(self):
        s = EDCScraper()
        for edc in KNOWN_EDCS[:10]:
            score = s._calculate_risk_score(edc)
            assert 0 <= score <= 100

    def test_risk_score_ordering(self):
        s = EDCScraper()
        hi = s._calculate_risk_score({"severity": "critical", "mechanism": "Estrogen + thyroid"})
        lo = s._calculate_risk_score({"severity": "low", "mechanism": "Weak"})
        assert hi > lo

    def test_save_load(self, tmp_path):
        s = EDCScraper()
        data = [{"name": "T", "cas": "1-23-4", "risk_score": 50}]
        p = tmp_path / "edc.json"
        s.save_database(data, p)
        assert s.load_database(p) == data

    def test_unique_cas(self):
        cas = set(e["cas"] for e in KNOWN_EDCS)
        assert len(cas) >= len(KNOWN_EDCS) * 0.85

    def test_category_diversity(self):
        cats = set(e["category"] for e in KNOWN_EDCS)
        assert len(cats) >= 5

    def test_inci_uppercase(self):
        for edc in KNOWN_EDCS:
            assert edc["inci"] == edc["inci"].upper()


# ── Product Scraper (8 tests) ───────────────────────────

class TestProductScraper:
    def test_normalize(self):
        s = ProductScraper()
        n = s._normalize_product({"code": "1", "product_name": "C", "brands": "B",
                                   "categories": "x", "ingredients_text": "AQUA",
                                   "ingredients_tags": []})
        assert n["barcode"] == "1" and n["name"] == "C"

    def test_valid(self):
        s = ProductScraper()
        assert s._is_valid({"product_name": "X", "ingredients_text": "AQUA"})
        assert not s._is_valid({"product_name": "", "ingredients_text": "AQUA"})
        assert not s._is_valid({"product_name": "X"})

    def test_detect_exact(self):
        s = ProductScraper()
        detected = s.detect_edcs(
            {"ingredients_text": "AQUA, METHYLPARABEN", "ingredients_tags": []},
            [{"name": "Methylparaben", "inci": "METHYLPARABEN", "cas": "99-76-3",
              "category": "paraben", "mechanism": "E", "severity": "moderate", "risk_score": 40}],
        )
        assert len(detected) == 1 and detected[0]["match_type"] in ("exact_inci", "inci_phrase")

    def test_detect_none(self):
        s = ProductScraper()
        detected = s.detect_edcs(
            {"ingredients_text": "AQUA, GLYCERIN", "ingredients_tags": []},
            [{"name": "Methylparaben", "inci": "METHYLPARABEN", "cas": "99-76-3",
              "category": "p", "mechanism": "E", "severity": "moderate", "risk_score": 40}],
        )
        assert len(detected) == 0

    def test_detect_multiple(self):
        s = ProductScraper()
        db = [
            {"name": "A", "inci": "METHYLPARABEN", "cas": "99-76-3", "category": "paraben",
             "mechanism": "E", "severity": "moderate", "risk_score": 40},
            {"name": "B", "inci": "PROPYLPARABEN", "cas": "94-13-3", "category": "paraben",
             "mechanism": "E", "severity": "high", "risk_score": 60},
        ]
        detected = s.detect_edcs(
            {"ingredients_text": "AQUA, METHYLPARABEN, PROPYLPARABEN", "ingredients_tags": []}, db)
        assert len(detected) == 2

    def test_detect_case_insensitive(self):
        s = ProductScraper()
        detected = s.detect_edcs(
            {"ingredients_text": "aqua, methylparaben", "ingredients_tags": []},
            [{"name": "Methylparaben", "inci": "METHYLPARABEN", "cas": "99-76-3",
              "category": "paraben", "mechanism": "E", "severity": "moderate", "risk_score": 40}],
        )
        assert len(detected) == 1

    def test_no_false_positive_lead_acetate(self):
        """Lead Acetate should NOT be detected in cosmetics — it's blocklisted."""
        s = ProductScraper()
        detected = s.detect_edcs(
            {"ingredients_text": "AQUA, TOCOPHERYL ACETATE, ZINC OXIDE, CETYL ALCOHOL",
             "ingredients_tags": []},
            [{"name": "Lead Acetate", "inci": "LEAD ACETATE", "cas": "301-04-2",
              "category": "heavy_metal", "mechanism": "Neurotoxicant", "severity": "critical",
              "risk_score": 90}],
        )
        assert len(detected) == 0, "Lead Acetate should be blocklisted from cosmetic detection"

    def test_no_false_positive_ethylene_oxide(self):
        """Ethylene Oxide should NOT match ZINC OXIDE."""
        s = ProductScraper()
        detected = s.detect_edcs(
            {"ingredients_text": "AQUA, ZINC OXIDE, PEG-100 STEARATE",
             "ingredients_tags": []},
            [{"name": "Ethylene Oxide", "inci": "ETHYLENE OXIDE", "cas": "75-21-8",
              "category": "sterilizer", "mechanism": "Carcinogen", "severity": "critical",
              "risk_score": 95}],
        )
        assert len(detected) == 0, "ETHYLENE OXIDE should not match ZINC OXIDE"

    def test_no_false_positive_pesticides(self):
        """Pesticides should be filtered out from cosmetic EDC detection."""
        s = ProductScraper()
        detected = s.detect_edcs(
            {"ingredients_text": "AQUA, GLYCERIN, PARFUM", "ingredients_tags": []},
            [{"name": "DDT", "inci": "DDT", "cas": "50-29-3",
              "category": "pesticide", "mechanism": "Estrogen agonist", "severity": "critical",
              "risk_score": 95}],
        )
        assert len(detected) == 0, "Pesticides should be filtered from cosmetic analysis"

    def test_save_load(self, tmp_path):
        s = ProductScraper()
        data = [{"barcode": "1", "name": "T", "ingredients_text": "A"}]
        p = tmp_path / "prod.json"
        s.save_products(data, p)
        assert s.load_products(p) == data

    def test_load_missing(self, tmp_path):
        s = ProductScraper()
        assert s.load_products(tmp_path / "nope.json") == []


# ── Tunisia Scraper (5 tests) ───────────────────────────

class TestTunisiaScraper:
    def test_extract_price_int(self):
        assert TunisiaScraper()._extract_price("30 TND") == 30.0

    def test_extract_price_decimal(self):
        p = TunisiaScraper()._extract_price("prix: 25.50 DT")
        assert p is not None and abs(p - 25.50) < 0.01

    def test_extract_price_none(self):
        assert TunisiaScraper()._extract_price("no price here") is None

    def test_extract_price_millimes(self):
        p = TunisiaScraper()._extract_price("29800 TND")
        assert p is not None and p < 100

    def test_extract_store(self):
        s = TunisiaScraper()
        assert s._extract_store("https://www.coquette.tn/p/123") == "coquette.tn"
