"""Tests for MCP Server — 10 tests."""
import sys
import json
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.mcp.server import (
    _get_user_profile, _get_profile_recommendations, _health_check
)


class TestUserProfile:
    def test_default_profile(self):
        p = _get_user_profile({"age": 30})
        assert p["age"] == 30
        assert p["vulnerability_class"] in ["low", "moderate", "high", "critical"]

    def test_pregnant_critical(self):
        p = _get_user_profile({"age": 28, "is_pregnant": True})
        assert p["vulnerability_level"] >= 0.8
        assert p["vulnerability_class"] == "critical"

    def test_child_critical(self):
        p = _get_user_profile({"age": 5, "is_child": True})
        assert p["vulnerability_class"] == "critical"

    def test_allergies_increase_vulnerability(self):
        p1 = _get_user_profile({"age": 30})
        p2 = _get_user_profile({"age": 30, "allergies": ["Parfum", "Nickel", "Latex"]})
        assert p2["vulnerability_level"] > p1["vulnerability_level"]

    def test_auto_child_detection(self):
        p = _get_user_profile({"age": 8})
        assert p["is_child"]

    def test_recommendations_pregnant(self):
        recs = _get_profile_recommendations(True, False, [])
        assert any("enceinte" in r.lower() or "grossesse" in r.lower() or "rétinoïdes" in r.lower() for r in recs)

    def test_recommendations_child(self):
        recs = _get_profile_recommendations(False, True, [])
        assert any("enfant" in r.lower() for r in recs)

    def test_recommendations_allergies(self):
        recs = _get_profile_recommendations(False, False, ["Nickel"])
        assert any("Nickel" in r for r in recs)


class TestHealthCheck:
    def test_health_returns_status(self):
        components = {"edc_db": [{"name": "x"}], "products": [], "recommender": None}
        result = _health_check(components)
        assert result["status"] == "healthy"
        assert "components" in result

    def test_health_counts(self):
        components = {"edc_db": [1, 2, 3], "products": [1], "recommender": None}
        result = _health_check(components)
        assert result["components"]["edc_database"]["count"] == 3
