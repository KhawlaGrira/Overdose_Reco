"""Tests for FastAPI schemas — 12 tests."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestAPISchemas:
    def test_product_valid(self):
        from src.api.app import ProductInput
        assert ProductInput(name="X", ingredients_text="AQUA").name == "X"

    def test_product_empty_name(self):
        from src.api.app import ProductInput
        with pytest.raises(Exception):
            ProductInput(name="")

    def test_user_defaults(self):
        from src.api.app import UserProfile
        u = UserProfile()
        assert not u.is_pregnant and u.sensitivity_level == 0.5

    def test_user_sensitivity_range(self):
        from src.api.app import UserProfile
        with pytest.raises(Exception):
            UserProfile(sensitivity_level=5.0)

    def test_predict_request(self):
        from src.api.app import PredictRequest, ProductInput
        r = PredictRequest(product=ProductInput(name="T"))
        assert r.user_profile is None

    def test_predict_with_profile(self):
        from src.api.app import PredictRequest, ProductInput, UserProfile
        r = PredictRequest(product=ProductInput(name="T"), user_profile=UserProfile(is_pregnant=True))
        assert r.user_profile.is_pregnant

    def test_batch_max(self):
        from src.api.app import BatchRequest, ProductInput
        r = BatchRequest(products=[ProductInput(name=f"P{i}") for i in range(50)])
        assert len(r.products) == 50

    def test_batch_empty(self):
        from src.api.app import BatchRequest
        with pytest.raises(Exception):
            BatchRequest(products=[])

    def test_alternatives_top_k(self):
        from src.api.app import AlternativesRequest, ProductInput
        assert AlternativesRequest(product=ProductInput(name="X"), top_k=10).top_k == 10

    def test_recommendation_response(self):
        from src.api.app import RecommendationResponse
        r = RecommendationResponse(product_name="T", action="KEEP", confidence=0.85,
            risk_level=0, edc_count=0, edcs_detected=[], reasoning=[], processing_time_ms=10)
        assert r.action == "KEEP"

    def test_health_response(self):
        from src.api.app import HealthResponse
        assert HealthResponse(status="ok", edc_count=55, products_count=200,
            model_loaded=True, llm_configured=True, uptime_seconds=60).status == "ok"

    def test_metrics_response(self):
        from src.api.app import MetricsResponse
        m = MetricsResponse(total_requests=100, total_products_analyzed=80,
            avg_response_time_ms=25, edc_detection_rate=0.12,
            action_distribution={"KEEP": 60}, top_edcs_detected=[])
        assert m.total_requests == 100
