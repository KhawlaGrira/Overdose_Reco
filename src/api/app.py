"""
OVERDOSE Axe 3 — FastAPI REST API.
Endpoints: /predict, /explain, /alternatives, /batch, /health, /metrics, /edc/{name}
"""

import time
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config.settings import get_settings
from src.scrapers.product_scraper import ProductScraper
from src.scrapers.edc_scraper import EDCScraper
from src.engines.substitution_engine import SubstitutionEngine
from src.agents.rl.recommender import RecommenderAgent
from src.agents.llm.explainer import ExplainabilityAgent
from src.utils.logger import get_logger

logger = get_logger("api")


# ── Pydantic Schemas ──

class UserProfile(BaseModel):
    is_pregnant: bool = False
    is_child: bool = False
    sensitivity_level: float = Field(default=0.5, ge=0.0, le=1.0)
    allergies: list[str] = Field(default_factory=list)
    age: Optional[int] = Field(default=None, ge=0, le=120)

class ProductInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=500)
    brand: str = ""
    ingredients_text: str = ""
    ingredients_tags: list[str] = Field(default_factory=list)
    barcode: str = ""
    categories: str = ""

class PredictRequest(BaseModel):
    product: ProductInput
    user_profile: Optional[UserProfile] = None
    bio_scores: Optional[dict] = None

class BatchRequest(BaseModel):
    products: list[ProductInput] = Field(..., min_length=1, max_length=50)
    user_profile: Optional[UserProfile] = None

class AlternativesRequest(BaseModel):
    product: ProductInput
    user_profile: Optional[UserProfile] = None
    top_k: int = Field(default=5, ge=1, le=20)

class ExplainRequest(BaseModel):
    product: ProductInput
    recommendation: dict
    user_profile: Optional[UserProfile] = None

class RecommendationResponse(BaseModel):
    product_name: str
    action: str
    confidence: float
    risk_level: float
    edc_count: int
    edcs_detected: list[dict]
    reasoning: list[str]
    safety_override: bool = False
    processing_time_ms: float

class HealthResponse(BaseModel):
    status: str
    edc_count: int
    products_count: int
    model_loaded: bool
    llm_configured: bool
    uptime_seconds: float

class MetricsResponse(BaseModel):
    total_requests: int
    total_products_analyzed: int
    avg_response_time_ms: float
    edc_detection_rate: float
    action_distribution: dict
    top_edcs_detected: list[dict]


# ── App State ──

class AppState:
    def __init__(self):
        self.settings = get_settings()
        self.edc_db: list = []
        self.products: list = []
        self.product_scraper = None
        self.substitution_engine = None
        self.recommender = None
        self.explainer = None
        self.start_time = time.time()
        self.total_requests = 0
        self.total_products_analyzed = 0
        self.response_times: list[float] = []
        self.action_counts = {"KEEP": 0, "REDUCE": 0, "SUBSTITUTE": 0, "ELIMINATE": 0}
        self.edc_detections: dict[str, int] = {}

    def load(self):
        logger.info("Loading API components...")
        edc_scraper = EDCScraper()
        self.edc_db = edc_scraper.load_database()
        self.product_scraper = ProductScraper()
        self.products = self.product_scraper.load_products()
        self.substitution_engine = SubstitutionEngine(self.edc_db)
        try:
            self.recommender = RecommenderAgent()
        except Exception as e:
            logger.warning(f"RL model: {e}")
        try:
            self.explainer = ExplainabilityAgent()
        except Exception as e:
            logger.warning(f"LLM: {e}")
        logger.info(f"API ready: {len(self.edc_db)} EDCs, {len(self.products)} products")

    def track(self, action: str, elapsed_ms: float, edcs: list):
        self.total_requests += 1
        self.total_products_analyzed += 1
        self.response_times.append(elapsed_ms)
        if len(self.response_times) > 1000:
            self.response_times = self.response_times[-500:]
        if action in self.action_counts:
            self.action_counts[action] += 1
        for e in edcs:
            n = e.get("edc_name", "?")
            self.edc_detections[n] = self.edc_detections.get(n, 0) + 1


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.load()
    yield

app = FastAPI(
    title="OVERDOSE — Axe 3 API",
    description="Analyse de produits cosmétiques — détection EDC + recommandation RL + explication LLM",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── Endpoints ──

@app.post("/predict", response_model=RecommendationResponse)
async def predict(req: PredictRequest):
    t0 = time.time()
    product_dict = req.product.model_dump()
    user_dict = req.user_profile.model_dump() if req.user_profile else {}
    user_dict["allergy_count"] = len(user_dict.get("allergies", []))

    detected = state.product_scraper.detect_edcs(product_dict, state.edc_db)
    product_dict["detected_edcs"] = detected

    if not state.recommender:
        raise HTTPException(503, "RL model not loaded")
    rec = state.recommender.recommend(product_dict, user_dict, req.bio_scores or {})

    elapsed = (time.time() - t0) * 1000
    state.track(rec.get("action", "?"), elapsed, detected)

    return RecommendationResponse(
        product_name=req.product.name, action=rec.get("action", "?"),
        confidence=rec.get("confidence", 0), risk_level=rec.get("risk_level", 0),
        edc_count=len(detected), edcs_detected=detected,
        reasoning=rec.get("reasoning", []),
        safety_override=rec.get("safety_override", False),
        processing_time_ms=round(elapsed, 2),
    )


@app.post("/explain")
async def explain(req: ExplainRequest):
    if not state.explainer:
        raise HTTPException(503, "LLM not configured")
    product_dict = req.product.model_dump()
    user_dict = req.user_profile.model_dump() if req.user_profile else {}
    return state.explainer.explain_product(product_dict, req.recommendation, user_dict)


@app.post("/alternatives")
async def alternatives(req: AlternativesRequest):
    product_dict = req.product.model_dump()
    user_dict = req.user_profile.model_dump() if req.user_profile else {}
    detected = state.product_scraper.detect_edcs(product_dict, state.edc_db)
    product_dict["detected_edcs"] = detected
    alts = state.substitution_engine.find_alternatives(product_dict, state.products, user_dict, req.top_k)
    return {"product": req.product.name, "edc_count": len(detected), "alternatives": alts}


@app.post("/batch")
async def batch(req: BatchRequest):
    user_dict = req.user_profile.model_dump() if req.user_profile else {}
    user_dict["allergy_count"] = len(user_dict.get("allergies", []))
    results = []
    for prod in req.products:
        pd = prod.model_dump()
        det = state.product_scraper.detect_edcs(pd, state.edc_db)
        pd["detected_edcs"] = det
        if state.recommender:
            r = state.recommender.recommend(pd, user_dict)
            results.append({"name": prod.name, "edc_count": len(det),
                           "action": r.get("action"), "risk_level": r.get("risk_level", 0)})
    actions = [r["action"] for r in results]
    return {"count": len(results), "results": results,
            "summary": {a: actions.count(a) for a in ["KEEP", "REDUCE", "SUBSTITUTE", "ELIMINATE"]}}


@app.get("/health", response_model=HealthResponse)
async def health():
    s = get_settings()
    return HealthResponse(
        status="healthy", edc_count=len(state.edc_db), products_count=len(state.products),
        model_loaded=state.recommender is not None and state.recommender.model is not None,
        llm_configured=bool(s.GROQ_API_KEY and s.GROQ_API_KEY != "gsk_your_key_here"),
        uptime_seconds=round(time.time() - state.start_time, 1),
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    avg = sum(state.response_times) / max(len(state.response_times), 1)
    top = sorted(state.edc_detections.items(), key=lambda x: -x[1])[:10]
    total_det = sum(state.edc_detections.values())
    return MetricsResponse(
        total_requests=state.total_requests,
        total_products_analyzed=state.total_products_analyzed,
        avg_response_time_ms=round(avg, 2),
        edc_detection_rate=round(total_det / max(state.total_products_analyzed, 1), 4),
        action_distribution=state.action_counts,
        top_edcs_detected=[{"name": n, "count": c} for n, c in top],
    )


@app.get("/edc/{name}")
async def get_edc(name: str):
    nl = name.lower()
    for edc in state.edc_db:
        if edc.get("name", "").lower() == nl or edc.get("inci", "").lower() == nl or edc.get("cas") == name:
            return {"found": True, "edc": edc}
    raise HTTPException(404, f"EDC '{name}' not found")
