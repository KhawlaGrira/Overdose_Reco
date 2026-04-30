"""
MCP Server — Decision & Interaction Layer (Axe 3).
Exposes 8 tools via Model Context Protocol (JSON-RPC 2.0 / stdio).

Tools:
1. analyze_product      — Full product analysis (Agent 5 + 6)
2. find_alternatives    — Safer product substitution
3. explain_risks        — LLM-powered risk explanation
4. get_user_profile     — User vulnerability assessment
5. batch_analyze        — Analyze multiple products
6. get_edc_info         — Detailed EDC information
7. compare_products     — Side-by-side comparison
8. health_check         — System status
"""

import json
import time
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from src.config.settings import get_settings
from src.scrapers.edc_scraper import EDCScraper
from src.scrapers.product_scraper import ProductScraper
from src.scrapers.tunisia_scraper import TunisiaScraper
from src.engines.substitution_engine import SubstitutionEngine
from src.agents.rl.recommender import RecommenderAgent
from src.agents.llm.explainer import ExplainabilityAgent
from src.utils.logger import get_logger, log_mcp_call

logger = get_logger("mcp_server")


def create_mcp_server() -> Server:
    """Create and configure the MCP server with all tools."""

    server = Server("overdose-decision-layer")
    settings = get_settings()

    # Initialize components (lazy loading)
    _components = {}

    def _get_components():
        if not _components:
            logger.info("Initializing Axe 3 components...")

            # Load EDC database
            edc_scraper = EDCScraper()
            edc_db = edc_scraper.load_database()
            if not edc_db:
                logger.warning("No EDC database found. Run 01_scrape_edc.py first.")
                edc_db = []

            # Load products
            product_scraper = ProductScraper()
            products = product_scraper.load_products()

            _components["edc_db"] = edc_db
            _components["products"] = products
            _components["product_scraper"] = product_scraper
            _components["tunisia_scraper"] = TunisiaScraper()
            _components["substitution_engine"] = SubstitutionEngine(edc_db)
            _components["recommender"] = RecommenderAgent()
            _components["explainer"] = ExplainabilityAgent()

            logger.info(f"Components initialized: {len(edc_db)} EDCs, {len(products)} products")

        return _components

    # === Tool Definitions ===

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name="analyze_product",
                description="Analyse complète d'un produit : détection EDC, recommandation RL, explication LLM. "
                           "Input: product_data (dict avec name, ingredients_text, barcode), "
                           "user_profile (optionnel: is_pregnant, is_child, allergies), "
                           "bio_scores (optionnel: scores biologiques de l'Axe 2).",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "product_data": {
                            "type": "object",
                            "description": "Données produit (name, ingredients_text, barcode)",
                        },
                        "user_profile": {
                            "type": "object",
                            "description": "Profil utilisateur (is_pregnant, is_child, sensitivity_level, allergies)",
                        },
                        "bio_scores": {
                            "type": "object",
                            "description": "Scores biologiques de l'Axe 2 (estrogen_score, androgen_score, etc.)",
                        },
                    },
                    "required": ["product_data"],
                },
            ),
            Tool(
                name="find_alternatives",
                description="Trouve des alternatives plus sûres pour un produit contenant des EDC. "
                           "Scoring 9 dimensions incluant disponibilité en Tunisie.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "product_data": {"type": "object"},
                        "user_profile": {"type": "object"},
                        "top_k": {"type": "integer", "default": 5},
                    },
                    "required": ["product_data"],
                },
            ),
            Tool(
                name="explain_risks",
                description="Explication en langage naturel des risques EDC via Llama 3.3. "
                           "Chain-of-Thought reasoning avec citations scientifiques.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "product_data": {"type": "object"},
                        "recommendation": {"type": "object"},
                        "user_profile": {"type": "object"},
                    },
                    "required": ["product_data", "recommendation"],
                },
            ),
            Tool(
                name="get_user_profile",
                description="Évalue le profil de vulnérabilité d'un utilisateur face aux EDC.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "age": {"type": "integer"},
                        "is_pregnant": {"type": "boolean"},
                        "is_child": {"type": "boolean"},
                        "allergies": {"type": "array", "items": {"type": "string"}},
                        "sensitivity_level": {"type": "number"},
                        "medical_conditions": {"type": "array", "items": {"type": "string"}},
                    },
                },
            ),
            Tool(
                name="batch_analyze",
                description="Analyse multiple produits en une seule requête. "
                           "Retourne un résumé d'exposition cumulée.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "products": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Liste de produits à analyser",
                        },
                        "user_profile": {"type": "object"},
                    },
                    "required": ["products"],
                },
            ),
            Tool(
                name="get_edc_info",
                description="Informations détaillées sur un perturbateur endocrinien spécifique "
                           "(nom, CAS, mécanisme, données PubChem).",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "edc_name": {"type": "string"},
                        "cas_number": {"type": "string"},
                    },
                },
            ),
            Tool(
                name="compare_products",
                description="Comparaison côte-à-côte de deux produits sur les critères de sécurité.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "product_a": {"type": "object"},
                        "product_b": {"type": "object"},
                    },
                    "required": ["product_a", "product_b"],
                },
            ),
            Tool(
                name="health_check",
                description="Vérifie le statut de tous les composants du système.",
                inputSchema={"type": "object", "properties": {}},
            ),
        ]

    # === Tool Implementations ===

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        log_mcp_call(name, arguments)
        components = _get_components()

        try:
            if name == "analyze_product":
                result = _analyze_product(components, arguments)
            elif name == "find_alternatives":
                result = _find_alternatives(components, arguments)
            elif name == "explain_risks":
                result = _explain_risks(components, arguments)
            elif name == "get_user_profile":
                result = _get_user_profile(arguments)
            elif name == "batch_analyze":
                result = _batch_analyze(components, arguments)
            elif name == "get_edc_info":
                result = _get_edc_info(components, arguments)
            elif name == "compare_products":
                result = _compare_products(components, arguments)
            elif name == "health_check":
                result = _health_check(components)
            else:
                result = {"error": f"Unknown tool: {name}"}

            return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]

        except Exception as e:
            logger.error(f"Tool {name} failed: {e}")
            return [TextContent(type="text", text=json.dumps({"error": str(e)}))]

    return server


# === Tool Implementation Functions ===

def _analyze_product(components: dict, args: dict) -> dict:
    """Full product analysis pipeline."""
    product_data = args["product_data"]
    user_profile = args.get("user_profile", {})
    bio_scores = args.get("bio_scores", {})

    # Step 1: Detect EDCs
    product_scraper = components["product_scraper"]
    detected_edcs = product_scraper.detect_edcs(product_data, components["edc_db"])
    product_data["detected_edcs"] = detected_edcs

    # Step 2: RL Recommendation
    recommender = components["recommender"]
    recommendation = recommender.recommend(product_data, user_profile, bio_scores)

    # Step 3: LLM Explanation
    explainer = components["explainer"]
    explanation = explainer.explain_product(product_data, recommendation, user_profile)

    return {
        "product": product_data.get("name", "Unknown"),
        "detected_edcs": detected_edcs,
        "recommendation": recommendation,
        "explanation": explanation,
        "timestamp": time.time(),
    }


def _find_alternatives(components: dict, args: dict) -> dict:
    """Find safer alternatives."""
    product_data = args["product_data"]
    user_profile = args.get("user_profile", {})
    top_k = args.get("top_k", 5)

    # Detect EDCs in original
    product_scraper = components["product_scraper"]
    detected_edcs = product_scraper.detect_edcs(product_data, components["edc_db"])
    product_data["detected_edcs"] = detected_edcs

    # Find alternatives
    engine = components["substitution_engine"]
    candidates = components["products"]
    alternatives = engine.find_alternatives(product_data, candidates, user_profile, top_k)

    return {
        "original_product": product_data.get("name", "Unknown"),
        "edc_count": len(detected_edcs),
        "alternatives": alternatives,
        "dimension_weights": engine.get_dimension_weights(),
    }


def _explain_risks(components: dict, args: dict) -> dict:
    """LLM risk explanation."""
    product_data = args["product_data"]
    recommendation = args["recommendation"]
    user_profile = args.get("user_profile", {})

    explainer = components["explainer"]
    return explainer.explain_product(product_data, recommendation, user_profile)


def _get_user_profile(args: dict) -> dict:
    """Build user vulnerability profile."""
    age = args.get("age", 30)
    is_pregnant = args.get("is_pregnant", False)
    is_child = args.get("is_child", False) or age < 12
    allergies = args.get("allergies", [])
    sensitivity = args.get("sensitivity_level", 0.5)
    conditions = args.get("medical_conditions", [])

    # Calculate vulnerability level
    vulnerability = 0.0
    if is_pregnant:
        vulnerability = 0.9
    elif is_child:
        vulnerability = 0.85
    elif age > 65:
        vulnerability = 0.6

    vulnerability += len(allergies) * 0.05
    vulnerability += len(conditions) * 0.1
    vulnerability = min(1.0, vulnerability)

    return {
        "age": age,
        "age_group": min(age / 80, 1.0),
        "is_pregnant": is_pregnant,
        "is_child": is_child,
        "allergies": allergies,
        "allergy_count": len(allergies),
        "sensitivity_level": sensitivity,
        "medical_conditions": conditions,
        "vulnerability_level": round(vulnerability, 2),
        "vulnerability_class": "critical" if vulnerability > 0.8 else
                              "high" if vulnerability > 0.6 else
                              "moderate" if vulnerability > 0.3 else "low",
        "recommendations": _get_profile_recommendations(is_pregnant, is_child, allergies),
    }


def _get_profile_recommendations(is_pregnant: bool, is_child: bool,
                                  allergies: list) -> list[str]:
    """Generate profile-specific recommendations."""
    recs = []
    if is_pregnant:
        recs.append("Évitez les rétinoïdes, l'acide salicylique et les phtalates")
        recs.append("Privilégiez les produits certifiés bio/naturel")
        recs.append("Consultez votre gynécologue pour tout changement de produits")
    if is_child:
        recs.append("Utilisez uniquement des produits spécifiquement formulés pour enfants")
        recs.append("Évitez les parfums et alcool dans les produits")
        recs.append("Vérifiez la liste INCI avant chaque achat")
    if allergies:
        recs.append(f"Vérifiez l'absence de : {', '.join(allergies)}")
    if not recs:
        recs.append("Scannez régulièrement vos produits avec OVERDOSE")
    return recs


def _batch_analyze(components: dict, args: dict) -> dict:
    """Batch analysis of multiple products."""
    products = args["products"]
    user_profile = args.get("user_profile", {})

    results = []
    total_edcs = 0

    for product in products:
        detected = components["product_scraper"].detect_edcs(product, components["edc_db"])
        product["detected_edcs"] = detected
        rec = components["recommender"].recommend(product, user_profile)

        results.append({
            "name": product.get("name", "Unknown"),
            "edc_count": len(detected),
            "action": rec.get("action", "UNKNOWN"),
            "risk_level": rec.get("risk_level", 0),
        })
        total_edcs += len(detected)

    # Generate summary
    actions = [r["action"] for r in results]

    return {
        "products_analyzed": len(results),
        "total_edcs_detected": total_edcs,
        "results": results,
        "summary": {
            "safe_products": actions.count("KEEP"),
            "reduce_products": actions.count("REDUCE"),
            "substitute_products": actions.count("SUBSTITUTE"),
            "eliminate_products": actions.count("ELIMINATE"),
            "avg_risk": sum(r["risk_level"] for r in results) / max(len(results), 1),
        },
    }


def _get_edc_info(components: dict, args: dict) -> dict:
    """Get detailed EDC information."""
    edc_name = args.get("edc_name", "").lower()
    cas = args.get("cas_number", "")

    for edc in components["edc_db"]:
        if (edc.get("name", "").lower() == edc_name or
            edc.get("cas", "") == cas or
            edc.get("inci", "").lower() == edc_name):
            return {
                "found": True,
                "edc": edc,
            }

    return {"found": False, "message": f"EDC '{edc_name or cas}' not found in database"}


def _compare_products(components: dict, args: dict) -> dict:
    """Compare two products side by side."""
    product_a = args["product_a"]
    product_b = args["product_b"]

    # Detect EDCs in both
    edcs_a = components["product_scraper"].detect_edcs(product_a, components["edc_db"])
    edcs_b = components["product_scraper"].detect_edcs(product_b, components["edc_db"])

    product_a["detected_edcs"] = edcs_a
    product_b["detected_edcs"] = edcs_b

    rec_a = components["recommender"].recommend(product_a)
    rec_b = components["recommender"].recommend(product_b)

    return {
        "product_a": {
            "name": product_a.get("name", "A"),
            "edc_count": len(edcs_a),
            "risk_level": rec_a.get("risk_level", 0),
            "action": rec_a.get("action", "?"),
        },
        "product_b": {
            "name": product_b.get("name", "B"),
            "edc_count": len(edcs_b),
            "risk_level": rec_b.get("risk_level", 0),
            "action": rec_b.get("action", "?"),
        },
        "safer_choice": product_a.get("name", "A") if rec_a.get("risk_level", 1) < rec_b.get("risk_level", 1)
                       else product_b.get("name", "B"),
        "recommendation": f"{'Le produit A' if rec_a.get('risk_level', 1) < rec_b.get('risk_level', 1) else 'Le produit B'} est le choix le plus sûr.",
    }


def _health_check(components: dict) -> dict:
    """System health check."""
    settings = get_settings()

    return {
        "status": "healthy",
        "components": {
            "edc_database": {
                "status": "ok" if components.get("edc_db") else "empty",
                "count": len(components.get("edc_db", [])),
            },
            "products": {
                "status": "ok" if components.get("products") else "empty",
                "count": len(components.get("products", [])),
            },
            "recommender": {
                "status": "ok" if components.get("recommender") else "error",
                "model_loaded": components.get("recommender") is not None and
                               components["recommender"].model is not None,
            },
            "explainer": {
                "status": "ok",
                "groq_configured": bool(settings.GROQ_API_KEY and
                                       settings.GROQ_API_KEY != "gsk_your_key_here"),
                "model": settings.LLM_MODEL,
            },
        },
        "timestamp": time.time(),
    }


async def run_server():
    """Run the MCP server via stdio."""
    server = create_mcp_server()
    logger.info("Starting OVERDOSE MCP Server (Axe 3)...")
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())
