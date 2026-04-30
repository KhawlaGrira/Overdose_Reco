#!/usr/bin/env python3
"""
Étape 5 : Démo du pipeline complet.
Simule le flux end-to-end : produit → détection EDC → recommandation → explication.
Fonctionne sans MCP pour tester le pipeline individuellement.

Usage:
    python scripts/05_demo_pipeline.py
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.scrapers.product_scraper import ProductScraper
from src.scrapers.edc_scraper import EDCScraper
from src.engines.substitution_engine import SubstitutionEngine
from src.agents.rl.recommender import RecommenderAgent
from src.agents.llm.explainer import ExplainabilityAgent
from src.utils.logger import get_logger

logger = get_logger("script_05")


def main():
    settings = get_settings()
    logger.info("=" * 60)
    logger.info("OVERDOSE Axe 3 — Étape 5 : Démo Pipeline Complet")
    logger.info("=" * 60)

    # Load data
    edc_scraper = EDCScraper()
    edc_db = edc_scraper.load_database()
    if not edc_db:
        logger.error("Base EDC non trouvée. Exécutez d'abord 01_scrape_edc.py")
        return

    product_scraper = ProductScraper()
    products = product_scraper.load_products()
    if not products:
        logger.error("Produits non trouvés. Exécutez d'abord 02_scrape_products.py")
        return

    logger.info(f"Chargé : {len(edc_db)} EDCs, {len(products)} produits")

    # Initialize agents
    recommender = RecommenderAgent()
    substitution = SubstitutionEngine(edc_db)
    explainer = ExplainabilityAgent()

    # === Démo 1 : Analyse d'un produit avec EDC ===
    logger.info("\n" + "=" * 60)
    logger.info("DÉMO 1 : Analyse d'un produit")
    logger.info("=" * 60)

    # Find a product with ingredients
    demo_product = None
    for p in products:
        if p.get("ingredients_text") and len(p["ingredients_text"]) > 30:
            detected = product_scraper.detect_edcs(p, edc_db)
            if detected:
                p["detected_edcs"] = detected
                demo_product = p
                break

    if not demo_product:
        # Use a synthetic product for demo
        logger.info("Aucun produit avec EDC trouvé, utilisation d'un produit de démo")
        demo_product = {
            "name": "Crème Hydratante Démo",
            "brand": "DemoBrand",
            "barcode": "DEMO001",
            "ingredients_text": "AQUA, GLYCERIN, METHYLPARABEN, PROPYLPARABEN, "
                              "ETHYLHEXYL METHOXYCINNAMATE, FRAGRANCE, DIMETHICONE, "
                              "TOCOPHEROL, PHENOXYETHANOL, BHT",
            "ingredients_tags": [],
            "categories": "moisturizers, face-creams",
        }
        detected = product_scraper.detect_edcs(demo_product, edc_db)
        demo_product["detected_edcs"] = detected

    logger.info(f"\n📦 Produit : {demo_product.get('name', '?')}")
    logger.info(f"   Marque : {demo_product.get('brand', '?')}")

    # Step 1: EDC Detection
    edcs = demo_product.get("detected_edcs", [])
    logger.info(f"\n🔬 Étape 1 — Détection EDC : {len(edcs)} trouvé(s)")
    for edc in edcs:
        logger.info(f"   • {edc['edc_name']} [{edc['severity']}] — {edc['mechanism']}")

    # Step 2: RL Recommendation
    user_profile = {
        "is_pregnant": False,
        "is_child": False,
        "sensitivity_level": 0.5,
        "allergy_count": 0,
    }

    logger.info(f"\n🤖 Étape 2 — Recommandation RL")
    recommendation = recommender.recommend(demo_product, user_profile)
    logger.info(f"   Action : {recommendation['action']}")
    logger.info(f"   Confiance : {recommendation['confidence']:.0%}")
    logger.info(f"   Risque : {recommendation['risk_level']:.0%}")
    for reason in recommendation.get("reasoning", []):
        logger.info(f"   {reason}")

    # Step 3: Find alternatives
    logger.info(f"\n🔄 Étape 3 — Recherche d'alternatives")
    alternatives = substitution.find_alternatives(demo_product, products, user_profile, top_k=3)
    if alternatives:
        for i, alt in enumerate(alternatives):
            alt_product = alt["product"]
            logger.info(f"   Alternative {i+1}: {alt_product.get('name', '?')} "
                       f"({alt_product.get('brand', '?')}) — Score: {alt['total_score']:.3f}")
            for reason in alt["recommendation_reasons"]:
                logger.info(f"      ✓ {reason}")
    else:
        logger.info("   Aucune alternative trouvée dans la base locale")

    # Step 4: LLM Explanation
    logger.info(f"\n💬 Étape 4 — Explication LLM (Groq + Llama 3.3)")
    explanation = explainer.explain_product(demo_product, recommendation, user_profile)
    logger.info(f"\n{explanation.get('explanation', 'Explication non disponible')[:500]}...")

    # Feature importance
    logger.info(f"\n📊 Feature Importance (SHAP-like) :")
    for feat in explanation.get("feature_importance", []):
        bar = "█" * int(feat["importance"] * 20)
        logger.info(f"   {feat['feature']:35s} {bar} {feat['importance']:.2f}")

    # === Démo 2 : Utilisatrice enceinte ===
    logger.info("\n" + "=" * 60)
    logger.info("DÉMO 2 : Même produit — Utilisatrice ENCEINTE")
    logger.info("=" * 60)

    pregnant_profile = {
        "is_pregnant": True,
        "is_child": False,
        "sensitivity_level": 0.8,
        "allergy_count": 0,
    }

    rec_pregnant = recommender.recommend(demo_product, pregnant_profile)
    logger.info(f"\n🤰 Action : {rec_pregnant['action']}")
    logger.info(f"   Confiance : {rec_pregnant['confidence']:.0%}")
    if rec_pregnant.get("safety_override"):
        logger.info(f"   ⚠️ SAFETY OVERRIDE ACTIVÉ : {rec_pregnant.get('reason', '')}")

    for reason in rec_pregnant.get("reasoning", []):
        logger.info(f"   {reason}")

    # === Démo 3 : Batch Analysis ===
    logger.info("\n" + "=" * 60)
    logger.info("DÉMO 3 : Analyse en lot (5 produits)")
    logger.info("=" * 60)

    batch = products[:5]
    for p in batch:
        detected = product_scraper.detect_edcs(p, edc_db)
        p["detected_edcs"] = detected
        rec = recommender.recommend(p, user_profile)
        edc_count = len(detected)
        logger.info(f"   {p.get('name', '?'):40s} | EDC: {edc_count} | {rec['action']:12s} | "
                   f"Risque: {rec['risk_level']:.0%}")

    logger.info("\n" + "=" * 60)
    logger.info("✅ Pipeline complet exécuté avec succès !")
    logger.info("=" * 60)

    # Save demo results
    demo_results = {
        "demo_product": {
            "name": demo_product.get("name"),
            "edcs_detected": len(edcs),
            "recommendation": recommendation["action"],
            "risk_level": recommendation["risk_level"],
        },
        "pregnant_override": {
            "action": rec_pregnant["action"],
            "safety_override": rec_pregnant.get("safety_override", False),
        },
        "alternatives_found": len(alternatives),
    }

    results_path = Path(settings.DATA_DIR) / "demo_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(demo_results, f, indent=2, ensure_ascii=False)
    logger.info(f"\nRésultats sauvegardés : {results_path}")


if __name__ == "__main__":
    main()
