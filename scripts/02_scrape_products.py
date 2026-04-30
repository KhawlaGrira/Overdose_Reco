#!/usr/bin/env python3
"""
Étape 2 : Scraping des produits réels depuis Open Beauty Facts.
Puis recherche de disponibilité en Tunisie via DuckDuckGo.

Usage:
    python scripts/02_scrape_products.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.scrapers.product_scraper import ProductScraper
from src.scrapers.tunisia_scraper import TunisiaScraper
from src.scrapers.edc_scraper import EDCScraper
from src.utils.logger import get_logger

logger = get_logger("script_02")


def main():
    settings = get_settings()
    logger.info("=" * 60)
    logger.info("OVERDOSE Axe 3 — Étape 2 : Scraping Produits")
    logger.info("=" * 60)

    product_scraper = ProductScraper()
    tunisia_scraper = TunisiaScraper()

    try:
        # Phase 1: Scrape products from Open Beauty Facts
        logger.info(f"\n📦 Phase 1 : Open Beauty Facts (max {settings.SCRAPE_MAX_PRODUCTS} produits)")
        products = product_scraper.scrape_all(max_products=settings.SCRAPE_MAX_PRODUCTS)
        logger.info(f"✅ {len(products)} produits récupérés")

        # Phase 2: Detect EDCs
        logger.info("\n🔬 Phase 2 : Détection des EDC")
        edc_scraper = EDCScraper()
        edc_db = edc_scraper.load_database()

        if edc_db:
            products_with_edcs = 0
            for product in products:
                detected = product_scraper.detect_edcs(product, edc_db)
                product["detected_edcs"] = detected
                if detected:
                    products_with_edcs += 1
            logger.info(f"✅ {products_with_edcs}/{len(products)} produits contiennent des EDC")
        else:
            logger.warning("Base EDC non trouvée. Exécutez d'abord 01_scrape_edc.py")

        # Phase 3: Tunisia availability (sample)
        logger.info("\n🇹🇳 Phase 3 : Disponibilité en Tunisie (échantillon)")
        # Only check a subset to be respectful of DuckDuckGo
        sample_size = min(20, len(products))
        sample = products[:sample_size]
        enriched_sample = tunisia_scraper.batch_search(sample)

        # Update products with Tunisia data
        for i, enriched in enumerate(enriched_sample):
            products[i] = enriched

        tunisia_available = sum(1 for p in products if p.get("tunisia", {}).get("available"))
        logger.info(f"✅ {tunisia_available} produits trouvés en Tunisie")

        # Save
        product_scraper.save_products(products)

        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("RÉSUMÉ")
        logger.info("=" * 60)
        logger.info(f"Total produits : {len(products)}")

        brands = {}
        for p in products:
            brand = p.get("brand", "Unknown")
            brands[brand] = brands.get(brand, 0) + 1

        logger.info(f"Marques uniques : {len(brands)}")
        logger.info("Top 10 marques :")
        for brand, count in sorted(brands.items(), key=lambda x: -x[1])[:10]:
            logger.info(f"  {brand}: {count}")

        logger.info(f"\nFichier sauvegardé : {settings.products_path}")
        logger.info("✅ Étape 2 terminée avec succès !")

    finally:
        product_scraper.close()


if __name__ == "__main__":
    main()
