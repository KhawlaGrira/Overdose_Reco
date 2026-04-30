#!/usr/bin/env python3
"""
Étape 1 : Scraping de la base de données EDC depuis PubChem.
Enrichit les 150+ EDC connus avec des données moléculaires réelles.

Usage:
    python scripts/01_scrape_edc.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.scrapers.edc_scraper import EDCScraper
from src.utils.logger import get_logger

logger = get_logger("script_01")


def main():
    settings = get_settings()
    logger.info("=" * 60)
    logger.info("OVERDOSE Axe 3 — Étape 1 : Scraping EDC Database")
    logger.info("=" * 60)

    scraper = EDCScraper()

    try:
        # Build enriched database
        logger.info(f"Scraping jusqu'à {settings.SCRAPE_MAX_EDC} EDCs depuis PubChem...")
        edcs = scraper.build_database(max_items=settings.SCRAPE_MAX_EDC)

        # Save
        scraper.save_database(edcs)

        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("RÉSUMÉ")
        logger.info("=" * 60)
        logger.info(f"Total EDCs : {len(edcs)}")

        # Category breakdown
        categories = {}
        for edc in edcs:
            cat = edc.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1

        for cat, count in sorted(categories.items()):
            logger.info(f"  {cat}: {count}")

        # Severity breakdown
        severities = {}
        for edc in edcs:
            sev = edc.get("severity", "unknown")
            severities[sev] = severities.get(sev, 0) + 1

        logger.info("\nSévérité :")
        for sev, count in sorted(severities.items()):
            logger.info(f"  {sev}: {count}")

        # PubChem enrichment rate
        enriched = sum(1 for e in edcs if e.get("pubchem"))
        logger.info(f"\nEnrichissement PubChem : {enriched}/{len(edcs)} ({enriched/len(edcs)*100:.0f}%)")

        logger.info(f"\nFichier sauvegardé : {settings.edc_database_path}")
        logger.info("✅ Étape 1 terminée avec succès !")

    finally:
        scraper.close()


if __name__ == "__main__":
    main()
