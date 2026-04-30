#!/usr/bin/env python3
"""
Étape 4 : Lancer le MCP Server (Decision & Interaction Layer).
Ce serveur expose 8 tools via le Model Context Protocol.

Usage:
    python scripts/04_run_mcp_server.py
"""

import sys
import asyncio
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mcp.server import run_server
from src.utils.logger import get_logger

logger = get_logger("script_04")


def main():
    logger.info("=" * 60)
    logger.info("OVERDOSE Axe 3 — Étape 4 : MCP Server")
    logger.info("=" * 60)
    logger.info("")
    logger.info("Tools exposés :")
    logger.info("  1. analyze_product      — Analyse complète")
    logger.info("  2. find_alternatives    — Substitution sûre")
    logger.info("  3. explain_risks        — Explication LLM")
    logger.info("  4. get_user_profile     — Profil vulnérabilité")
    logger.info("  5. batch_analyze        — Analyse en lot")
    logger.info("  6. get_edc_info         — Info EDC détaillée")
    logger.info("  7. compare_products     — Comparaison produits")
    logger.info("  8. health_check         — Status système")
    logger.info("")
    logger.info("Protocole : JSON-RPC 2.0 / stdio")
    logger.info("En attente de connexion MCP client...")
    logger.info("")

    asyncio.run(run_server())


if __name__ == "__main__":
    main()
