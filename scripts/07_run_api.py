#!/usr/bin/env python3
"""
Étape 7 : Lancer l'API FastAPI.
Usage: python scripts/07_run_api.py
Doc Swagger : http://localhost:8000/docs
"""
import sys, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.utils.logger import get_logger
logger = get_logger("script_07")

def main():
    logger.info("=" * 60)
    logger.info("OVERDOSE Axe 3 — API FastAPI")
    logger.info("=" * 60)
    logger.info("  POST /predict, /explain, /alternatives, /batch")
    logger.info("  GET  /health, /metrics, /edc/{name}")
    logger.info("  Swagger: http://localhost:8000/docs\n")
    try:
        subprocess.run([sys.executable, "-m", "uvicorn", "src.api.app:app",
            "--host", "0.0.0.0", "--port", "8000", "--reload"],
            cwd=str(Path(__file__).parent.parent))
    except KeyboardInterrupt:
        logger.info("\nAPI arrêtée.")

if __name__ == "__main__":
    main()
