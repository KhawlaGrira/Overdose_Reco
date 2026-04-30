#!/usr/bin/env python3
"""
Étape 6 : Lancer le Dashboard Streamlit interactif.

Usage:
    python scripts/06_run_dashboard.py
    # ou directement :
    streamlit run src/dashboard/app.py
"""

import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import get_logger

logger = get_logger("script_06")


def main():
    logger.info("=" * 60)
    logger.info("OVERDOSE Axe 3 — Étape 6 : Dashboard Streamlit")
    logger.info("=" * 60)

    app_path = Path(__file__).parent.parent / "src" / "dashboard" / "app.py"
    project_root = Path(__file__).parent.parent

    if not app_path.exists():
        logger.error(f"Dashboard non trouvé : {app_path}")
        return

    # Kill any existing Streamlit process on port 8501
    _kill_port(8501)

    logger.info(f"\nLancement du dashboard : {app_path}")
    logger.info("Accédez à : http://localhost:8501")
    logger.info("Ctrl+C pour arrêter\n")

    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(app_path),
             "--server.headless", "true",
             "--server.port", "8501",
             "--server.fileWatcherType", "none"],
            cwd=str(project_root),
        )
    except KeyboardInterrupt:
        logger.info("\nDashboard arrêté.")


def _kill_port(port: int):
    """Kill any process using the given port (cross-platform)."""
    import platform
    try:
        if platform.system() == "Windows":
            # Find PID using netstat, then kill
            result = subprocess.run(
                f'netstat -ano | findstr :{port}',
                shell=True, capture_output=True, text=True
            )
            for line in result.stdout.strip().split('\n'):
                if 'LISTENING' in line:
                    pid = line.strip().split()[-1]
                    subprocess.run(f'taskkill /F /PID {pid}', shell=True,
                                   capture_output=True)
                    logger.info(f"Killed existing process on port {port} (PID {pid})")
        else:
            subprocess.run(f'fuser -k {port}/tcp', shell=True,
                          capture_output=True)
    except Exception:
        pass  # Port not in use — fine


if __name__ == "__main__":
    main()
