#!/usr/bin/env python3
"""
Étape 3 : Entraînement du modèle DQN.
Compare 3 variantes : DQN, Double DQN, Dueling DQN.
Génère les courbes d'entraînement pour la soutenance.

Usage:
    python scripts/03_train_rl.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.agents.rl.trainer import RLTrainer
from src.utils.logger import get_logger

logger = get_logger("script_03")


def main():
    settings = get_settings()
    logger.info("=" * 60)
    logger.info("OVERDOSE Axe 3 — Étape 3 : Entraînement RL")
    logger.info("=" * 60)

    trainer = RLTrainer()

    logger.info(f"\nParamètres :")
    logger.info(f"  Total timesteps : {settings.RL_TOTAL_TIMESTEPS}")
    logger.info(f"  Learning rate : {settings.RL_LEARNING_RATE}")
    logger.info(f"  Batch size : {settings.RL_BATCH_SIZE}")
    logger.info(f"  Gamma : {settings.RL_GAMMA}")

    # Train all 3 variants
    logger.info("\n🏋️ Entraînement des 3 variantes DQN...\n")
    results = trainer.train_all_variants(settings.RL_TOTAL_TIMESTEPS)

    # Generate comparison plots
    logger.info("\n📊 Génération des courbes de comparaison...")
    trainer.plot_training_curves(results)

    # Save best model
    logger.info("\n💾 Sauvegarde du meilleur modèle...")
    best = trainer.save_best_model(results)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("RÉSUMÉ")
    logger.info("=" * 60)

    for variant, data in results.items():
        sens = data["safety_sensitivity"]
        logger.info(f"\n{variant.upper()} :")
        logger.info(f"  Mean Reward : {data['mean_reward']:.3f} ± {data['std_reward']:.3f}")
        logger.info(f"  Sensitivity globale : {sens['overall_sensitivity']*100:.1f}%")
        logger.info(f"  Protection vulnérables : {sens['vulnerable_accuracy']*100:.1f}%")
        logger.info(f"  Détection critique : {sens['critical_accuracy']*100:.1f}%")

    logger.info(f"\n🏆 Meilleur modèle : {best}")
    logger.info(f"Courbes sauvegardées : {settings.training_curve_path}")
    logger.info(f"Modèle sauvegardé : {settings.model_path}")
    logger.info("✅ Étape 3 terminée avec succès !")


if __name__ == "__main__":
    main()
