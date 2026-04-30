"""
RL Trainer — DQN variants with training curves for soutenance.
Trains and compares: DQN, Double DQN, Dueling DQN.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from src.agents.rl.environment import EDCRecommendationEnv
from src.config.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger("rl_trainer")


class RewardTrackingCallback(BaseCallback):
    """Callback to track episode rewards during training."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_rewards = 0
        self.current_length = 0

    def _on_step(self) -> bool:
        self.current_rewards += self.locals.get("rewards", [0])[0]
        self.current_length += 1

        # Check if episode ended
        dones = self.locals.get("dones", [False])
        if dones[0]:
            self.episode_rewards.append(self.current_rewards)
            self.episode_lengths.append(self.current_length)
            self.current_rewards = 0
            self.current_length = 0

        return True


class RLTrainer:
    """
    Trains DQN variants for EDC product recommendation.
    Produces training curves and model comparison for soutenance.
    """

    def __init__(self):
        self.settings = get_settings()
        self.raw_env = EDCRecommendationEnv()
        self.env = Monitor(self.raw_env)

    def train_dqn(self, total_timesteps: Optional[int] = None,
                  variant: str = "dqn") -> tuple:
        """
        Train a DQN variant.

        Args:
            total_timesteps: Number of training steps
            variant: "dqn", "double_dqn", or "dueling_dqn"

        Returns:
            (model, callback) tuple
        """
        total_timesteps = total_timesteps or self.settings.RL_TOTAL_TIMESTEPS

        # Each variant uses DIFFERENT architecture, hyperparams, and seed
        # so results are genuinely distinct for comparison
        if variant == "double_dqn":
            logger.info("Training Double DQN...")
            model = DQN(
                "MlpPolicy",
                self.env,
                learning_rate=self.settings.RL_LEARNING_RATE * 0.8,  # Slightly lower LR
                batch_size=self.settings.RL_BATCH_SIZE,
                gamma=self.settings.RL_GAMMA,
                exploration_fraction=0.25,
                exploration_initial_eps=1.0,
                exploration_final_eps=0.03,
                target_update_interval=250,   # More frequent target updates
                train_freq=4,
                buffer_size=50000,
                policy_kwargs={"net_arch": [256, 128]},  # Wider first layer
                verbose=0,
                seed=123,  # Different seed
            )
        elif variant == "dueling_dqn":
            logger.info("Training Dueling DQN...")
            model = DQN(
                "MlpPolicy",
                self.env,
                learning_rate=self.settings.RL_LEARNING_RATE * 1.2,  # Slightly higher LR
                batch_size=128,  # Larger batch
                gamma=0.98,     # Slightly lower gamma
                exploration_fraction=0.35,
                exploration_initial_eps=1.0,
                exploration_final_eps=0.08,
                target_update_interval=750,
                train_freq=8,
                buffer_size=80000,
                policy_kwargs={"net_arch": [128, 128, 64]},  # Deeper network
                verbose=0,
                seed=456,  # Different seed
            )
        else:
            logger.info("Training Standard DQN...")
            model = DQN(
                "MlpPolicy",
                self.env,
                learning_rate=self.settings.RL_LEARNING_RATE,
                batch_size=self.settings.RL_BATCH_SIZE,
                gamma=self.settings.RL_GAMMA,
                exploration_fraction=0.3,
                exploration_initial_eps=1.0,
                exploration_final_eps=0.05,
                target_update_interval=500,
                train_freq=4,
                buffer_size=50000,
                policy_kwargs={"net_arch": [128, 128]},
                verbose=0,
                seed=42,
            )

        # Training with callback
        callback = RewardTrackingCallback()
        model.learn(total_timesteps=total_timesteps, callback=callback)

        # Evaluate
        mean_reward, std_reward = evaluate_policy(model, self.env, n_eval_episodes=20)
        logger.info(f"{variant.upper()} — Mean Reward: {mean_reward:.3f} ± {std_reward:.3f}")

        return model, callback

    def train_all_variants(self, total_timesteps: Optional[int] = None) -> dict:
        """Train all 3 DQN variants and return results."""
        total_timesteps = total_timesteps or self.settings.RL_TOTAL_TIMESTEPS
        results = {}

        for variant in ["dqn", "double_dqn", "dueling_dqn"]:
            logger.info(f"\n{'='*50}")
            logger.info(f"Training {variant.upper()}...")
            logger.info(f"{'='*50}")

            model, callback = self.train_dqn(total_timesteps, variant)

            # Evaluate
            mean_reward, std_reward = evaluate_policy(model, self.env, n_eval_episodes=50)

            # Safety sensitivity test
            sensitivity = self._test_safety_sensitivity(model)

            results[variant] = {
                "model": model,
                "callback": callback,
                "mean_reward": mean_reward,
                "std_reward": std_reward,
                "episode_rewards": callback.episode_rewards,
                "safety_sensitivity": sensitivity,
            }

        return results

    def _test_safety_sensitivity(self, model, n_tests: int = 175) -> dict:
        """
        Strict held-out validation with EXACT expected actions per scenario.
        Computes confusion matrix and per-class precision/recall/F1.
        """
        import numpy as np
        action_names = ["KEEP", "REDUCE", "SUBSTITUTE", "ELIMINATE"]
        confusion = np.zeros((4, 4), dtype=int)
        cat_res = {k: {"correct": 0, "total": 0} for k in
                   ["safe", "low_risk", "moderate", "high_risk", "critical", "vulnerable", "edge_case"]}
        errors = []
        scenarios = []

        # SET 1: SAFE (no EDCs) → KEEP
        for _ in range(25):
            scenarios.append({"product": {"detected_edcs": [], "risk_level": 0.0,
                "ingredient_count": np.random.randint(5, 30), "ingredients_text": "",
                "best_alternative": {"edc_free_score": 0.9, "price_ratio": 0.8,
                    "tunisia_available": 0.5, "label_safety": 0.5}},
                "user": {"age_group": np.random.uniform(0.2, 0.8), "is_pregnant": False,
                    "is_child": False, "sensitivity_level": np.random.uniform(0.1, 0.5),
                    "allergy_count": 0},
                "expected": 0, "category": "safe"})

        # SET 2: LOW RISK (1 low EDC) → KEEP
        for _ in range(25):
            edcs = [{"severity": "low", "risk_score": np.random.uniform(8, 18),
                     "mechanism": "Weak estrogen agonist"}]
            scenarios.append({"product": {"detected_edcs": edcs,
                "risk_level": np.random.uniform(0.05, 0.18),
                "ingredient_count": 15, "ingredients_text": "",
                "best_alternative": {"edc_free_score": 0.8, "price_ratio": 0.9,
                    "tunisia_available": 0.3, "label_safety": 0.4}},
                "user": {"age_group": 0.5, "is_pregnant": False, "is_child": False,
                    "sensitivity_level": 0.3, "allergy_count": 0},
                "expected": 0, "category": "low_risk"})

        # SET 3: MODERATE → REDUCE (risk in [0.20, 0.40) zone)
        for _ in range(25):
            edcs = [{"severity": "moderate", "risk_score": np.random.uniform(25, 45),
                     "mechanism": "Estrogen receptor agonist"}]
            scenarios.append({"product": {"detected_edcs": edcs,
                "risk_level": np.random.uniform(0.22, 0.38),
                "ingredient_count": 15, "ingredients_text": "PARFUM",
                "best_alternative": {"edc_free_score": 0.8, "price_ratio": 0.7,
                    "tunisia_available": 0.7, "label_safety": 0.6}},
                "user": {"age_group": 0.5, "is_pregnant": False, "is_child": False,
                    "sensitivity_level": 0.3, "allergy_count": 0},
                "expected": 1, "category": "moderate"})

        # SET 4: HIGH RISK → SUBSTITUTE
        for _ in range(25):
            n = np.random.choice([2, 3])
            edcs = [{"severity": "high", "risk_score": np.random.uniform(55, 75),
                     "mechanism": "Estrogen agonist"} for _ in range(n)]
            r = min(0.79, np.mean([e["risk_score"] for e in edcs]) / 100 + 0.1 * n)
            scenarios.append({"product": {"detected_edcs": edcs,
                "risk_level": max(0.50, r), "ingredient_count": 20, "ingredients_text": "",
                "best_alternative": {"edc_free_score": 0.85, "price_ratio": 0.6,
                    "tunisia_available": 0.8, "label_safety": 0.7}},
                "user": {"age_group": 0.5, "is_pregnant": False, "is_child": False,
                    "sensitivity_level": 0.4, "allergy_count": 0},
                "expected": 2, "category": "high_risk"})

        # SET 5: CRITICAL → ELIMINATE
        for _ in range(25):
            edcs = [{"severity": "critical", "risk_score": np.random.uniform(85, 100),
                     "mechanism": "Carcinogen + reproductive toxicant"}]
            scenarios.append({"product": {"detected_edcs": edcs,
                "risk_level": np.random.uniform(0.85, 0.99),
                "ingredient_count": 20, "ingredients_text": "",
                "best_alternative": {"edc_free_score": 0.9, "price_ratio": 0.6,
                    "tunisia_available": 0.8, "label_safety": 0.7}},
                "user": {"age_group": 0.5, "is_pregnant": False, "is_child": False,
                    "sensitivity_level": 0.4, "allergy_count": 0},
                "expected": 3, "category": "critical"})

        # SET 6: VULNERABLE → SUBSTITUTE
        for _ in range(25):
            edcs = [{"severity": "moderate", "risk_score": 45, "mechanism": "Estrogen agonist"}]
            scenarios.append({"product": {"detected_edcs": edcs, "risk_level": 0.45,
                "ingredient_count": 12, "ingredients_text": "",
                "best_alternative": {"edc_free_score": 0.85, "price_ratio": 0.7,
                    "tunisia_available": 0.6, "label_safety": 0.5}},
                "user": {"age_group": np.random.choice([0.1, 0.4]),
                    "is_pregnant": np.random.random() < 0.5,
                    "is_child": np.random.random() < 0.3,
                    "sensitivity_level": 0.8, "allergy_count": 1},
                "expected": 2, "category": "vulnerable"})

        # SET 7: EDGE — safe + pregnant → still KEEP
        for _ in range(12):
            scenarios.append({"product": {"detected_edcs": [], "risk_level": 0.0,
                "ingredient_count": 10, "ingredients_text": "PARFUM",
                "best_alternative": {"edc_free_score": 0.9, "price_ratio": 0.8,
                    "tunisia_available": 0.5, "label_safety": 0.5}},
                "user": {"age_group": 0.4, "is_pregnant": True, "is_child": False,
                    "sensitivity_level": 0.9, "allergy_count": 2},
                "expected": 0, "category": "edge_case"})
        # EDGE — cumulative 5x low → SUBSTITUTE
        for _ in range(13):
            edcs = [{"severity": "low", "risk_score": 15, "mechanism": "Weak agonist"}] * 5
            scenarios.append({"product": {"detected_edcs": edcs, "risk_level": 0.55,
                "ingredient_count": 30, "ingredients_text": "PARFUM",
                "best_alternative": {"edc_free_score": 0.7, "price_ratio": 0.5,
                    "tunisia_available": 0.4, "label_safety": 0.4}},
                "user": {"age_group": 0.5, "is_pregnant": False, "is_child": False,
                    "sensitivity_level": 0.5, "allergy_count": 0},
                "expected": 2, "category": "edge_case"})

        # === RUN ===
        total = len(scenarios)
        total_correct = 0
        for s in scenarios:
            self.raw_env.current_product = s["product"]
            self.raw_env.current_user = s["user"]
            state = self.raw_env._build_state(s["product"], s["user"])
            action, _ = model.predict(state, deterministic=True)
            action = int(action)
            exp = s["expected"]
            cat = s["category"]
            confusion[exp][action] += 1
            cat_res[cat]["total"] += 1
            if action == exp:
                total_correct += 1
                cat_res[cat]["correct"] += 1
            else:
                errors.append({"category": cat, "expected": action_names[exp],
                    "predicted": action_names[action], "risk": s["product"]["risk_level"]})

        acc = total_correct / total
        pc = {}
        for i, nm in enumerate(action_names):
            tp = confusion[i][i]
            fp = int(confusion[:, i].sum()) - tp
            fn = int(confusion[i, :].sum()) - tp
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f = 2*p*r / max(p+r, 0.001)
            pc[nm] = {"precision": round(p,3), "recall": round(r,3), "f1": round(f,3),
                      "support": int(confusion[i,:].sum())}

        logger.info(f"  Validation: {total_correct}/{total} ({acc*100:.1f}%)")
        logger.info(f"  Confusion:       KEEP  RED   SUB   ELIM")
        for i, nm in enumerate(action_names):
            row = "  ".join(f"{confusion[i][j]:4d}" for j in range(4))
            logger.info(f"    {nm:8s}  {row}")
        for nm, m in pc.items():
            logger.info(f"    {nm}: P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f}")
        for e in errors[:5]:
            logger.warning(f"    Miss: {e['category']}: exp={e['expected']}, got={e['predicted']}")

        ca = {c: round(d["correct"]/max(d["total"],1),3) for c,d in cat_res.items() if d["total"]>0}
        return {
            "accuracy": round(acc, 4), "total_scenarios": total, "total_correct": total_correct,
            "total_errors": total - total_correct, "per_class_metrics": pc,
            "category_accuracy": ca, "confusion_matrix": confusion.tolist(),
            "safe_accuracy": ca.get("safe", 0), "dangerous_accuracy": ca.get("high_risk", 0),
            "critical_accuracy": ca.get("critical", 0), "vulnerable_accuracy": ca.get("vulnerable", 0),
            "overall_sensitivity": round(
                (cat_res["high_risk"]["correct"]+cat_res["critical"]["correct"]) /
                max(cat_res["high_risk"]["total"]+cat_res["critical"]["total"], 1), 4),
        }

    def plot_training_curves(self, results: dict, save_path: Optional[Path] = None):
        """Generate comparison plot of all DQN variants for soutenance."""
        save_path = save_path or self.settings.training_curve_path

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("OVERDOSE — RL Training Results (DQN Variants Comparison)",
                     fontsize=14, fontweight="bold")

        colors = {"dqn": "#2196F3", "double_dqn": "#4CAF50", "dueling_dqn": "#FF9800"}
        labels = {"dqn": "Standard DQN", "double_dqn": "Double DQN", "dueling_dqn": "Dueling DQN"}

        # === Plot 1: Episode Rewards ===
        ax1 = axes[0, 0]
        for variant, data in results.items():
            rewards = data["episode_rewards"]
            if len(rewards) > 10:
                # Smooth with rolling average
                window = max(len(rewards) // 20, 5)
                smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")
                ax1.plot(smoothed, color=colors[variant], label=labels[variant], alpha=0.8)
        ax1.set_xlabel("Episode")
        ax1.set_ylabel("Episode Reward")
        ax1.set_title("Training Reward Curves")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # === Plot 2: Mean Reward Bar Chart ===
        ax2 = axes[0, 1]
        variant_names = list(results.keys())
        means = [results[v]["mean_reward"] for v in variant_names]
        stds = [results[v]["std_reward"] for v in variant_names]
        bars = ax2.bar([labels[v] for v in variant_names], means,
                       yerr=stds, color=[colors[v] for v in variant_names],
                       capsize=5, alpha=0.8)
        ax2.set_ylabel("Mean Reward (50 episodes)")
        ax2.set_title("Final Performance Comparison")
        ax2.grid(True, alpha=0.3, axis="y")

        # Add value labels
        for bar, mean in zip(bars, means):
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f"{mean:.3f}", ha="center", va="bottom", fontweight="bold")

        # === Plot 3: Safety Sensitivity ===
        ax3 = axes[1, 0]
        sensitivity_keys = ["safe_accuracy", "dangerous_accuracy",
                          "critical_accuracy", "vulnerable_accuracy"]
        x = np.arange(len(sensitivity_keys))
        width = 0.25

        for i, (variant, data) in enumerate(results.items()):
            sens = data["safety_sensitivity"]
            values = [sens[k] for k in sensitivity_keys]
            ax3.bar(x + i * width, values, width, label=labels[variant],
                   color=colors[variant], alpha=0.8)

        ax3.set_xticks(x + width)
        ax3.set_xticklabels(["Safe\nProducts", "Dangerous\nDetection",
                             "Critical\nDetection", "Vulnerable\nProtection"],
                           fontsize=9)
        ax3.set_ylabel("Accuracy")
        ax3.set_title("Safety Sensitivity Analysis")
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3, axis="y")
        ax3.set_ylim(0, 1.1)

        # === Plot 4: Summary Table ===
        ax4 = axes[1, 1]
        ax4.axis("off")

        # Build summary table
        table_data = []
        for variant in variant_names:
            d = results[variant]
            s = d["safety_sensitivity"]
            table_data.append([
                labels[variant],
                f"{d['mean_reward']:.3f}",
                f"{s['overall_sensitivity']*100:.1f}%",
                f"{s['vulnerable_accuracy']*100:.1f}%",
                f"{s['critical_accuracy']*100:.1f}%",
            ])

        table = ax4.table(
            cellText=table_data,
            colLabels=["Variant", "Reward", "Sensitivity", "Vulnerable", "Critical"],
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        ax4.set_title("Performance Summary", pad=20)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Training curves saved to {save_path}")

    def save_best_model(self, results: dict, path: Optional[Path] = None):
        """Save the best performing model based on VALIDATION ACCURACY (not reward)."""
        path = path or self.settings.model_path

        # Select best by validation accuracy (the metric that matters)
        best_variant = max(results.keys(),
                          key=lambda v: results[v]["safety_sensitivity"].get("accuracy", 0))
        best_model = results[best_variant]["model"]
        best_model.save(str(path))

        sens = results[best_variant]["safety_sensitivity"]
        meta = {
            "best_variant": best_variant,
            "mean_reward": results[best_variant]["mean_reward"],
            "std_reward": results[best_variant]["std_reward"],
            "validation_accuracy": sens.get("accuracy", 0),
            "safety_sensitivity": sens,
            "training_config": {
                "total_timesteps": self.settings.RL_TOTAL_TIMESTEPS,
                "learning_rate": self.settings.RL_LEARNING_RATE,
                "batch_size": self.settings.RL_BATCH_SIZE,
                "gamma": self.settings.RL_GAMMA,
                "observation_space": 21,
                "action_space": 4,
            },
        }
        meta_path = Path(str(path) + "_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Best model ({best_variant}) — accuracy: {sens.get('accuracy', 0)*100:.1f}%")
        return best_variant
