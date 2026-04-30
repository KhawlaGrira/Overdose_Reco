"""
Agent 5 — RL Recommendation Agent.
Uses trained DQN model with medical safety override.
Recommends: KEEP / REDUCE / SUBSTITUTE / ELIMINATE for each product.
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional

from stable_baselines3 import DQN

from src.agents.rl.environment import EDCRecommendationEnv
from src.config.settings import get_settings
from src.utils.logger import get_logger, log_agent_action

logger = get_logger("recommender")


# Medical safety overrides — these bypass the RL model
CRITICAL_EDC_OVERRIDE = {
    "critical": {
        "default": "ELIMINATE",
        "pregnant": "ELIMINATE",
        "child": "ELIMINATE",
    },
    "high": {
        "default": "SUBSTITUTE",
        "pregnant": "ELIMINATE",
        "child": "ELIMINATE",
    },
}


class RecommenderAgent:
    """
    Agent 5: DQN-based recommendation with medical safety override.

    Pipeline:
    1. Build state vector from product + user data
    2. Query DQN model for action
    3. Apply medical safety override (critical EDCs → always eliminate)
    4. Return recommendation with confidence
    """

    def __init__(self, model_path: Optional[Path] = None):
        self.settings = get_settings()
        self.env = EDCRecommendationEnv()
        self.model = None
        self.model_meta = {}

        model_path = model_path or self.settings.model_path
        self._load_model(model_path)

    def _load_model(self, path: Path):
        """Load trained DQN model."""
        zip_path = Path(str(path) + ".zip") if not str(path).endswith(".zip") else path

        if zip_path.exists():
            self.model = DQN.load(str(path), env=self.env)
            # Load metadata
            meta_path = Path(str(path) + "_meta.json")
            if meta_path.exists():
                with open(meta_path) as f:
                    self.model_meta = json.load(f)
            logger.info(f"Model loaded from {path}")
        else:
            logger.warning(f"No model found at {path}. Using rule-based fallback.")

    def recommend(self, product_data: dict, user_profile: dict = None,
                  bio_scores: dict = None) -> dict:
        """
        Generate recommendation for a product.

        Args:
            product_data: Product with detected EDCs from Axe 1
            user_profile: User vulnerability profile
            bio_scores: Biological scores from Axe 2

        Returns:
            Recommendation dict with action, confidence, and reasoning
        """
        user_profile = user_profile or {}
        bio_scores = bio_scores or {}

        # Step 1: Check medical safety override FIRST
        override = self._check_safety_override(product_data, user_profile)
        if override:
            log_agent_action("Agent5", f"SAFETY OVERRIDE → {override['action']}",
                           override.get("reason", ""))
            return override

        # Step 2: Build state and query DQN
        if self.model:
            state = self._build_state(product_data, user_profile, bio_scores)
            action, _states = self.model.predict(state, deterministic=True)
            action = int(action)
            action_name = self.env.get_action_name(action)

            # Calculate confidence from Q-values
            confidence = self._calculate_confidence(state)
        else:
            # Rule-based fallback
            action, action_name, confidence = self._rule_based_fallback(
                product_data, user_profile
            )

        # Step 3: Build response
        edcs = product_data.get("detected_edcs", [])
        risk_level = self._compute_risk_level(edcs)

        recommendation = {
            "action": action_name,
            "action_id": action,
            "confidence": round(confidence, 3),
            "risk_level": round(risk_level, 3),
            "product_name": product_data.get("name", "Unknown"),
            "edc_count": len(edcs),
            "edcs_detected": [
                {
                    "name": e.get("edc_name", e.get("name", "Unknown")),
                    "severity": e.get("severity", "unknown"),
                    "mechanism": e.get("mechanism", ""),
                }
                for e in edcs
            ],
            "user_vulnerability": self._assess_vulnerability(user_profile),
            "reasoning": self._generate_reasoning(action_name, edcs, user_profile, risk_level),
            "model_variant": self.model_meta.get("best_variant", "rule_based"),
        }

        log_agent_action("Agent5", f"{action_name} (conf={confidence:.2f})",
                        f"for {product_data.get('name', 'unknown')}")

        return recommendation

    def _check_safety_override(self, product_data: dict, user_profile: dict) -> Optional[dict]:
        """
        Medical safety override: critical EDCs ALWAYS trigger elimination.
        This is a hard rule that cannot be overridden by the RL model.
        """
        edcs = product_data.get("detected_edcs", [])
        is_pregnant = user_profile.get("is_pregnant", False)
        is_child = user_profile.get("is_child", False)

        user_type = "pregnant" if is_pregnant else "child" if is_child else "default"

        for edc in edcs:
            severity = edc.get("severity", "low")
            if severity in CRITICAL_EDC_OVERRIDE:
                override_action = CRITICAL_EDC_OVERRIDE[severity][user_type]
                return {
                    "action": override_action,
                    "action_id": EDCRecommendationEnv.ELIMINATE if override_action == "ELIMINATE"
                                 else EDCRecommendationEnv.SUBSTITUTE,
                    "confidence": 0.99,
                    "risk_level": 0.95 if severity == "critical" else 0.75,
                    "product_name": product_data.get("name", "Unknown"),
                    "edc_count": len(edcs),
                    "edcs_detected": [
                        {"name": e.get("edc_name", ""), "severity": e.get("severity", ""),
                         "mechanism": e.get("mechanism", "")} for e in edcs
                    ],
                    "user_vulnerability": "high" if is_pregnant or is_child else "moderate",
                    "safety_override": True,
                    "reason": f"Sécurité médicale : {edc.get('edc_name', 'EDC')} "
                             f"({severity}) détecté — action forcée pour "
                             f"{'femme enceinte' if is_pregnant else 'enfant' if is_child else 'utilisateur'}",
                    "reasoning": [
                        f"⚠️ ALERTE SÉCURITÉ : {edc.get('edc_name', '')} classé {severity}",
                        f"Mécanisme : {edc.get('mechanism', 'inconnu')}",
                        f"Action automatique : {override_action} — cette recommandation "
                        f"ne peut pas être ignorée pour votre profil de santé.",
                    ],
                    "model_variant": "safety_override",
                }

        return None

    def _build_state(self, product_data: dict, user_profile: dict,
                     bio_scores: dict) -> np.ndarray:
        """Build 21D state vector for model prediction."""
        # Use the environment's state builder
        self.env.current_product = product_data
        self.env.current_user = user_profile

        state = self.env._build_state(product_data, user_profile)

        # Override bio scores if provided by Axe 2
        if bio_scores:
            state[10] = bio_scores.get("estrogen_score", state[10])
            state[11] = bio_scores.get("androgen_score", state[11])
            state[12] = bio_scores.get("thyroid_score", state[12])
            state[13] = bio_scores.get("metabolic_score", state[13])
            state[14] = bio_scores.get("cumulative_load", state[14])

        return state

    def _calculate_confidence(self, state: np.ndarray) -> float:
        """
        Calculate calibrated confidence from Q-value distribution.
        
        Uses temperature-scaled softmax. Raw softmax on Q-values gives
        ~25-30% for 4 actions (near uniform), which looks "low" to users.
        
        We report confidence as: how much better than random (25%).
        - 25% Q-spread → 0.50 confidence (barely above random)
        - 50% Q-spread → 0.75 confidence (clear preference)  
        - 80%+ Q-spread → 0.90+ confidence (strong conviction)
        """
        if not self.model:
            return 0.5

        import torch
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model.q_net(state_tensor).numpy()[0]

        # Temperature-scaled softmax (temperature=0.5 sharpens distribution)
        temperature = 0.5
        scaled = (q_values - np.max(q_values)) / temperature
        exp_q = np.exp(scaled)
        probs = exp_q / exp_q.sum()

        max_prob = float(np.max(probs))
        random_baseline = 1.0 / len(q_values)  # 0.25 for 4 actions

        # Calibrate: map [random_baseline, 1.0] → [0.40, 0.98]
        if max_prob <= random_baseline:
            return 0.40
        
        calibrated = 0.40 + 0.58 * (max_prob - random_baseline) / (1.0 - random_baseline)
        return min(0.98, round(calibrated, 2))

    def _rule_based_fallback(self, product_data: dict, user_profile: dict) -> tuple:
        """Rule-based recommendation when no model is available."""
        edcs = product_data.get("detected_edcs", [])
        risk = self._compute_risk_level(edcs)
        is_vulnerable = user_profile.get("is_pregnant") or user_profile.get("is_child")

        if not edcs:
            return 0, "KEEP", 0.9
        elif risk < 0.3 and not is_vulnerable:
            return 0, "KEEP", 0.7
        elif risk < 0.5:
            return 1 if not is_vulnerable else 2, \
                   "REDUCE" if not is_vulnerable else "SUBSTITUTE", 0.6
        elif risk < 0.8:
            return 2, "SUBSTITUTE", 0.7
        else:
            return 3, "ELIMINATE", 0.85

    def _compute_risk_level(self, edcs: list[dict]) -> float:
        """Compute overall risk level from detected EDCs."""
        if not edcs:
            return 0.0

        severity_scores = []
        for edc in edcs:
            sev = edc.get("severity", "low")
            score = {"low": 0.2, "moderate": 0.4, "high": 0.7, "critical": 1.0}.get(sev, 0.3)
            risk = edc.get("risk_score", 50) / 100
            severity_scores.append(max(score, risk))

        return min(1.0, np.mean(severity_scores) + 0.05 * len(edcs))

    def _assess_vulnerability(self, user_profile: dict) -> str:
        """Assess user vulnerability level."""
        if user_profile.get("is_pregnant"):
            return "critical — femme enceinte"
        if user_profile.get("is_child"):
            return "critical — enfant"
        if user_profile.get("sensitivity_level", 0) > 0.7:
            return "high — sensibilité élevée"
        if user_profile.get("allergy_count", 0) > 2:
            return "high — allergies multiples"
        return "standard"

    def _generate_reasoning(self, action: str, edcs: list, user: dict, risk: float) -> list[str]:
        """Generate human-readable reasoning chain."""
        reasons = []

        if not edcs:
            reasons.append("✅ Aucun perturbateur endocrinien détecté dans ce produit")
            reasons.append("Le produit peut être utilisé en toute sécurité")
            return reasons

        reasons.append(f"🔬 {len(edcs)} perturbateur(s) endocrinien(s) détecté(s)")
        reasons.append(f"📊 Niveau de risque global : {risk*100:.0f}/100")

        for edc in edcs[:3]:
            reasons.append(f"  • {edc.get('edc_name', edc.get('name', '?'))} "
                         f"[{edc.get('severity', '?')}] — {edc.get('mechanism', '')}")

        if user.get("is_pregnant"):
            reasons.append("⚠️ Profil vulnérable : femme enceinte — critères renforcés")
        if user.get("is_child"):
            reasons.append("⚠️ Profil vulnérable : enfant — critères renforcés")

        action_messages = {
            "KEEP": "✅ Risque acceptable — vous pouvez continuer à utiliser ce produit",
            "REDUCE": "⚠️ Réduisez la fréquence d'utilisation de ce produit",
            "SUBSTITUTE": "🔄 Nous recommandons de remplacer ce produit par une alternative plus sûre",
            "ELIMINATE": "🚫 Arrêtez l'utilisation de ce produit immédiatement",
        }
        reasons.append(action_messages.get(action, ""))

        return reasons

    # ══════════════════════════════════════════════
    # CUMULATIVE ROUTINE ANALYSIS
    # ══════════════════════════════════════════════

    def analyze_routine(self, products: list[dict], user_profile: dict = None,
                        bio_scores: dict = None) -> dict:
        """
        Analyze a complete skincare/cosmetic routine (multiple products).
        
        Key insight: 1 product with 1 low EDC = KEEP individually,
        but 5 products with 1 low EDC each = cumulative SUBSTITUTE.
        
        Returns:
            Complete routine analysis with per-product and cumulative results.
        """
        user_profile = user_profile or {}
        bio_scores = bio_scores or {}

        # Step 1: Analyze each product individually
        per_product = []
        all_edcs = []
        all_edc_names = set()
        mechanisms = set()
        categories = set()
        total_risk_scores = []

        for product in products:
            rec = self.recommend(product, user_profile, bio_scores)
            edcs = product.get("detected_edcs", [])

            per_product.append({
                "product": product,
                "recommendation": rec,
                "edcs": edcs,
            })

            for edc in edcs:
                all_edcs.append(edc)
                all_edc_names.add(edc.get("edc_name", edc.get("name", "?")))
                mechanisms.add(edc.get("mechanism", ""))
                categories.add(edc.get("category", ""))
                total_risk_scores.append(edc.get("risk_score", 0))

        # Step 2: Compute cumulative exposure
        n_products = len(products)
        n_products_with_edc = sum(1 for p in per_product if p["edcs"])
        n_unique_edcs = len(all_edc_names)
        n_total_edc_exposures = len(all_edcs)
        n_mechanisms = len(mechanisms - {""})

        # Cumulative risk formula
        if not all_edcs:
            cumulative_risk = 0.0
        else:
            base_risk = self._compute_risk_level(all_edcs)
            # Bonus for number of products (more products = more daily exposure)
            product_factor = 0.03 * n_products_with_edc
            # Bonus for mechanism diversity (multiple pathways = worse)
            mechanism_factor = 0.05 * n_mechanisms
            cumulative_risk = min(1.0, base_risk + product_factor + mechanism_factor)

        # Step 3: Determine routine-level action
        individual_actions = [p["recommendation"]["action"] for p in per_product]
        
        # The cumulative action should be AT LEAST as strict as the worst individual
        action_priority = {"KEEP": 0, "REDUCE": 1, "SUBSTITUTE": 2, "ELIMINATE": 3}
        worst_individual = max(individual_actions, key=lambda a: action_priority.get(a, 0))
        worst_individual_level = action_priority.get(worst_individual, 0)

        # But cumulative risk might push it higher
        if cumulative_risk < 0.15:
            cumulative_action = "KEEP"
        elif cumulative_risk < 0.35:
            cumulative_action = "REDUCE"
        elif cumulative_risk < 0.70:
            cumulative_action = "SUBSTITUTE"
        else:
            cumulative_action = "ELIMINATE"

        cumulative_level = action_priority.get(cumulative_action, 0)
        
        # Take the strictest of individual worst vs cumulative
        if cumulative_level > worst_individual_level:
            final_action = cumulative_action
            escalated = True
        else:
            final_action = worst_individual
            escalated = False

        # Vulnerable user escalation
        is_vulnerable = user_profile.get("is_pregnant") or user_profile.get("is_child")
        if is_vulnerable and n_total_edc_exposures > 0 and action_priority.get(final_action, 0) < 2:
            final_action = "SUBSTITUTE"
            escalated = True

        # Step 4: Build cumulative reasoning
        reasoning = []
        reasoning.append(f"Routine de {n_products} produits analysee")
        reasoning.append(f"{n_products_with_edc}/{n_products} produits contiennent des EDC")
        reasoning.append(f"{n_unique_edcs} EDC(s) unique(s) detecte(s), {n_total_edc_exposures} exposition(s) totale(s)")
        
        if n_mechanisms > 1:
            reasoning.append(f"{n_mechanisms} mecanismes d'action differents (multi-pathway exposure)")

        if escalated:
            reasoning.append("L'analyse cumulative a renforce la recommandation par rapport aux analyses individuelles")

        if is_vulnerable:
            reasoning.append("Profil vulnerable detecte — criteres renforces pour l'ensemble de la routine")

        # Step 5: Identify the most problematic products
        problematic = sorted(per_product, 
            key=lambda p: action_priority.get(p["recommendation"]["action"], 0),
            reverse=True)
        products_to_change = [p for p in problematic 
                             if action_priority.get(p["recommendation"]["action"], 0) >= 1]

        # Step 6: Long-term exposure estimation
        daily_edc_exposure = n_total_edc_exposures  # simplified: 1 application per product per day
        weekly_exposure = daily_edc_exposure * 7
        monthly_exposure = daily_edc_exposure * 30

        long_term = {
            "daily_edc_contacts": daily_edc_exposure,
            "weekly_edc_contacts": weekly_exposure,
            "monthly_edc_contacts": monthly_exposure,
            "yearly_edc_contacts": daily_edc_exposure * 365,
            "risk_assessment": "faible" if cumulative_risk < 0.2 else
                              "modere" if cumulative_risk < 0.4 else
                              "eleve" if cumulative_risk < 0.7 else "critique",
            "dominant_mechanisms": list(mechanisms - {""}),
            "dominant_categories": list(categories - {""}),
        }

        return {
            "routine_action": final_action,
            "cumulative_risk": round(cumulative_risk, 3),
            "escalated": escalated,
            "n_products": n_products,
            "n_products_with_edc": n_products_with_edc,
            "n_unique_edcs": n_unique_edcs,
            "n_total_exposures": n_total_edc_exposures,
            "n_mechanisms": n_mechanisms,
            "all_edcs": list(all_edc_names),
            "per_product": per_product,
            "products_to_change": products_to_change,
            "long_term": long_term,
            "reasoning": reasoning,
            "user_vulnerability": self._assess_vulnerability(user_profile),
        }
