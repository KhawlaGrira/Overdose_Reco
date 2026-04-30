"""
Custom Gymnasium Environment for EDC Product Recommendation.

State Space (21 dimensions):
- [0-4]   Product features: edc_count, avg_risk, max_severity, ingredient_count, has_fragrance
- [5-9]   User profile: age_group, is_pregnant, is_child, sensitivity_level, allergy_count
- [10-14] Biological context: estrogen_load, androgen_load, thyroid_load, metabolic_load, cumulative_exposure
- [15-18] Alternative features: alt_edc_free_score, alt_price_ratio, alt_tunisia_avail, alt_label_safety
- [19-20] Interaction context: time_of_day_norm, season_norm

Action Space (4 discrete actions):
0 = KEEP      — Product is safe enough, keep using
1 = REDUCE    — Reduce usage frequency
2 = SUBSTITUTE — Replace with safer alternative
3 = ELIMINATE — Stop using immediately (critical risk)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class EDCRecommendationEnv(gym.Env):
    """
    Reinforcement Learning environment for EDC product recommendation.
    The agent learns to recommend actions based on product risk + user context.
    """

    metadata = {"render_modes": ["human"]}

    # Action constants
    KEEP = 0
    REDUCE = 1
    SUBSTITUTE = 2
    ELIMINATE = 3

    ACTION_NAMES = {0: "KEEP", 1: "REDUCE", 2: "SUBSTITUTE", 3: "ELIMINATE"}

    # Severity mapping
    SEVERITY_MAP = {"low": 0.2, "moderate": 0.4, "high": 0.7, "critical": 1.0}

    def __init__(self, products_data: list[dict] = None, edc_database: list[dict] = None):
        super().__init__()

        self.products = products_data or []
        self.edc_database = edc_database or []

        # State: 21 continuous features normalized to [0, 1]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(21,), dtype=np.float32
        )

        # Action: 4 discrete actions
        self.action_space = spaces.Discrete(4)

        # Episode tracking
        self.current_step = 0
        self.max_steps = 50
        self.current_product = None
        self.current_user = None
        self.current_state = None

    def reset(self, seed=None, options=None):
        """Reset environment with a new random product + user scenario."""
        super().reset(seed=seed)

        self.current_step = 0

        # Generate random product scenario
        self.current_product = self._sample_product()
        self.current_user = self._sample_user_profile()

        self.current_state = self._build_state(
            self.current_product, self.current_user
        )

        return self.current_state, {}

    def step(self, action: int):
        """Execute action and return reward."""
        self.current_step += 1

        # Calculate reward based on action appropriateness
        reward = self._calculate_reward(action, self.current_product, self.current_user)

        # Generate next state (new product scenario)
        self.current_product = self._sample_product()
        self.current_state = self._build_state(
            self.current_product, self.current_user
        )

        terminated = self.current_step >= self.max_steps
        truncated = False

        info = {
            "action_name": self.ACTION_NAMES[action],
            "product_risk": self.current_product.get("risk_level", 0),
            "reward": reward,
        }

        return self.current_state, reward, terminated, truncated, info

    def _build_state(self, product: dict, user: dict) -> np.ndarray:
        """Build 21D state vector from product + user context."""
        state = np.zeros(21, dtype=np.float32)

        # [0-4] Product features
        edcs = product.get("detected_edcs", [])
        state[0] = min(len(edcs) / 10, 1.0)  # EDC count normalized
        state[1] = np.mean([e.get("risk_score", 50) / 100 for e in edcs]) if edcs else 0
        state[2] = max([self.SEVERITY_MAP.get(e.get("severity", "low"), 0.2) for e in edcs], default=0)
        state[3] = min(product.get("ingredient_count", 10) / 50, 1.0)
        state[4] = 1.0 if "FRAGRANCE" in product.get("ingredients_text", "").upper() or \
                          "PARFUM" in product.get("ingredients_text", "").upper() else 0.0

        # [5-9] User profile
        state[5] = user.get("age_group", 0.5)
        state[6] = float(user.get("is_pregnant", False))
        state[7] = float(user.get("is_child", False))
        state[8] = user.get("sensitivity_level", 0.5)
        state[9] = min(user.get("allergy_count", 0) / 5, 1.0)

        # [10-14] Biological context (simulated from EDC mechanisms)
        mechanisms = " ".join(e.get("mechanism", "") for e in edcs).lower()
        state[10] = 0.8 if "estrogen" in mechanisms else 0.2
        state[11] = 0.8 if "androgen" in mechanisms else 0.2
        state[12] = 0.8 if "thyroid" in mechanisms else 0.2
        state[13] = 0.8 if "metabolic" in mechanisms or "reproductive" in mechanisms else 0.2
        state[14] = min(sum(e.get("risk_score", 0) for e in edcs) / 300, 1.0)

        # [15-18] Alternative features (from substitution engine)
        alt = product.get("best_alternative", {})
        state[15] = alt.get("edc_free_score", 0.5)
        state[16] = alt.get("price_ratio", 0.5)
        state[17] = alt.get("tunisia_available", 0.5)
        state[18] = alt.get("label_safety", 0.5)

        # [19-20] Temporal context
        state[19] = np.random.uniform(0, 1)  # Time of day normalized
        state[20] = np.random.uniform(0, 1)  # Season normalized

        return state

    def _calculate_reward(self, action: int, product: dict, user: dict) -> float:
        """
        Reward with deterministic core + realistic ambiguity via zone overlap.
        No random noise in reward — noise comes from environment sampling.
        
        REDUCE zone widened: risk [0.20, 0.55) to make it learnable.
        """
        edcs = product.get("detected_edcs", [])
        risk_level = product.get("risk_level", 0)

        # === Action-risk mapping with overlapping zones ===
        if not edcs:
            acceptable = {self.KEEP: 1.0, self.REDUCE: 0.2}
        elif risk_level < 0.20:
            acceptable = {self.KEEP: 1.0, self.REDUCE: 0.4}
        elif risk_level < 0.40:
            # REDUCE is clearly the best here
            acceptable = {self.KEEP: 0.2, self.REDUCE: 1.0, self.SUBSTITUTE: 0.3}
        elif risk_level < 0.55:
            # Transition zone: REDUCE still OK, SUBSTITUTE becoming better
            acceptable = {self.REDUCE: 0.6, self.SUBSTITUTE: 1.0}
        elif risk_level < 0.75:
            acceptable = {self.REDUCE: 0.1, self.SUBSTITUTE: 1.0, self.ELIMINATE: 0.5}
        elif risk_level < 0.85:
            acceptable = {self.SUBSTITUTE: 0.7, self.ELIMINATE: 1.0}
        else:
            acceptable = {self.SUBSTITUTE: 0.2, self.ELIMINATE: 1.0}

        # === Vulnerable user override ===
        is_vulnerable = user.get("is_pregnant") or user.get("is_child") or \
                       user.get("sensitivity_level", 0) > 0.7

        if is_vulnerable and edcs:
            # Shift everything up by one severity level
            if risk_level < 0.20:
                acceptable = {self.KEEP: 0.3, self.REDUCE: 1.0}
            elif risk_level < 0.40:
                acceptable = {self.REDUCE: 0.4, self.SUBSTITUTE: 1.0}
            else:
                acceptable = {self.SUBSTITUTE: 0.5, self.ELIMINATE: 1.0}
            has_critical = any(e.get("severity") == "critical" for e in edcs)
            if has_critical:
                acceptable = {self.ELIMINATE: 1.0}

        # === Compute reward ===
        if action in acceptable:
            reward = acceptable[action]
        else:
            # Penalty: further from ideal = worse
            ideal = max(acceptable, key=acceptable.get)
            distance = abs(action - ideal)
            reward = -0.3 * distance

        # Hard penalties
        if action == self.ELIMINATE and not edcs:
            reward = -0.8
        has_critical = any(e.get("severity") == "critical" for e in edcs)
        if action == self.KEEP and has_critical:
            reward = -1.5

        # Vulnerable protection bonus
        if is_vulnerable and action >= self.SUBSTITUTE and edcs:
            reward += 0.15

        # Tunisia availability bonus
        alt = product.get("best_alternative", {})
        if action == self.SUBSTITUTE and alt.get("tunisia_available", 0) > 0.5:
            reward += 0.1

        return np.clip(reward, -2.0, 2.0)

    def _sample_product(self) -> dict:
        """
        Sample a random product scenario for training.
        Distribution ensures all 4 risk zones get adequate coverage:
        - KEEP zone (risk < 0.20): ~25% of samples  
        - REDUCE zone (risk 0.20-0.40): ~25% of samples
        - SUBSTITUTE zone (risk 0.40-0.75): ~30% of samples
        - ELIMINATE zone (risk > 0.75): ~20% of samples
        """
        # Sample target zone first, then build product to match
        zone = np.random.choice(["keep", "reduce", "substitute", "eliminate"],
                                p=[0.25, 0.25, 0.30, 0.20])

        if zone == "keep":
            # No EDCs or very low risk
            if np.random.random() < 0.6:
                edcs = []
                risk_level = 0.0
            else:
                edcs = [{"severity": "low",
                         "risk_score": np.random.uniform(5, 18),
                         "mechanism": "Weak estrogen agonist"}]
                risk_level = np.random.uniform(0.05, 0.19)

        elif zone == "reduce":
            # 1 moderate EDC, risk in [0.20, 0.40)
            edcs = [{"severity": np.random.choice(["low", "moderate"]),
                     "risk_score": np.random.uniform(20, 40),
                     "mechanism": np.random.choice([
                         "Estrogen receptor agonist", "Weak estrogen agonist",
                         "Anti-androgen"])}]
            risk_level = np.random.uniform(0.20, 0.39)

        elif zone == "substitute":
            # 1-3 high EDCs, risk in [0.40, 0.75)
            n_edcs = np.random.choice([1, 2, 3])
            edcs = [{"severity": np.random.choice(["moderate", "high"]),
                     "risk_score": np.random.uniform(40, 75),
                     "mechanism": np.random.choice([
                         "Estrogen receptor agonist", "Anti-androgen",
                         "Thyroid disruption", "Reproductive toxicant"])}
                    for _ in range(n_edcs)]
            risk_level = np.random.uniform(0.40, 0.74)

        else:  # eliminate
            # Critical EDCs, risk > 0.75
            n_edcs = np.random.choice([1, 2, 3])
            edcs = [{"severity": np.random.choice(["high", "critical"]),
                     "risk_score": np.random.uniform(75, 100),
                     "mechanism": np.random.choice([
                         "Carcinogen + reproductive toxicant",
                         "Estrogen agonist + thyroid disruption",
                         "Multi-system EDC"])}
                    for _ in range(n_edcs)]
            risk_level = np.random.uniform(0.75, 0.99)

        return {
            "detected_edcs": edcs,
            "risk_level": risk_level,
            "ingredient_count": np.random.randint(5, 40),
            "ingredients_text": "PARFUM" if np.random.random() > 0.5 else "",
            "best_alternative": {
                "edc_free_score": np.random.uniform(0.5, 1.0),
                "price_ratio": np.random.uniform(0.3, 1.0),
                "tunisia_available": np.random.choice([0.0, 0.7, 1.0], p=[0.3, 0.3, 0.4]),
                "label_safety": np.random.uniform(0.3, 1.0),
            },
        }

    def _sample_user_profile(self) -> dict:
        """Sample a random user profile."""
        return {
            "age_group": np.random.uniform(0.1, 0.9),
            "is_pregnant": np.random.random() < 0.15,
            "is_child": np.random.random() < 0.1,
            "sensitivity_level": np.random.uniform(0.1, 0.9),
            "allergy_count": np.random.choice([0, 0, 0, 1, 1, 2, 3]),
        }

    def get_action_name(self, action: int) -> str:
        """Get human-readable action name."""
        return self.ACTION_NAMES.get(action, "UNKNOWN")
