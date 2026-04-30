"""Tests for RL module — 20 tests."""
import sys
import numpy as np
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.agents.rl.environment import EDCRecommendationEnv


class TestEnvironment:
    def setup_method(self):
        self.env = EDCRecommendationEnv()

    def test_obs_space_shape(self):
        assert self.env.observation_space.shape == (21,)

    def test_action_space_size(self):
        assert self.env.action_space.n == 4

    def test_reset_valid(self):
        obs, info = self.env.reset()
        assert obs.shape == (21,) and np.all(obs >= 0) and np.all(obs <= 1)

    def test_step_tuple(self):
        self.env.reset()
        obs, r, t, tr, i = self.env.step(0)
        assert obs.shape == (21,)

    def test_action_names(self):
        assert self.env.get_action_name(0) == "KEEP"
        assert self.env.get_action_name(3) == "ELIMINATE"

    def test_episode_terminates(self):
        self.env.reset()
        done = False
        for _ in range(200):
            _, _, done, _, _ = self.env.step(self.env.action_space.sample())
            if done: break
        assert done

    def test_reward_range(self):
        self.env.reset()
        for _ in range(20):
            _, r, d, _, _ = self.env.step(self.env.action_space.sample())
            assert -2.0 <= r <= 2.0
            if d: self.env.reset()

    def test_keep_safe_positive(self):
        self.env.reset()
        p = {"detected_edcs": [], "risk_level": 0, "ingredient_count": 10,
             "ingredients_text": "", "best_alternative": {}}
        u = {"is_pregnant": False, "is_child": False, "sensitivity_level": 0.3}
        assert self.env._calculate_reward(0, p, u) > 0

    def test_keep_dangerous_negative(self):
        edcs = [{"severity": "critical", "risk_score": 90, "mechanism": "E"}]
        p = {"detected_edcs": edcs, "risk_level": 0.9, "ingredient_count": 10,
             "ingredients_text": "", "best_alternative": {}}
        u = {"is_pregnant": False, "is_child": False, "sensitivity_level": 0.3}
        assert self.env._calculate_reward(0, p, u) < 0

    def test_eliminate_safe_negative(self):
        p = {"detected_edcs": [], "risk_level": 0, "ingredient_count": 10,
             "ingredients_text": "", "best_alternative": {}}
        u = {"is_pregnant": False, "is_child": False, "sensitivity_level": 0.3}
        assert self.env._calculate_reward(3, p, u) < 0

    def test_substitute_dangerous_positive(self):
        edcs = [{"severity": "high", "risk_score": 70, "mechanism": "E"}]
        p = {"detected_edcs": edcs, "risk_level": 0.7, "ingredient_count": 10,
             "ingredients_text": "", "best_alternative": {"tunisia_available": 1.0}}
        u = {"is_pregnant": False, "is_child": False, "sensitivity_level": 0.3}
        assert self.env._calculate_reward(2, p, u) > 0

    def test_vulnerable_stricter(self):
        edcs = [{"severity": "moderate", "risk_score": 45, "mechanism": "E"}]
        p = {"detected_edcs": edcs, "risk_level": 0.45, "ingredient_count": 10,
             "ingredients_text": "", "best_alternative": {}}
        rn = self.env._calculate_reward(0, p, {"is_pregnant": False, "is_child": False, "sensitivity_level": 0.3})
        rp = self.env._calculate_reward(0, p, {"is_pregnant": True, "is_child": False, "sensitivity_level": 0.8})
        assert rp <= rn

    def test_sample_product(self):
        p = self.env._sample_product()
        assert "detected_edcs" in p and "risk_level" in p

    def test_sample_user(self):
        u = self.env._sample_user_profile()
        assert "is_pregnant" in u and "is_child" in u

    def test_build_state(self):
        self.env.reset()
        s = self.env._build_state(self.env.current_product, self.env.current_user)
        assert s.shape == (21,) and s.dtype == np.float32


class TestRecommender:
    def test_import(self):
        from src.agents.rl.recommender import RecommenderAgent
        assert RecommenderAgent() is not None

    def test_safe_keep(self):
        from src.agents.rl.recommender import RecommenderAgent
        a = RecommenderAgent()
        assert a.recommend({"name": "S", "detected_edcs": [], "ingredients_text": "A"})["action"] == "KEEP"

    def test_dangerous_act(self):
        from src.agents.rl.recommender import RecommenderAgent
        a = RecommenderAgent()
        edcs = [{"edc_name": "X", "severity": "critical", "mechanism": "E", "risk_score": 95}]
        assert a.recommend({"name": "D", "detected_edcs": edcs, "ingredients_text": "X"})["action"] in ["SUBSTITUTE", "ELIMINATE"]

    def test_pregnant_override(self):
        from src.agents.rl.recommender import RecommenderAgent
        a = RecommenderAgent()
        edcs = [{"edc_name": "X", "severity": "high", "mechanism": "E", "risk_score": 70}]
        r = a.recommend({"name": "R", "detected_edcs": edcs, "ingredients_text": "X"},
                        {"is_pregnant": True, "is_child": False})
        assert r.get("safety_override") or r["action"] in ["SUBSTITUTE", "ELIMINATE"]

    def test_has_reasoning(self):
        from src.agents.rl.recommender import RecommenderAgent
        a = RecommenderAgent()
        r = a.recommend({"name": "P", "detected_edcs": [], "ingredients_text": "A"})
        assert "reasoning" in r and len(r["reasoning"]) > 0
