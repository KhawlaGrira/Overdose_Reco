"""
Safer Product Substitution Engine — 9-Dimension Scoring.
Finds and ranks safer alternatives for products containing EDCs.

Dimensions:
1. EDC-Free Score (0-1) — Absence of known EDCs
2. Category Match (0-1) — Same product category
3. Ingredient Similarity (0-1) — Overlapping safe ingredients
4. Brand Trust (0-1) — Known safe brands
5. Price Ratio (0-1) — Affordability relative to original
6. Tunisia Availability (0-1) — Available in Tunisian stores
7. Eco Score (0-1) — Environmental rating
8. Label Safety (0-1) — Bio/organic/hypoallergenic labels
9. Cross-Toxicity Check (0-1) — No hidden toxic interactions
"""

import json
from typing import Optional
from pathlib import Path

from src.config.settings import get_settings
from src.utils.logger import get_logger, log_agent_action

logger = get_logger("substitution_engine")

# Trusted "clean" brands known for EDC-free formulations
TRUSTED_BRANDS = {
    "weleda", "cattier", "so'bio etic", "lavera", "logona", "melvita",
    "natessance", "coslys", "avril", "douce nature", "emma noël",
    "phyt's", "ballot-flurin", "acorelle", "nuxe bio", "florame",
    "mademoiselle bio", "bio beauté", "sanoflore", "patyka",
    # Brands available in Tunisia with clean formulations
    "bioderma", "avene", "uriage", "svr", "ducray",
    "mustela", "biolane", "phyteal",
}

# Safe label keywords
SAFE_LABELS = {
    "bio", "organic", "naturel", "natural", "sans paraben", "paraben-free",
    "hypoallergenic", "hypoallergénique", "sans phthalate", "vegan",
    "ecocert", "cosmos", "natrue", "cruelty-free", "dermatologically tested",
}

# Dimension weights (sum = 1.0)
WEIGHTS = {
    "edc_free": 0.25,
    "category_match": 0.10,
    "ingredient_similarity": 0.10,
    "brand_trust": 0.10,
    "price_ratio": 0.08,
    "tunisia_available": 0.12,
    "eco_score": 0.08,
    "label_safety": 0.07,
    "cross_toxicity": 0.10,
}


class SubstitutionEngine:
    """
    Multi-criteria scoring engine for finding safer product alternatives.
    Uses 9 dimensions with weighted scoring.
    """

    def __init__(self, edc_database: list[dict] = None):
        self.settings = get_settings()
        self.edc_database = edc_database or []
        self.edc_inci_set = {
            edc.get("inci", "").upper()
            for edc in self.edc_database if edc.get("inci")
        }

    def load_edc_database(self, path: Optional[Path] = None):
        """Load EDC database from file."""
        path = path or self.settings.edc_database_path
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                self.edc_database = json.load(f)
                self.edc_inci_set = {
                    edc.get("inci", "").upper()
                    for edc in self.edc_database if edc.get("inci")
                }

    def find_alternatives(self, product: dict, candidates: list[dict],
                          user_profile: dict = None, top_k: int = 5) -> list[dict]:
        """
        Find and rank top-k safer alternatives for a given product.

        Args:
            product: The original product with detected EDCs
            candidates: List of candidate alternative products
            user_profile: Optional user vulnerability profile
            top_k: Number of alternatives to return
        """
        scored = []

        for candidate in candidates:
            # Skip if same product
            if candidate.get("barcode") == product.get("barcode"):
                continue

            scores = self._score_candidate(product, candidate, user_profile)
            total = sum(scores[dim] * WEIGHTS[dim] for dim in WEIGHTS)

            scored.append({
                "product": candidate,
                "total_score": round(total, 4),
                "dimension_scores": {k: round(v, 4) for k, v in scores.items()},
                "recommendation_reasons": self._generate_reasons(scores, candidate),
            })

        # Sort by total score descending
        scored.sort(key=lambda x: x["total_score"], reverse=True)

        result = scored[:top_k]
        log_agent_action("SubstitutionEngine",
                         f"Found {len(result)} alternatives",
                         f"for {product.get('name', 'unknown')}")
        return result

    def _score_candidate(self, original: dict, candidate: dict,
                          user_profile: dict = None) -> dict:
        """Calculate all 9 dimension scores for a candidate."""
        return {
            "edc_free": self._score_edc_free(candidate),
            "category_match": self._score_category_match(original, candidate),
            "ingredient_similarity": self._score_ingredient_similarity(original, candidate),
            "brand_trust": self._score_brand_trust(candidate),
            "price_ratio": self._score_price_ratio(original, candidate),
            "tunisia_available": self._score_tunisia_available(candidate),
            "eco_score": self._score_eco(candidate),
            "label_safety": self._score_labels(candidate),
            "cross_toxicity": self._score_cross_toxicity(candidate, user_profile),
        }

    def _score_edc_free(self, candidate: dict) -> float:
        """Score based on absence of EDCs in ingredients."""
        ingredients = candidate.get("ingredients_text", "").upper()
        if not ingredients:
            return 0.5  # Unknown

        edc_found = 0
        for inci in self.edc_inci_set:
            if inci in ingredients:
                edc_found += 1

        if edc_found == 0:
            return 1.0
        elif edc_found <= 2:
            return 0.3
        else:
            return 0.0

    def _score_category_match(self, original: dict, candidate: dict) -> float:
        """Score based on category similarity."""
        orig_cat = set(original.get("categories", "").lower().split(","))
        cand_cat = set(candidate.get("categories", "").lower().split(","))

        orig_cat = {c.strip() for c in orig_cat if c.strip()}
        cand_cat = {c.strip() for c in cand_cat if c.strip()}

        if not orig_cat or not cand_cat:
            return 0.3

        overlap = len(orig_cat & cand_cat)
        total = len(orig_cat | cand_cat)

        return overlap / total if total > 0 else 0.3

    def _score_ingredient_similarity(self, original: dict, candidate: dict) -> float:
        """Score based on overlap of safe ingredients (excluding EDCs)."""
        orig_tags = set(original.get("ingredients_tags", []))
        cand_tags = set(candidate.get("ingredients_tags", []))

        # Remove EDC ingredients
        orig_safe = {t for t in orig_tags if t.replace("en:", "").upper() not in self.edc_inci_set}
        cand_safe = {t for t in cand_tags if t.replace("en:", "").upper() not in self.edc_inci_set}

        if not orig_safe or not cand_safe:
            return 0.3

        overlap = len(orig_safe & cand_safe)
        total = len(orig_safe | cand_safe)

        return overlap / total if total > 0 else 0.3

    def _score_brand_trust(self, candidate: dict) -> float:
        """Score based on brand reputation for clean formulations."""
        brand = candidate.get("brand", "").lower().strip()
        if brand in TRUSTED_BRANDS:
            return 1.0
        # Partial match
        for trusted in TRUSTED_BRANDS:
            if trusted in brand or brand in trusted:
                return 0.8
        return 0.4

    def _score_price_ratio(self, original: dict, candidate: dict) -> float:
        """Score based on price affordability."""
        orig_price = original.get("tunisia", {}).get("price_tnd")
        cand_price = candidate.get("tunisia", {}).get("price_tnd")

        if not orig_price or not cand_price:
            return 0.5  # Unknown

        ratio = cand_price / orig_price
        if ratio <= 1.0:
            return 1.0  # Cheaper or same
        elif ratio <= 1.3:
            return 0.8  # Up to 30% more expensive
        elif ratio <= 1.5:
            return 0.6
        elif ratio <= 2.0:
            return 0.3
        else:
            return 0.1  # More than 2x expensive

    def _score_tunisia_available(self, candidate: dict) -> float:
        """Score based on availability in Tunisia."""
        tunisia = candidate.get("tunisia", {})
        if tunisia.get("available"):
            if tunisia.get("price_tnd"):
                return 1.0  # Available with known price
            return 0.7  # Available but price unknown
        return 0.1  # Not found in Tunisia

    def _score_eco(self, candidate: dict) -> float:
        """Score based on eco-score rating."""
        eco_map = {"a": 1.0, "b": 0.8, "c": 0.6, "d": 0.3, "e": 0.1}
        eco = candidate.get("ecoscore", "").lower()
        return eco_map.get(eco, 0.5)

    def _score_labels(self, candidate: dict) -> float:
        """Score based on safety-related labels."""
        labels = candidate.get("labels", "").lower()
        if not labels:
            return 0.3

        safe_count = sum(1 for label in SAFE_LABELS if label in labels)
        return min(1.0, 0.3 + safe_count * 0.15)

    def _score_cross_toxicity(self, candidate: dict, user_profile: dict = None) -> float:
        """
        Score based on cross-toxicity check.
        Penalizes products with ingredient combinations that may be harmful together.
        Also considers user vulnerability profile.
        """
        ingredients = candidate.get("ingredients_text", "").upper()
        score = 1.0

        # Check for known problematic combinations
        problematic_combos = [
            (["RETINOL", "RETINYL"], ["BENZOYL PEROXIDE", "SALICYLIC ACID"]),
            (["VITAMIN C", "ASCORBIC ACID"], ["NIACINAMIDE"]),
            (["AHA", "GLYCOLIC ACID", "LACTIC ACID"], ["RETINOL", "RETINYL"]),
        ]

        for group_a, group_b in problematic_combos:
            has_a = any(ing in ingredients for ing in group_a)
            has_b = any(ing in ingredients for ing in group_b)
            if has_a and has_b:
                score -= 0.15

        # User vulnerability adjustments
        if user_profile:
            if user_profile.get("is_pregnant"):
                # Extra penalty for retinoids, salicylic acid during pregnancy
                pregnancy_avoid = ["RETINOL", "RETINYL", "RETINAL", "SALICYLIC ACID",
                                   "HYDROQUINONE", "FORMALDEHYDE"]
                for ing in pregnancy_avoid:
                    if ing in ingredients:
                        score -= 0.2

            if user_profile.get("is_child"):
                # Stricter for children
                child_avoid = ["FRAGRANCE", "PARFUM", "ALCOHOL DENAT", "SLS",
                              "SODIUM LAURYL SULFATE"]
                for ing in child_avoid:
                    if ing in ingredients:
                        score -= 0.1

            if user_profile.get("allergies"):
                for allergen in user_profile["allergies"]:
                    if allergen.upper() in ingredients:
                        score = 0.0  # Absolute disqualification

        return max(0.0, score)

    def _generate_reasons(self, scores: dict, candidate: dict) -> list[str]:
        """Generate human-readable recommendation reasons."""
        reasons = []

        if scores["edc_free"] >= 0.9:
            reasons.append("Aucun perturbateur endocrinien détecté")
        if scores["category_match"] >= 0.5:
            reasons.append("Même catégorie de produit")
        if scores["brand_trust"] >= 0.8:
            reasons.append(f"Marque de confiance ({candidate.get('brand', '')})")
        if scores["tunisia_available"] >= 0.7:
            tunisia = candidate.get("tunisia", {})
            price = tunisia.get("price_tnd")
            store = tunisia.get("store", "")
            if price:
                reasons.append(f"Disponible en Tunisie ({price} TND — {store})")
            else:
                reasons.append("Disponible en Tunisie")
        if scores["label_safety"] >= 0.6:
            reasons.append("Labels bio/naturel/hypoallergénique")
        if scores["eco_score"] >= 0.7:
            reasons.append("Bon éco-score")

        if not reasons:
            reasons.append("Alternative potentielle")

        return reasons

    def get_dimension_weights(self) -> dict:
        """Return current dimension weights for explainability."""
        return WEIGHTS.copy()
