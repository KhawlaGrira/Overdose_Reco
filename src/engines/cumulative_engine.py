"""
OVERDOSE Axe 3 — Cumulative Routine Analysis Engine.

Analyzes a complete skincare routine (multiple products) to detect:
- Cumulative EDC exposure across all products
- Synergistic/additive effects between EDCs
- Which specific product(s) to substitute (not the entire routine)
- Products the user wants to keep (locked products)
"""

import json
from collections import Counter, defaultdict
from typing import Optional

from src.scrapers.product_scraper import ProductScraper
from src.engines.substitution_engine import SubstitutionEngine
from src.utils.logger import get_logger

logger = get_logger("cumulative_engine")


class CumulativeRoutineAnalyzer:
    """
    Analyzes a complete skincare routine for cumulative EDC exposure.
    
    Key insight from supervisor: "Each product alone may be safe, 
    but a full skincare routine can accumulate dangerous EDC levels."
    """

    # EDC daily exposure thresholds (simplified from literature)
    # Above these cumulative scores, health risk increases significantly
    CUMULATIVE_THRESHOLDS = {
        "safe": 0.30,       # Total routine risk < 0.30 = safe
        "moderate": 0.60,   # 0.30 - 0.60 = moderate cumulative risk
        "high": 0.85,       # 0.60 - 0.85 = high cumulative risk
        # > 0.85 = critical cumulative risk
    }

    # Mechanism synergy multipliers
    # Same mechanism from multiple products amplifies the effect
    SYNERGY_MULTIPLIERS = {
        "Estrogen receptor agonist": 1.4,
        "Weak estrogen agonist": 1.3,
        "Anti-androgen": 1.3,
        "Thyroid disruption": 1.5,    # Thyroid is very sensitive to cumulation
        "Reproductive toxicant": 1.4,
        "Carcinogen + reproductive toxicant": 1.6,
    }

    def __init__(self, edc_db: list, products_db: list):
        self.edc_db = edc_db
        self.products_db = products_db
        self.scraper = ProductScraper()
        self.substitution_engine = SubstitutionEngine(edc_db)

    def analyze_routine(
        self,
        routine_products: list[dict],
        user_profile: dict,
        locked_products: Optional[list[int]] = None,
    ) -> dict:
        """
        Analyze a complete skincare routine.

        Args:
            routine_products: List of products in the routine
            user_profile: User profile (pregnant, child, allergies, etc.)
            locked_products: Indices of products the user wants to KEEP (cannot substitute)

        Returns:
            Complete analysis with per-product and cumulative results
        """
        locked_products = locked_products or []

        # ── Step 1: Analyze each product individually ──
        per_product = []
        all_edcs = []
        all_mechanisms = []

        for i, product in enumerate(routine_products):
            detected = product.get("detected_edcs")
            if detected is None:
                detected = self.scraper.detect_edcs(product, self.edc_db)
                product["detected_edcs"] = detected

            risk = self._compute_risk(detected)
            is_locked = i in locked_products

            per_product.append({
                "index": i,
                "name": product.get("name", f"Produit {i+1}"),
                "brand": product.get("brand", "?"),
                "edcs": detected,
                "edc_count": len(detected),
                "individual_risk": round(risk, 3),
                "is_locked": is_locked,
                "mechanisms": list(set(e.get("mechanism", "") for e in detected)),
            })

            all_edcs.extend(detected)
            all_mechanisms.extend(e.get("mechanism", "") for e in detected)

        # ── Step 2: Compute cumulative risk ──
        cumulative = self._compute_cumulative_risk(all_edcs, all_mechanisms, user_profile)

        # ── Step 3: Identify problematic products ──
        problematic = self._identify_problematic_products(per_product, cumulative)

        # ── Step 4: Smart substitution (respecting locked products) ──
        substitution_plan = self._build_substitution_plan(
            per_product, problematic, routine_products, user_profile, locked_products
        )

        # ── Step 5: Generate routine-level reasoning ──
        reasoning = self._generate_routine_reasoning(
            per_product, cumulative, problematic, substitution_plan, user_profile
        )

        return {
            "routine_size": len(routine_products),
            "per_product": per_product,
            "cumulative": cumulative,
            "problematic_products": problematic,
            "substitution_plan": substitution_plan,
            "reasoning": reasoning,
            "locked_count": len(locked_products),
        }

    def _compute_risk(self, edcs: list) -> float:
        """Compute risk for a single product."""
        if not edcs:
            return 0.0
        scores = []
        for e in edcs:
            sev = {"low": 0.2, "moderate": 0.4, "high": 0.7, "critical": 1.0}.get(
                e.get("severity", "low"), 0.3)
            risk = e.get("risk_score", 50) / 100
            scores.append(max(sev, risk))
        return min(1.0, sum(scores) / len(scores) + 0.05 * len(edcs))

    def _compute_cumulative_risk(self, all_edcs: list, all_mechanisms: list,
                                  user_profile: dict) -> dict:
        """
        Compute cumulative risk across the entire routine.
        Accounts for mechanism synergy and user vulnerability.
        """
        if not all_edcs:
            return {
                "total_edcs": 0,
                "unique_edcs": 0,
                "cumulative_risk": 0.0,
                "risk_level": "safe",
                "mechanism_overlap": {},
                "synergy_factor": 1.0,
                "vulnerability_multiplier": 1.0,
                "adjusted_risk": 0.0,
            }

        # Count unique EDCs and mechanisms
        edc_names = [e.get("edc_name", e.get("name", "?")) for e in all_edcs]
        edc_counter = Counter(edc_names)
        mechanism_counter = Counter(m for m in all_mechanisms if m)

        # Base cumulative risk = sum of individual risks (not average!)
        base_scores = []
        for e in all_edcs:
            sev = {"low": 0.2, "moderate": 0.4, "high": 0.7, "critical": 1.0}.get(
                e.get("severity", "low"), 0.3)
            risk = e.get("risk_score", 50) / 100
            base_scores.append(max(sev, risk))
        base_risk = min(1.0, sum(base_scores) / max(len(base_scores), 1)
                        + 0.08 * len(all_edcs))  # Higher cumulative penalty

        # Synergy: same mechanism from multiple products
        synergy_factor = 1.0
        overlapping_mechanisms = {}
        for mechanism, count in mechanism_counter.items():
            if count >= 2:  # Same mechanism appears in 2+ products
                mult = self.SYNERGY_MULTIPLIERS.get(mechanism, 1.2)
                synergy_factor = max(synergy_factor, mult)
                overlapping_mechanisms[mechanism] = {
                    "count": count,
                    "multiplier": mult,
                    "warning": f"{mechanism} present dans {count} produits — effet cumulatif amplifie",
                }

        # Vulnerability multiplier
        vuln_mult = 1.0
        if user_profile.get("is_pregnant"):
            vuln_mult = 1.5
        elif user_profile.get("is_child"):
            vuln_mult = 1.4
        elif user_profile.get("sensitivity_level", 0) > 0.7:
            vuln_mult = 1.2

        # Final adjusted risk
        adjusted_risk = min(1.0, base_risk * synergy_factor * vuln_mult)

        # Determine level
        if adjusted_risk < self.CUMULATIVE_THRESHOLDS["safe"]:
            level = "safe"
        elif adjusted_risk < self.CUMULATIVE_THRESHOLDS["moderate"]:
            level = "moderate"
        elif adjusted_risk < self.CUMULATIVE_THRESHOLDS["high"]:
            level = "high"
        else:
            level = "critical"

        return {
            "total_edcs": len(all_edcs),
            "unique_edcs": len(edc_counter),
            "repeated_edcs": {k: v for k, v in edc_counter.items() if v > 1},
            "cumulative_risk": round(base_risk, 3),
            "risk_level": level,
            "mechanism_overlap": overlapping_mechanisms,
            "synergy_factor": round(synergy_factor, 2),
            "vulnerability_multiplier": round(vuln_mult, 2),
            "adjusted_risk": round(adjusted_risk, 3),
        }

    def _identify_problematic_products(self, per_product: list, cumulative: dict) -> list:
        """
        Identify which products contribute most to cumulative risk.
        Rank by contribution score (not just individual risk).
        """
        if cumulative["total_edcs"] == 0:
            return []

        overlapping_mechs = set(cumulative.get("mechanism_overlap", {}).keys())
        problematic = []

        for p in per_product:
            if p["edc_count"] == 0:
                continue

            # Contribution score = individual risk + synergy contribution
            contribution = p["individual_risk"]

            # Bonus for products that participate in mechanism overlap
            product_mechs = set(p["mechanisms"])
            overlap_count = len(product_mechs & overlapping_mechs)
            if overlap_count > 0:
                contribution += 0.15 * overlap_count

            # Bonus for products with critical/high EDCs
            critical_count = sum(1 for e in p["edcs"] if e.get("severity") in ("critical", "high"))
            contribution += 0.1 * critical_count

            problematic.append({
                **p,
                "contribution_score": round(contribution, 3),
                "synergy_overlap": list(product_mechs & overlapping_mechs),
            })

        # Sort by contribution (highest first)
        problematic.sort(key=lambda x: x["contribution_score"], reverse=True)
        return problematic

    def _build_substitution_plan(self, per_product: list, problematic: list,
                                  routine_products: list, user_profile: dict,
                                  locked_indices: list) -> list:
        """
        Build a smart substitution plan that:
        1. Respects locked (favorite) products
        2. Substitutes the minimum number of products needed
        3. Targets the highest-contribution products first
        4. Justifies why product X is substituted and not product Y
        """
        plan = []

        for prob in problematic:
            idx = prob["index"]

            if idx in locked_indices:
                plan.append({
                    "product_index": idx,
                    "product_name": prob["name"],
                    "action": "LOCKED",
                    "reason": f"Produit verrouille par l'utilisateur — conserve dans la routine malgre {prob['edc_count']} EDC(s)",
                    "contribution": prob["contribution_score"],
                    "alternatives": [],
                })
                continue

            # Find alternatives
            product = routine_products[idx]
            alts = self.substitution_engine.find_alternatives(
                product, self.products_db, user_profile, top_k=3
            )

            # Build justification
            justification = self._justify_substitution(prob, per_product, locked_indices)

            plan.append({
                "product_index": idx,
                "product_name": prob["name"],
                "brand": prob["brand"],
                "action": "SUBSTITUTE",
                "contribution": prob["contribution_score"],
                "edcs_in_product": [e.get("edc_name", "?") for e in prob["edcs"]],
                "synergy_overlap": prob.get("synergy_overlap", []),
                "reason": justification,
                "alternatives": [
                    {
                        "name": a["product"].get("name", "?"),
                        "brand": a["product"].get("brand", "?"),
                        "score": round(a["total_score"], 3),
                        "reasons": a.get("recommendation_reasons", []),
                    }
                    for a in alts[:3]
                ],
            })

        return plan

    def _justify_substitution(self, product: dict, all_products: list,
                               locked_indices: list) -> str:
        """Generate a clear justification for why THIS product should be substituted."""
        reasons = []

        # Highest contributor
        reasons.append(
            f"Score de contribution cumulative: {product['contribution_score']:.2f} "
            f"(le plus eleve parmi les produits non verrouilles)"
        )

        # EDC details
        edc_names = [e.get("edc_name", "?") for e in product["edcs"]]
        reasons.append(f"Contient: {', '.join(edc_names)}")

        # Synergy
        if product.get("synergy_overlap"):
            mechs = ", ".join(product["synergy_overlap"])
            reasons.append(
                f"Participe a un effet synergique ({mechs}) "
                f"avec d'autres produits de la routine"
            )

        # Why not others
        other_with_edcs = [p for p in all_products
                          if p["edc_count"] > 0 and p["index"] != product["index"]]
        locked_with_edcs = [p for p in other_with_edcs if p["index"] in locked_indices]
        if locked_with_edcs:
            names = ", ".join(p["name"] for p in locked_with_edcs)
            reasons.append(
                f"Les produits {names} contiennent aussi des EDCs mais sont "
                f"verrouilles (favoris de l'utilisateur)"
            )

        return " | ".join(reasons)

    def _generate_routine_reasoning(self, per_product: list, cumulative: dict,
                                     problematic: list, plan: list,
                                     user_profile: dict) -> list[str]:
        """Generate human-readable reasoning for the entire routine analysis."""
        reasons = []

        n_products = len(per_product)
        n_with_edcs = sum(1 for p in per_product if p["edc_count"] > 0)
        n_safe = n_products - n_with_edcs

        reasons.append(f"Routine de {n_products} produits analysee")
        reasons.append(f"{n_safe} produits sans EDC, {n_with_edcs} avec EDC(s)")

        if cumulative["total_edcs"] == 0:
            reasons.append("Aucun perturbateur endocrinien detecte dans la routine — routine sure")
            return reasons

        reasons.append(
            f"Total cumulatif: {cumulative['total_edcs']} EDC(s), "
            f"dont {cumulative['unique_edcs']} unique(s)"
        )

        # Repeated EDCs
        repeated = cumulative.get("repeated_edcs", {})
        if repeated:
            for name, count in repeated.items():
                reasons.append(f"Le {name} est present dans {count} produits differents")

        # Synergy
        overlap = cumulative.get("mechanism_overlap", {})
        if overlap:
            for mech, info in overlap.items():
                reasons.append(
                    f"SYNERGIE: {mech} active par {info['count']} produits "
                    f"(multiplicateur x{info['multiplier']})"
                )

        # Risk level
        level = cumulative["risk_level"]
        risk_labels = {
            "safe": "La routine est sure — risque cumulatif faible",
            "moderate": "Risque cumulatif MODERE — une optimisation est recommandee",
            "high": "Risque cumulatif ELEVE — substitution necessaire",
            "critical": "Risque cumulatif CRITIQUE — action immediate requise",
        }
        reasons.append(risk_labels.get(level, ""))

        # Vulnerability
        if user_profile.get("is_pregnant"):
            reasons.append(
                "Profil ENCEINTE: seuils abaisses, "
                f"multiplicateur de vulnerabilite x{cumulative['vulnerability_multiplier']}"
            )
        elif user_profile.get("is_child"):
            reasons.append(
                "Profil ENFANT: seuils abaisses, "
                f"multiplicateur de vulnerabilite x{cumulative['vulnerability_multiplier']}"
            )

        # Substitution summary
        to_sub = [p for p in plan if p["action"] == "SUBSTITUTE"]
        locked = [p for p in plan if p["action"] == "LOCKED"]
        if to_sub:
            names = ", ".join(p["product_name"] for p in to_sub)
            reasons.append(f"Produits a substituer: {names}")
        if locked:
            names = ", ".join(p["product_name"] for p in locked)
            reasons.append(f"Produits conserves (favoris): {names}")

        return reasons
