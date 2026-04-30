"""
Cumulative Routine Analysis Engine.

Analyzes a complete skincare/cosmetic routine (multiple products together):
- Detects EDC accumulation across products
- Identifies which specific product(s) cause the problem
- Recommends targeted substitution (replace product X, keep product Y)
- Respects user preferences (locked products they want to keep)
- Explains WHY product X is the one to substitute, not product Y
"""

import json
from typing import Optional
from src.scrapers.product_scraper import ProductScraper
from src.engines.substitution_engine import SubstitutionEngine
from src.agents.rl.recommender import RecommenderAgent
from src.utils.logger import get_logger

logger = get_logger("routine_analyzer")


class RoutineAnalyzer:
    """
    Analyzes a complete product routine for cumulative EDC exposure.

    Key insight: each product alone might be safe (KEEP), but when used together
    the cumulative EDC load can push the risk into REDUCE or SUBSTITUTE territory.

    This engine:
    1. Analyzes each product individually
    2. Computes cumulative exposure (all EDCs across all products)
    3. Identifies the "worst offenders" — products contributing most to risk
    4. Respects locked products (user wants to keep them)
    5. Recommends the minimum number of substitutions to bring risk down
    6. Explains why each substitution target was chosen
    """

    def __init__(self, edc_db: list, products_db: list):
        self.edc_db = edc_db
        self.products_db = products_db
        self.scraper = ProductScraper()
        self.engine = SubstitutionEngine(edc_db)
        try:
            self.recommender = RecommenderAgent()
        except Exception:
            self.recommender = None

    def analyze_routine(self, routine_products: list, user_profile: dict,
                        locked_indices: list = None) -> dict:
        """
        Analyze a complete routine.

        Args:
            routine_products: List of product dicts (name, ingredients_text, etc.)
            user_profile: User profile (is_pregnant, is_child, sensitivity, allergies)
            locked_indices: Indices of products the user wants to keep (0-based)

        Returns:
            Complete analysis with individual + cumulative results
        """
        locked_indices = locked_indices or []

        # ── Step 1: Analyze each product individually ──
        individual_results = []
        all_edcs_flat = []  # All EDCs across all products
        edc_sources = {}    # EDC name → list of product indices

        for i, product in enumerate(routine_products):
            detected = self.scraper.detect_edcs(product, self.edc_db)
            product["detected_edcs"] = detected

            # Individual recommendation
            rec = {"action": "KEEP", "confidence": 0.5, "risk_level": 0}
            if self.recommender:
                rec = self.recommender.recommend(product, user_profile)

            individual_results.append({
                "index": i,
                "product": product,
                "name": product.get("name", f"Produit {i+1}"),
                "brand": product.get("brand", "?"),
                "edcs": detected,
                "edc_count": len(detected),
                "recommendation": rec,
                "action": rec.get("action", "KEEP"),
                "risk_level": rec.get("risk_level", 0),
                "confidence": rec.get("confidence", 0),
                "is_locked": i in locked_indices,
            })

            # Track EDC sources
            for edc in detected:
                name = edc.get("edc_name", edc.get("name", "?"))
                all_edcs_flat.append(edc)
                if name not in edc_sources:
                    edc_sources[name] = []
                edc_sources[name].append(i)

        # ── Step 2: Compute cumulative exposure ──
        cumulative = self._compute_cumulative(all_edcs_flat, user_profile)

        # ── Step 3: Identify worst offenders ──
        offenders = self._rank_offenders(individual_results, edc_sources, locked_indices)

        # ── Step 4: Generate targeted substitution plan ──
        substitution_plan = self._generate_substitution_plan(
            individual_results, offenders, cumulative, user_profile, locked_indices
        )

        # ── Step 5: Build result ──
        result = {
            "routine_size": len(routine_products),
            "total_edcs": len(all_edcs_flat),
            "unique_edcs": len(edc_sources),
            "edc_sources": {k: [individual_results[i]["name"] for i in v]
                           for k, v in edc_sources.items()},
            "individual_results": individual_results,
            "cumulative": cumulative,
            "offenders": offenders,
            "substitution_plan": substitution_plan,
            "locked_products": [individual_results[i]["name"] for i in locked_indices],
            "summary": self._generate_summary(
                individual_results, cumulative, substitution_plan, locked_indices
            ),
        }

        logger.info(f"Routine analysis: {len(routine_products)} products, "
                    f"{len(all_edcs_flat)} EDCs, "
                    f"cumulative risk={cumulative['cumulative_risk']:.2f}")

        return result

    def _compute_cumulative(self, all_edcs: list, user_profile: dict) -> dict:
        """Compute cumulative EDC exposure across all products."""

        if not all_edcs:
            return {
                "cumulative_risk": 0.0,
                "risk_level": "SAFE",
                "total_edc_count": 0,
                "unique_edc_count": 0,
                "mechanism_diversity": 0,
                "severity_breakdown": {},
                "mechanisms": [],
                "interaction_warnings": [],
            }

        # Severity weights
        sev_weights = {"low": 0.2, "moderate": 0.4, "high": 0.7, "critical": 1.0}

        # Aggregate
        scores = [max(sev_weights.get(e.get("severity", "low"), 0.2),
                      e.get("risk_score", 30) / 100) for e in all_edcs]

        # Cumulative risk: mean + bonus for quantity + bonus for diversity
        mean_risk = sum(scores) / len(scores)
        quantity_bonus = 0.03 * len(all_edcs)  # Each EDC adds 3%
        mechanisms = list(set(e.get("mechanism", "") for e in all_edcs if e.get("mechanism")))
        diversity_bonus = 0.05 * len(mechanisms)  # Multiple mechanisms = worse

        cumulative_risk = min(1.0, mean_risk + quantity_bonus + diversity_bonus)

        # Vulnerability adjustment
        is_vulnerable = user_profile.get("is_pregnant") or user_profile.get("is_child") or \
                       user_profile.get("sensitivity_level", 0) > 0.7
        if is_vulnerable:
            cumulative_risk = min(1.0, cumulative_risk * 1.3)

        # Severity breakdown
        sev_breakdown = {}
        for e in all_edcs:
            s = e.get("severity", "low")
            sev_breakdown[s] = sev_breakdown.get(s, 0) + 1

        # Risk level label
        if cumulative_risk < 0.15:
            risk_level = "SAFE"
        elif cumulative_risk < 0.30:
            risk_level = "LOW"
        elif cumulative_risk < 0.50:
            risk_level = "MODERATE"
        elif cumulative_risk < 0.75:
            risk_level = "HIGH"
        else:
            risk_level = "CRITICAL"

        # Interaction warnings
        warnings = []
        if len(mechanisms) >= 3:
            warnings.append(
                f"Exposition a {len(mechanisms)} mecanismes differents — "
                f"risque d'effet cocktail (interactions synergiques)"
            )
        if sev_breakdown.get("critical", 0) > 0:
            warnings.append("Presence d'EDC(s) de severite CRITIQUE dans la routine")
        if sev_breakdown.get("high", 0) >= 2:
            warnings.append(
                f"{sev_breakdown['high']} EDCs de haute severite — exposition cumulee significative"
            )
        if is_vulnerable:
            warnings.append("Profil vulnerable detecte — seuils de risque abaisses")
        if len(all_edcs) >= 5:
            warnings.append(
                f"{len(all_edcs)} EDCs au total — charge chimique elevee meme si chaque produit semble acceptable"
            )

        return {
            "cumulative_risk": round(cumulative_risk, 3),
            "risk_level": risk_level,
            "total_edc_count": len(all_edcs),
            "unique_edc_count": len(set(e.get("edc_name", e.get("name", "?")) for e in all_edcs)),
            "mechanism_diversity": len(mechanisms),
            "severity_breakdown": sev_breakdown,
            "mechanisms": mechanisms,
            "interaction_warnings": warnings,
        }

    def _rank_offenders(self, results: list, edc_sources: dict,
                        locked_indices: list) -> list:
        """
        Rank products by their contribution to cumulative risk.
        Higher score = worse offender = should be substituted first.
        """
        sev_weights = {"low": 1, "moderate": 3, "high": 7, "critical": 15}

        offenders = []
        for r in results:
            if r["edc_count"] == 0:
                continue

            # Offense score = sum of severity weights of its EDCs
            offense = sum(sev_weights.get(e.get("severity", "low"), 1) for e in r["edcs"])

            # Bonus: if this product has UNIQUE EDCs (not shared with others)
            unique_edcs = sum(1 for e in r["edcs"]
                            if len(edc_sources.get(e.get("edc_name", "?"), [])) == 1)

            # Penalty: if product is locked, it costs more to substitute
            locked_penalty = 0
            if r["is_locked"]:
                locked_penalty = -1000  # Effectively can't substitute

            offenders.append({
                "index": r["index"],
                "name": r["name"],
                "brand": r["brand"],
                "edc_count": r["edc_count"],
                "edcs": [{"name": e.get("edc_name", "?"), "severity": e.get("severity", "low")}
                         for e in r["edcs"]],
                "offense_score": offense + unique_edcs * 2 + locked_penalty,
                "unique_edcs": unique_edcs,
                "is_locked": r["is_locked"],
                "individual_action": r["action"],
                "individual_risk": r["risk_level"],
            })

        # Sort by offense score descending (worst first)
        offenders.sort(key=lambda x: x["offense_score"], reverse=True)
        return offenders

    def _generate_substitution_plan(self, results: list, offenders: list,
                                     cumulative: dict, user_profile: dict,
                                     locked_indices: list) -> dict:
        """
        Generate a minimal substitution plan.
        Goal: reduce cumulative risk below threshold by replacing the fewest products.
        """
        target_risk = 0.25  # Target: bring cumulative risk below this
        if user_profile.get("is_pregnant") or user_profile.get("is_child"):
            target_risk = 0.15  # Stricter for vulnerable users

        current_risk = cumulative["cumulative_risk"]

        if current_risk <= target_risk:
            return {
                "action_needed": False,
                "message": "Votre routine est sure — aucune substitution necessaire.",
                "current_risk": current_risk,
                "target_risk": target_risk,
                "substitutions": [],
            }

        # Greedily remove worst offenders until risk is acceptable
        substitutions = []
        remaining_edcs = list(cumulative.get("total_edc_count", 0).__class__.__mro__)  # placeholder
        simulated_risk = current_risk

        for offender in offenders:
            if offender["is_locked"]:
                continue
            if simulated_risk <= target_risk:
                break

            # Estimate risk reduction from removing this product's EDCs
            risk_contribution = offender["offense_score"] / max(
                sum(o["offense_score"] for o in offenders if not o["is_locked"]), 1
            ) * current_risk

            simulated_risk -= risk_contribution

            # Find alternatives for this product
            product = results[offender["index"]]["product"]
            alternatives = self.engine.find_alternatives(
                product, self.products_db, user_profile, top_k=3
            )

            # Why THIS product and not another?
            justification = self._justify_substitution(offender, offenders, locked_indices)

            substitutions.append({
                "product_index": offender["index"],
                "product_name": offender["name"],
                "product_brand": offender["brand"],
                "edcs_removed": offender["edcs"],
                "risk_contribution": round(risk_contribution, 3),
                "alternatives": alternatives[:3],
                "justification": justification,
            })

        # Final risk after substitutions
        final_risk = max(0, simulated_risk)

        return {
            "action_needed": True,
            "message": (
                f"Nous recommandons de remplacer {len(substitutions)} produit(s) "
                f"pour reduire le risque cumule de {current_risk:.0%} a {final_risk:.0%}."
            ),
            "current_risk": round(current_risk, 3),
            "target_risk": target_risk,
            "final_risk": round(final_risk, 3),
            "products_to_keep": [r["name"] for r in results
                                if r["index"] not in [s["product_index"] for s in substitutions]],
            "substitutions": substitutions,
        }

    def _justify_substitution(self, target: dict, all_offenders: list,
                               locked_indices: list) -> str:
        """
        Explain WHY we chose to substitute THIS product and not another.
        This is the key feature the supervisor requested.
        """
        reasons = []

        # Reason 1: Highest offense score
        unlocked_offenders = [o for o in all_offenders if not o["is_locked"]]
        if unlocked_offenders and target["index"] == unlocked_offenders[0]["index"]:
            reasons.append(
                f"Ce produit a le score de risque le plus eleve de votre routine "
                f"({target['offense_score']} points)"
            )

        # Reason 2: Has unique EDCs
        if target["unique_edcs"] > 0:
            reasons.append(
                f"Il contient {target['unique_edcs']} EDC(s) unique(s) "
                f"qu'aucun autre produit de votre routine ne contient"
            )

        # Reason 3: Severity
        high_sev = [e for e in target["edcs"] if e["severity"] in ("high", "critical")]
        if high_sev:
            names = ", ".join(e["name"] for e in high_sev)
            reasons.append(f"Il contient des EDCs de haute severite : {names}")

        # Reason 4: Other products are locked
        locked_offenders = [o for o in all_offenders if o["is_locked"] and o["edc_count"] > 0]
        if locked_offenders:
            locked_names = ", ".join(o["name"] for o in locked_offenders)
            reasons.append(
                f"Les produits {locked_names} sont verrouilles par vos preferences "
                f"— nous ne pouvons pas les remplacer"
            )

        # Reason 5: Easier to replace
        if target["individual_action"] in ("SUBSTITUTE", "ELIMINATE"):
            reasons.append(
                f"L'analyse individuelle recommande deja de {target['individual_action'].lower()} "
                f"ce produit"
            )

        if not reasons:
            reasons.append("Ce produit contribue le plus au risque cumule de votre routine")

        return " | ".join(reasons)

    def _generate_summary(self, results: list, cumulative: dict,
                          plan: dict, locked_indices: list) -> dict:
        """Generate a human-readable summary of the routine analysis."""

        total = len(results)
        safe = sum(1 for r in results if r["action"] == "KEEP")
        at_risk = total - safe

        if cumulative["cumulative_risk"] < 0.15:
            verdict = "SAFE"
            verdict_text = (
                f"Votre routine de {total} produits est sure. "
                f"Aucun risque cumule significatif detecte."
            )
        elif cumulative["cumulative_risk"] < 0.30:
            verdict = "LOW_RISK"
            verdict_text = (
                f"Risque cumule faible ({cumulative['cumulative_risk']:.0%}). "
                f"{at_risk} produit(s) contiennent des EDCs mais l'exposition reste acceptable."
            )
        elif plan.get("action_needed"):
            n_subs = len(plan.get("substitutions", []))
            verdict = "NEEDS_ACTION"
            verdict_text = (
                f"Risque cumule {cumulative['risk_level']} ({cumulative['cumulative_risk']:.0%}). "
                f"En remplacant seulement {n_subs} produit(s), "
                f"votre routine redevient sure ({plan.get('final_risk', 0):.0%})."
            )
        else:
            verdict = "NEEDS_ACTION"
            verdict_text = (
                f"Risque cumule eleve ({cumulative['cumulative_risk']:.0%}). "
                f"Consultez les recommandations de substitution ci-dessous."
            )

        return {
            "verdict": verdict,
            "verdict_text": verdict_text,
            "stats": {
                "total_products": total,
                "safe_products": safe,
                "at_risk_products": at_risk,
                "locked_products": len(locked_indices),
                "edcs_total": cumulative["total_edc_count"],
                "edcs_unique": cumulative["unique_edc_count"],
                "mechanisms": cumulative["mechanism_diversity"],
            },
        }
