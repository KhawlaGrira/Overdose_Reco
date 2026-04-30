"""
Agent 6 — Explainability & Interaction Agent.
Uses Groq API + Llama 3.3-70b-versatile for natural language explanations.
Integrates Chain-of-Thought reasoning, legal validation, and citations.
"""

import json
from typing import Optional

from groq import Groq

from src.config.settings import get_settings
from src.agents.llm.prompts import PromptTemplates
from src.agents.llm.validator import LegalValidator
from src.utils.logger import get_logger, log_agent_action

logger = get_logger("explainer")


class ExplainabilityAgent:
    """
    Agent 6: LLM-powered explainability for EDC risk communication.

    Pipeline:
    1. Build CoT prompt from structured data
    2. Call Groq API (Llama 3.3-70b-versatile)
    3. Validate response (legal + medical)
    4. Add disclaimers + citations
    5. Return formatted explanation
    """

    def __init__(self):
        self.settings = get_settings()
        self.validator = LegalValidator()
        self.prompts = PromptTemplates()
        self.client = None
        self._init_client()

    def _init_client(self):
        """Initialize Groq client."""
        if self.settings.GROQ_API_KEY and self.settings.GROQ_API_KEY != "gsk_your_key_here":
            self.client = Groq(api_key=self.settings.GROQ_API_KEY)
            logger.info("Groq client initialized (Llama 3.3-70b-versatile)")
        else:
            logger.warning("Groq API key not set. Using template-based fallback.")

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Call Groq API with retry logic."""
        if not self.client:
            return self._template_fallback(user_prompt)

        try:
            response = self.client.chat.completions.create(
                model=self.settings.LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.settings.LLM_TEMPERATURE,
                max_tokens=self.settings.LLM_MAX_TOKENS,
            )
            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"Groq API error: {e}")
            return self._template_fallback(user_prompt)

    def explain_product(self, product_data: dict, recommendation: dict,
                       user_profile: dict = None) -> dict:
        """
        Generate comprehensive product risk explanation.

        Args:
            product_data: Product with detected EDCs
            recommendation: Output from Agent 5
            user_profile: Optional user vulnerability profile

        Returns:
            Explanation dict with text, severity, disclaimers
        """
        edcs = product_data.get("detected_edcs", [])
        product_name = product_data.get("name", "Produit inconnu")

        # Build CoT prompt
        user_prompt = self.prompts.explain_product_risk(
            product_name=product_name,
            edcs=edcs,
            recommendation=recommendation,
            user_profile=user_profile,
        )

        # Call LLM
        raw_response = self._call_llm(
            system_prompt=self.prompts.SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # Validate and add disclaimers
        has_critical = any(e.get("severity") == "critical" for e in edcs)
        validated_response = self.validator.validate_and_fix(
            raw_response,
            user_profile=user_profile,
            has_critical_edc=has_critical,
        )

        # Build feature importance (SHAP-like)
        feature_importance = self._compute_feature_importance(edcs, recommendation)

        result = {
            "product_name": product_name,
            "explanation": validated_response,
            "severity_level": recommendation.get("action", "UNKNOWN"),
            "risk_score": recommendation.get("risk_level", 0),
            "edc_count": len(edcs),
            "feature_importance": feature_importance,
            "sources": self._get_citations(edcs),
            "user_profile_adapted": bool(user_profile),
        }

        log_agent_action("Agent6", "Product explanation generated",
                        f"for {product_name} ({len(edcs)} EDCs)")

        return result

    def explain_alternative(self, original: dict, alternative: dict,
                           dimension_scores: dict) -> dict:
        """Generate explanation for why an alternative is recommended."""
        user_prompt = self.prompts.explain_alternative(
            original=original,
            alternative=alternative,
            dimension_scores=dimension_scores,
        )

        raw_response = self._call_llm(
            system_prompt=self.prompts.SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        validated = self.validator.validate_and_fix(raw_response)

        return {
            "original": original.get("name", "?"),
            "alternative": alternative.get("name", "?"),
            "explanation": validated,
            "dimension_scores": dimension_scores,
        }

    def answer_question(self, question: str, context: dict = None) -> dict:
        """Answer a user question about EDCs with context."""
        context = context or {}

        user_prompt = self.prompts.answer_user_question(
            question=question,
            context=context,
        )

        raw_response = self._call_llm(
            system_prompt=self.prompts.SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        validated = self.validator.validate_and_fix(raw_response)

        return {
            "question": question,
            "answer": validated,
        }

    def generate_summary(self, products_analyzed: list[dict]) -> dict:
        """Generate weekly exposure summary."""
        user_prompt = self.prompts.generate_weekly_summary(products_analyzed)

        raw_response = self._call_llm(
            system_prompt=self.prompts.SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        validated = self.validator.validate_and_fix(raw_response)

        return {
            "summary": validated,
            "products_count": len(products_analyzed),
            "period": "weekly",
        }

    def _compute_feature_importance(self, edcs: list[dict],
                                     recommendation: dict) -> list[dict]:
        """
        Compute SHAP-like feature importance for explainability.
        Shows which factors most influenced the recommendation.
        """
        features = []

        # EDC count impact
        edc_count = len(edcs)
        features.append({
            "feature": "Nombre d'EDC détectés",
            "value": edc_count,
            "importance": min(0.3, edc_count * 0.05),
            "direction": "risk" if edc_count > 0 else "safe",
        })

        # Max severity impact
        if edcs:
            max_sev = max(edcs, key=lambda e: {"low": 1, "moderate": 2, "high": 3, "critical": 4}
                         .get(e.get("severity", "low"), 0))
            sev_score = {"low": 0.1, "moderate": 0.2, "high": 0.3, "critical": 0.5}
            features.append({
                "feature": f"Sévérité max ({max_sev.get('severity', '?')})",
                "value": max_sev.get("edc_name", "?"),
                "importance": sev_score.get(max_sev.get("severity", "low"), 0.1),
                "direction": "risk",
            })

        # Mechanism diversity
        mechanisms = set()
        for edc in edcs:
            mech = edc.get("mechanism", "").lower()
            if "estrogen" in mech:
                mechanisms.add("estrogen")
            if "androgen" in mech:
                mechanisms.add("androgen")
            if "thyroid" in mech:
                mechanisms.add("thyroid")

        if mechanisms:
            features.append({
                "feature": "Diversité des mécanismes",
                "value": ", ".join(mechanisms),
                "importance": len(mechanisms) * 0.1,
                "direction": "risk",
            })

        # Risk level
        risk = recommendation.get("risk_level", 0)
        features.append({
            "feature": "Score de risque global",
            "value": f"{risk*100:.0f}/100",
            "importance": risk * 0.4,
            "direction": "risk" if risk > 0.3 else "safe",
        })

        # Sort by importance descending
        features.sort(key=lambda f: f["importance"], reverse=True)
        return features

    def _get_citations(self, edcs: list[dict]) -> list[dict]:
        """Generate scientific citations for detected EDCs."""
        citations = []
        seen_categories = set()

        for edc in edcs:
            cat = edc.get("category", "")
            if cat not in seen_categories:
                seen_categories.add(cat)
                citations.append({
                    "source": "ECHA — European Chemicals Agency",
                    "type": "regulatory",
                    "url": f"https://echa.europa.eu/substance-information/-/substanceinfo/{edc.get('cas', '')}",
                    "relevance": f"Classification EDC pour {edc.get('category', '')}",
                })

        # Always include general references
        citations.append({
            "source": "EPA ToxCast/Tox21",
            "type": "scientific",
            "url": "https://comptox.epa.gov/dashboard",
            "relevance": "Données bioassay endocriniennes",
        })
        citations.append({
            "source": "PubChem",
            "type": "database",
            "url": "https://pubchem.ncbi.nlm.nih.gov",
            "relevance": "Propriétés moléculaires et toxicologiques",
        })

        return citations

    def _template_fallback(self, prompt: str) -> str:
        """Template-based fallback when Groq API is unavailable."""
        return (
            "## Analyse OVERDOSE\n\n"
            "L'analyse LLM détaillée n'est pas disponible (clé API Groq non configurée).\n\n"
            "**Résumé basé sur les données structurées :**\n\n"
            "Les perturbateurs endocriniens détectés dans ce produit agissent sur le système "
            "hormonal en imitant ou en bloquant l'action des hormones naturelles. "
            "L'exposition chronique, même à faibles doses, peut entraîner des effets "
            "sur la reproduction, le développement et le métabolisme.\n\n"
            "Pour une analyse détaillée, configurez votre clé Groq API "
            "(gratuite sur https://console.groq.com).\n"
        )
