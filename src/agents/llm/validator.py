"""
Legal Validator — RGPD + Tunisian Data Protection + Medical Disclaimers.
Ensures all outputs comply with legal and ethical requirements.
"""

import re
from typing import Optional

from src.utils.logger import get_logger

logger = get_logger("legal_validator")


# Prohibited medical claims
PROHIBITED_CLAIMS = [
    r"(?i)ce produit (cause|provoque|entraîne) (le |un |des )?(cancer|diabète|infertilité)",
    r"(?i)vous (avez|souffrez|êtes atteint)",
    r"(?i)(diagnostic|diagnostiquer|traitement|traiter|guérir|soigner)",
    r"(?i)ce produit est (dangereux|mortel|toxique) pour (votre|la) santé",
    r"(?i)(arrêtez|cessez) immédiatement (votre |tout )?traitement",
    r"(?i)ne (consultez|voyez) pas (votre |un )?médecin",
]

# Required disclaimers by context
DISCLAIMERS = {
    "default": (
        "⚕️ **Avertissement** : Cette analyse est fournie à titre informatif uniquement "
        "et ne constitue pas un avis médical. Consultez un professionnel de santé pour "
        "toute question relative à votre santé. Les données sont basées sur les bases "
        "réglementaires ECHA, EPA et EFSA."
    ),
    "pregnant": (
        "🤰 **Avertissement grossesse** : Les femmes enceintes sont particulièrement "
        "sensibles aux perturbateurs endocriniens. Cette analyse est indicative — "
        "consultez impérativement votre gynécologue ou sage-femme pour tout changement "
        "de produits pendant la grossesse."
    ),
    "child": (
        "👶 **Avertissement pédiatrique** : Les enfants sont plus vulnérables aux "
        "perturbateurs endocriniens en raison de leur développement hormonal. "
        "Consultez votre pédiatre avant de modifier les produits utilisés."
    ),
    "critical_edc": (
        "🚨 **Alerte critique** : Ce produit contient des substances classées comme "
        "perturbateurs endocriniens par les agences réglementaires européennes (ECHA). "
        "Il est fortement recommandé de cesser l'utilisation et de consulter un "
        "professionnel de santé."
    ),
}

# RGPD compliance messages
RGPD_NOTICE = (
    "🔒 **Protection des données** : Vos données de profil sont traitées localement "
    "et ne sont jamais transmises à des tiers. Conformément au RGPD (Règlement UE 2016/679) "
    "et à la Loi organique tunisienne n°2004-63 relative à la protection des données "
    "à caractère personnel, vous pouvez à tout moment demander la suppression de vos données."
)


class LegalValidator:
    """
    Validates LLM outputs for legal and ethical compliance.
    Adds appropriate disclaimers based on context.
    """

    @staticmethod
    def validate_response(text: str) -> tuple[bool, list[str]]:
        """
        Validate LLM response for prohibited medical claims.

        Returns:
            (is_valid, list_of_issues)
        """
        issues = []

        for pattern in PROHIBITED_CLAIMS:
            matches = re.findall(pattern, text)
            if matches:
                issues.append(f"Claim médical prohibé détecté : '{matches[0]}'")

        is_valid = len(issues) == 0
        return is_valid, issues

    @staticmethod
    def sanitize_response(text: str) -> str:
        """
        Sanitize LLM response by replacing prohibited claims
        with softer alternatives.
        """
        # Replace absolute claims with conditional language
        replacements = [
            (r"(?i)ce produit cause", "ce produit pourrait contribuer à"),
            (r"(?i)ce produit provoque", "ce produit est suspecté de contribuer à"),
            (r"(?i)vous avez", "vous pourriez avoir"),
            (r"(?i)vous souffrez", "vous pourriez présenter des symptômes de"),
            (r"(?i)est dangereux pour votre santé",
             "présente des risques potentiels selon les agences réglementaires"),
            (r"(?i)est mortel", "est classé comme substance préoccupante"),
            (r"(?i)arrêtez immédiatement votre traitement",
             "consultez votre médecin concernant votre traitement"),
        ]

        sanitized = text
        for pattern, replacement in replacements:
            sanitized = re.sub(pattern, replacement, sanitized)

        return sanitized

    @staticmethod
    def add_disclaimers(text: str, user_profile: dict = None,
                       has_critical_edc: bool = False) -> str:
        """Add appropriate legal disclaimers to the response."""
        disclaimers = []

        # Always add default disclaimer
        disclaimers.append(DISCLAIMERS["default"])

        # Context-specific disclaimers
        if user_profile:
            if user_profile.get("is_pregnant"):
                disclaimers.append(DISCLAIMERS["pregnant"])
            if user_profile.get("is_child"):
                disclaimers.append(DISCLAIMERS["child"])

        if has_critical_edc:
            disclaimers.append(DISCLAIMERS["critical_edc"])

        # Combine
        disclaimer_text = "\n\n---\n\n".join(disclaimers)
        return f"{text}\n\n---\n\n{disclaimer_text}"

    @staticmethod
    def get_rgpd_notice() -> str:
        """Get RGPD/data protection notice."""
        return RGPD_NOTICE

    @staticmethod
    def validate_and_fix(text: str, user_profile: dict = None,
                        has_critical_edc: bool = False) -> str:
        """
        Full validation pipeline: validate → sanitize → add disclaimers.
        """
        # Step 1: Validate
        is_valid, issues = LegalValidator.validate_response(text)

        # Step 2: Sanitize if needed
        if not is_valid:
            logger.warning(f"Sanitizing response: {len(issues)} issues found")
            text = LegalValidator.sanitize_response(text)

        # Step 3: Add disclaimers
        text = LegalValidator.add_disclaimers(text, user_profile, has_critical_edc)

        return text
