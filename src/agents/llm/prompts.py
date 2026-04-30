"""
Prompt Templates for Agent 6 (Explainability & Interaction).
Uses Chain-of-Thought (CoT) reasoning with domain-specific few-shot examples.
Designed for Llama 3.3-70b-versatile via Groq API.
"""


class PromptTemplates:
    """Domain-specific prompt templates for EDC explainability."""

    SYSTEM_PROMPT = """Tu es OVERDOSE AI, un assistant expert en perturbateurs endocriniens (EDC) 
et en sécurité des produits cosmétiques et alimentaires. Tu es développé par l'équipe PIXEL MIND 
dans le cadre d'un projet Advanced AI à ESPRIT (Tunisie).

RÈGLES STRICTES :
1. Tu ne donnes JAMAIS de diagnostic médical. Tu informes et recommandes de consulter un professionnel.
2. Tu cites TOUJOURS tes sources (ECHA, EPA, PubChem, EFSA, OMS).
3. Tu utilises un langage clair et accessible, pas de jargon sans explication.
4. Tu adaptes ton niveau de détail au profil utilisateur (expert, grand public, enceinte, parent).
5. Tu mentionnes TOUJOURS les limitations de tes analyses.
6. Tu réponds en français par défaut sauf si l'utilisateur utilise une autre langue.

FORMAT DE RÉPONSE : Utilise des sections claires avec des émojis pour la lisibilité."""

    @staticmethod
    def explain_product_risk(product_name: str, edcs: list[dict],
                              recommendation: dict, user_profile: dict = None) -> str:
        """Generate CoT prompt for explaining product risk."""
        user_context = ""
        if user_profile:
            if user_profile.get("is_pregnant"):
                user_context = "\n⚠️ CONTEXTE : L'utilisateur est une FEMME ENCEINTE. Adapte tes explications en conséquence."
            elif user_profile.get("is_child"):
                user_context = "\n⚠️ CONTEXTE : Le produit est destiné à un ENFANT. Sois particulièrement prudent."

        edc_details = ""
        for edc in edcs:
            edc_details += f"""
- **{edc.get('edc_name', edc.get('name', 'Inconnu'))}** (CAS: {edc.get('cas', 'N/A')})
  - Catégorie : {edc.get('category', 'N/A')}
  - Mécanisme : {edc.get('mechanism', 'N/A')}
  - Sévérité : {edc.get('severity', 'N/A')}
  - Score de risque : {edc.get('risk_score', 'N/A')}/100"""

        action = recommendation.get("action", "UNKNOWN")
        risk = recommendation.get("risk_level", 0) * 100

        return f"""Analyse le produit suivant et explique les risques en suivant cette chaîne de raisonnement :
{user_context}

## PRODUIT : {product_name}

## EDC DÉTECTÉS :
{edc_details}

## RECOMMANDATION DU SYSTÈME : {action} (Risque : {risk:.0f}/100)

## CHAÎNE DE RAISONNEMENT (suis ces étapes) :

### Étape 1 — Identification des risques
Pour chaque EDC détecté, explique :
- Ce que c'est en langage simple
- Comment il agit sur le système endocrinien
- Quels organes/systèmes sont affectés

### Étape 2 — Évaluation du risque cumulatif
- Analyse l'interaction entre les EDC trouvés (effet cocktail)
- Évalue l'exposition cumulée si le produit est utilisé quotidiennement
- Compare avec les seuils réglementaires (ECHA, EFSA)

### Étape 3 — Explication de la recommandation
- Justifie pourquoi le système recommande : {action}
- Cite les sources scientifiques pertinentes
- Donne des recommandations concrètes et actionnables

### Étape 4 — Conseils pratiques
- Que faire maintenant ?
- Quels ingrédients éviter à l'avenir ?
- Comment lire les étiquettes pour identifier ces substances ?

⚠️ RAPPEL : Termine TOUJOURS par un disclaimer médical approprié."""

    @staticmethod
    def explain_alternative(original: dict, alternative: dict,
                           dimension_scores: dict) -> str:
        """Generate prompt for explaining why an alternative is recommended."""
        return f"""Explique pourquoi cette alternative est recommandée :

## PRODUIT ORIGINAL : {original.get('name', 'Inconnu')} ({original.get('brand', '')})
- EDC détectés : {len(original.get('detected_edcs', []))}
- Risque : élevé

## ALTERNATIVE PROPOSÉE : {alternative.get('name', 'Inconnu')} ({alternative.get('brand', '')})

## SCORES DE L'ALTERNATIVE (sur 9 dimensions) :
- Sans EDC : {dimension_scores.get('edc_free', 0):.0%}
- Catégorie similaire : {dimension_scores.get('category_match', 0):.0%}
- Ingrédients compatibles : {dimension_scores.get('ingredient_similarity', 0):.0%}
- Marque de confiance : {dimension_scores.get('brand_trust', 0):.0%}
- Rapport prix : {dimension_scores.get('price_ratio', 0):.0%}
- Disponible en Tunisie : {dimension_scores.get('tunisia_available', 0):.0%}
- Éco-score : {dimension_scores.get('eco_score', 0):.0%}
- Labels sécurité : {dimension_scores.get('label_safety', 0):.0%}
- Toxicité croisée : {dimension_scores.get('cross_toxicity', 0):.0%}

Explique en langage clair :
1. Pourquoi cette alternative est plus sûre
2. Quels sont les points forts et les points faibles
3. Où la trouver en Tunisie si disponible
4. Ce à quoi l'utilisateur doit faire attention"""

    @staticmethod
    def answer_user_question(question: str, context: dict) -> str:
        """Generate prompt for answering user questions about EDCs."""
        return f"""L'utilisateur pose la question suivante sur les perturbateurs endocriniens :

QUESTION : {question}

CONTEXTE DISPONIBLE :
- Produit analysé : {context.get('product_name', 'Aucun')}
- EDC détectés : {json.dumps(context.get('edcs', []), ensure_ascii=False) if context.get('edcs') else 'Aucun'}
- Recommandation : {context.get('recommendation', 'Aucune')}

Réponds de manière :
1. Claire et accessible (pas de jargon non expliqué)
2. Scientifiquement exacte (cite tes sources)
3. Pratique (donne des conseils actionnables)
4. Prudente (mentionne les limites de tes connaissances)

Si la question sort du domaine des EDC/produits cosmétiques, indique poliment que tu es spécialisé dans ce domaine."""

    @staticmethod
    def generate_weekly_summary(products_analyzed: list[dict]) -> str:
        """Generate prompt for weekly exposure summary."""
        summary = []
        for p in products_analyzed[:10]:
            summary.append(f"- {p.get('name', '?')}: {p.get('edc_count', 0)} EDC, "
                         f"action: {p.get('action', '?')}")

        return f"""Génère un résumé hebdomadaire d'exposition aux perturbateurs endocriniens.

PRODUITS ANALYSÉS CETTE SEMAINE :
{chr(10).join(summary)}

Génère un résumé structuré incluant :
1. 📊 Statistiques clés (nombre de produits, EDC totaux, risque moyen)
2. 🔴 Points d'alerte (produits les plus risqués)
3. ✅ Points positifs (produits sûrs ou substitutions réussies)
4. 📈 Tendance d'exposition (en hausse/baisse)
5. 💡 Recommandations pour la semaine prochaine

Utilise un ton encourageant et motivant."""


# Import json for the answer_user_question method
import json
