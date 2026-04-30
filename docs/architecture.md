# Architecture Technique — Axe 3

## Flux de données

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                               │
│  PubChem REST ──→ edc_scraper.py ──→ data/edc_database.json     │
│  OpenBeautyFacts → product_scraper.py → data/products.json      │
│  DuckDuckGo ────→ tunisia_scraper.py → disponibilité + prix TND │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    INTELLIGENCE LAYER                            │
│                                                                  │
│  ┌──────────────────┐ ┌──────────────────┐ ┌─────────────────┐  │
│  │ Agent 5 — RL     │ │ Substitution     │ │ Agent 6 — LLM   │  │
│  │ • Gym Env 21D    │ │ Engine           │ │ • Groq/Llama3.3 │  │
│  │ • 3× DQN        │ │ • 9D scoring     │ │ • CoT prompts   │  │
│  │ • Safety override│ │ • Cross-toxicity │ │ • Legal valid.   │  │
│  │ • 87.4% accuracy │ │ • Tunisia avail. │ │ • SHAP-like     │  │
│  └──────────────────┘ └──────────────────┘ └─────────────────┘  │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                   INTEGRATION LAYER                              │
│  MCP Server (8 tools JSON-RPC 2.0)  │  FastAPI (7 endpoints)   │
│  → Intégration Axe 1 & Axe 2        │  → Pydantic + Swagger    │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                   PRESENTATION LAYER                             │
│  Dashboard Streamlit (5 pages)  │  API Swagger (/docs)          │
│  • Analyse produit              │  • POST /predict               │
│  • Explorer EDC                 │  • POST /explain               │
│  • Métriques RL                 │  • POST /alternatives          │
│  • Chat Agent 6                 │  • GET /health, /metrics       │
└─────────────────────────────────────────────────────────────────┘
```

## Environnement RL — Espace d'état (21 dimensions)

| Dimension | Description | Range |
|-----------|-------------|-------|
| 0 | Nombre EDCs normalisé | [0, 1] |
| 1 | Score de risque moyen | [0, 1] |
| 2 | Sévérité max | [0, 1] |
| 3 | Nombre d'ingrédients | [0, 1] |
| 4 | Présence de parfum | {0, 1} |
| 5 | Groupe d'âge | [0, 1] |
| 6 | Enceinte | {0, 1} |
| 7 | Enfant | {0, 1} |
| 8 | Sensibilité | [0, 1] |
| 9 | Nombre d'allergies | [0, 1] |
| 10-13 | Scores mécanismes biologiques | [0, 1] |
| 14 | Charge cumulative | [0, 1] |
| 15-18 | Scores de l'alternative | [0, 1] |
| 19-20 | Contexte temporel | [0, 1] |

## Reward Function Design

```
Risk [0.00, 0.20) → KEEP  (reward 1.0)
Risk [0.20, 0.40) → REDUCE (reward 1.0)
Risk [0.40, 0.55) → REDUCE/SUBSTITUTE transition
Risk [0.55, 0.75) → SUBSTITUTE (reward 1.0)
Risk [0.75, 1.00] → ELIMINATE (reward 1.0)

Vulnerable users: shift +1 action level
Critical EDCs: force ELIMINATE
```

## Substitution Engine — 9 Dimensions

| Dimension | Poids | Description |
|-----------|-------|-------------|
| edc_free | 0.25 | Absence d'EDCs dans l'alternative |
| category_match | 0.10 | Même catégorie de produit |
| brand_trust | 0.10 | Marque de confiance connue |
| price_ratio | 0.10 | Ratio de prix acceptable |
| tunisia_available | 0.15 | Disponible en Tunisie |
| eco_score | 0.05 | Score environnemental |
| label_safety | 0.05 | Labels bio/organic |
| cross_toxicity | 0.10 | Pas d'interactions dangereuses |
| ingredient_quality | 0.10 | Qualité globale des ingrédients |
