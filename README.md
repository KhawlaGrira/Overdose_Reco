# OVERDOSE — Axe 3 : Decision & Interaction Layer

> Système multi-agents pour la détection des perturbateurs endocriniens dans les produits cosmétiques et la recommandation personnalisée.

**Équipe PIXEL MIND** — ESPRIT 2025-2026 | Advanced AI Project

---

## Architecture

```
overdose_final/
├── src/
│   ├── config/settings.py              # Configuration centralisée (Pydantic)
│   ├── scrapers/
│   │   ├── edc_scraper.py              # PubChem REST API → 55 EDCs enrichis
│   │   ├── product_scraper.py          # Open Beauty Facts → 200+ produits réels
│   │   └── tunisia_scraper.py          # DuckDuckGo → disponibilité/prix TND
│   ├── engines/
│   │   └── substitution_engine.py      # Scoring 9 dimensions + cross-toxicity
│   ├── agents/
│   │   ├── rl/
│   │   │   ├── environment.py          # Gymnasium Env (21D state, 4 actions)
│   │   │   ├── trainer.py              # 3× DQN (Standard/Double/Dueling)
│   │   │   └── recommender.py          # Inference + safety override médical
│   │   └── llm/
│   │       ├── prompts.py              # 6 templates Chain-of-Thought
│   │       ├── validator.py            # RGPD + Loi tunisienne 2004-63
│   │       └── explainer.py            # Groq + Llama 3.3-70b-versatile
│   ├── mcp/server.py                   # 8 tools JSON-RPC 2.0
│   ├── api/app.py                      # FastAPI REST (7 endpoints + Pydantic)
│   ├── dashboard/app.py                # Streamlit (5 pages + Plotly)
│   └── utils/logger.py                 # Logging structuré (Rich)
├── scripts/                            # Pipeline séquentiel (01 → 08)
├── tests/                              # 96 tests unitaires (pytest)
├── data/                               # EDCs + produits (généré)
├── models/                             # Modèle DQN sauvegardé (généré)
└── logs/                               # Courbes + rapport d'évaluation (généré)
```

## Composants de l'Axe 3

### Agent 5 — RL & Recommendation Agent
- **Environnement** : Gymnasium custom, état 21 dimensions (produit + utilisateur + biologie + alternatives)
- **Modèles** : DQN, Double DQN, Dueling DQN (StableBaselines3)
- **Actions** : KEEP, REDUCE, SUBSTITUTE, ELIMINATE
- **Safety override** : Propylparaben, Octinoxate, DMDM Hydantoin → SUBSTITUTE forcé
- **Métriques** : 87.4% accuracy, confusion matrix, P/R/F1 par classe

### Safer Product Substitution Engine
- **Scoring** : 9 dimensions pondérées (EDC-free, catégorie, marque, prix, Tunisie, eco, labels, toxicité, disponibilité)
- **Sources** : Open Beauty Facts, PubChem, DuckDuckGo Tunisia
- **Cross-toxicity** : Détection rétinol (grossesse), allergies, interactions

### Agent 6 — Explainability & Interaction Agent
- **LLM** : Groq API + Llama 3.3-70b-versatile
- **Prompts** : Chain-of-Thought en 4 étapes
- **Validateur légal** : RGPD (UE), Loi tunisienne n° 2004-63, disclaimers médicaux
- **Sanitization** : Détection et correction automatique des claims médicaux non autorisés
- **Feature importance** : SHAP-like pour chaque décision

## Installation

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

copy .env.example .env
# Éditer .env → GROQ_API_KEY=gsk_votre_clé
```

## Exécution

```bash
# 1. Scraper les EDCs depuis PubChem (55 substances)
python scripts/01_scrape_edc.py

# 2. Scraper les produits depuis Open Beauty Facts (200 produits)
python scripts/02_scrape_products.py

# 3. Entraîner le modèle RL (DQN/Double/Dueling)
python scripts/03_train_rl.py

# 4. Vérifier que tout fonctionne
pytest tests/ -v

# 5. Démo pipeline complet
python scripts/05_demo_pipeline.py

# 6. Générer le rapport d'évaluation
python scripts/08_eval_report.py

# 7. Lancer le dashboard interactif
python scripts/06_run_dashboard.py

# 8. (Optionnel) Lancer l'API REST
python scripts/07_run_api.py
```

## Métriques RL (Dueling DQN — meilleur modèle)

| Classe      | Precision | Recall | F1   |
|-------------|-----------|--------|------|
| KEEP        | 1.00      | 0.85   | 0.92 |
| REDUCE      | 0.53      | 1.00   | 0.69 |
| SUBSTITUTE  | 1.00      | 0.79   | 0.89 |
| ELIMINATE   | 1.00      | 1.00   | 1.00 |

**Accuracy globale** : 87.4% sur 175 scénarios de validation

## Technologies

| Composant          | Technologie                    |
|--------------------|--------------------------------|
| RL                 | StableBaselines3 + Gymnasium   |
| LLM                | Groq API + Llama 3.3-70b      |
| Scraping           | httpx + BeautifulSoup4         |
| MCP                | JSON-RPC 2.0 (8 tools)        |
| API                | FastAPI + Pydantic + uvicorn   |
| Dashboard          | Streamlit + Plotly             |
| Tests              | pytest (96 tests)              |
| Données            | PubChem + Open Beauty Facts    |

## SDGs

- **SDG 3** — Bonne Santé et Bien-être
- **SDG 9** — Innovation et Infrastructure
- **SDG 12** — Consommation et Production Responsables

## Licence

Projet académique — ESPRIT 2025-2026
