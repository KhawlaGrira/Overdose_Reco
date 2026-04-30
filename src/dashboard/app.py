"""
OVERDOSE — Axe 3 : Decision & Interaction Layer
Professional demo interface for soutenance.
"""

import os
os.environ["STREAMLIT_WATCHER_TYPE"] = "none"

import json
import time
import sys
from pathlib import Path

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.settings import get_settings
from src.scrapers.product_scraper import ProductScraper
from src.engines.substitution_engine import SubstitutionEngine
from src.agents.rl.recommender import RecommenderAgent
from src.agents.llm.explainer import ExplainabilityAgent


# ══════════════════════════════════════════════
# Cached loaders (load once, reuse everywhere)
# ══════════════════════════════════════════════

@st.cache_data
def load_edc_db():
    s = get_settings()
    if s.edc_database_path.exists():
        with open(s.edc_database_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@st.cache_data
def load_products():
    s = get_settings()
    if s.products_path.exists():
        with open(s.products_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@st.cache_data
def load_model_meta():
    s = get_settings()
    p = Path(str(s.model_path) + "_meta.json")
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_resource
def get_recommender():
    try:
        return RecommenderAgent()
    except:
        return None

@st.cache_resource
def get_explainer():
    try:
        return ExplainabilityAgent()
    except:
        return None


# ══════════════════════════════════════════════
# Main App
# ══════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="OVERDOSE — PIXEL MIND",
        page_icon="🧬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom CSS for professional look
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { color: white; margin: 0; font-size: 2.2rem; }
    .main-header p { color: #a0a0c0; margin: 0.5rem 0 0; }
    .metric-card {
        background: var(--background-color, #f8f9fa);
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-card h2 { margin: 0; font-size: 2rem; }
    .metric-card p { margin: 0.3rem 0 0; color: #666; font-size: 0.85rem; }
    .action-keep { background: #e8f5e9; border-left: 5px solid #4CAF50; padding: 1rem; border-radius: 8px; }
    .action-reduce { background: #fff3e0; border-left: 5px solid #FF9800; padding: 1rem; border-radius: 8px; }
    .action-substitute { background: #fce4ec; border-left: 5px solid #f44336; padding: 1rem; border-radius: 8px; }
    .action-eliminate { background: #ffcdd2; border-left: 5px solid #b71c1c; padding: 1rem; border-radius: 8px; }
    .edc-card {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
    }
    .safety-banner {
        background: #fff3e0;
        border: 2px solid #FF9800;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .alt-card {
        border: 1px solid #c8e6c9;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        background: #f1f8e9;
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Header ──
    st.markdown("""
    <div class="main-header">
        <h1>🧬 OVERDOSE — Decision & Interaction Layer</h1>
        <p>Système multi-agents pour la détection des perturbateurs endocriniens | Équipe PIXEL MIND — ESPRIT 2025-2026</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar: User Profile ──
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/user-shield.png", width=60)
        st.header("Profil Utilisateur")
        st.caption("Adapte les recommandations à votre situation")

        is_pregnant = st.toggle("🤰 Femme enceinte", False)
        is_child = st.toggle("👶 Enfant (< 12 ans)", False)
        sensitivity = st.slider("Sensibilité cutanée", 0.0, 1.0, 0.3, 0.1)
        allergies = st.multiselect("Allergies connues",
            ["Parfum", "Nickel", "Latex", "Parabènes", "Lanoline", "Colophane"])

        user_profile = {
            "is_pregnant": is_pregnant,
            "is_child": is_child,
            "sensitivity_level": sensitivity,
            "allergies": allergies,
            "allergy_count": len(allergies),
        }

        # Show profile badge
        if is_pregnant:
            st.warning("🤰 Mode grossesse activé — critères renforcés")
        elif is_child:
            st.warning("👶 Mode enfant activé — critères renforcés")

        st.divider()
        st.caption("Données : PubChem · Open Beauty Facts · Groq/Llama 3.3")
        st.caption("Architecture : MCP · DQN · 9D Scoring")

    # ── Navigation ──
    edc_db = load_edc_db()
    products = load_products()

    page = st.radio("Navigation", [
        "🏠 Tableau de bord",
        "🔬 Analyser un produit",
        "📊 Explorer la base EDC",
        "🧴 Ma Routine",
        "🏋️ Performance du modèle RL",
        "💬 Chat EDC (Agent 6)",
    ], horizontal=True, label_visibility="collapsed")

    st.markdown("---")

    if page == "🏠 Tableau de bord":
        render_home(edc_db, products)
    elif page == "🔬 Analyser un produit":
        render_analyze(edc_db, products, user_profile)
    elif page == "🧴 Ma Routine":
        render_routine(edc_db, products, user_profile)
    elif page == "📊 Explorer la base EDC":
        render_edc_explorer(edc_db)
    elif page == "🏋️ Performance du modèle RL":
        render_rl_performance()
    elif page == "💬 Chat EDC (Agent 6)":
        render_chat(edc_db, user_profile)


# ══════════════════════════════════════════════
# Page 1: Dashboard Home
# ══════════════════════════════════════════════

def render_home(edc_db, products):
    st.subheader("Vue d'ensemble du système")

    # Key metrics
    products_with_edc = sum(1 for p in products if p.get("detected_edcs"))
    meta = load_model_meta()
    acc = meta.get("safety_sensitivity", {}).get("accuracy", 0)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("EDCs dans la base", len(edc_db))
    c2.metric("Produits analysés", len(products))
    c3.metric("Produits avec EDC", products_with_edc)
    c4.metric("Accuracy RL", f"{acc*100:.1f}%")
    c5.metric("Meilleur modèle", meta.get("best_variant", "?").upper().replace("_", " "))

    st.markdown("")

    # Two-column layout
    col1, col2 = st.columns(2)

    with col1:
        # EDC categories pie
        if edc_db:
            cats = {}
            for e in edc_db:
                c = e.get("category", "?")
                cats[c] = cats.get(c, 0) + 1
            fig = px.pie(names=list(cats.keys()), values=list(cats.values()),
                        title="Répartition des EDCs par catégorie",
                        color_discrete_sequence=px.colors.qualitative.Set3)
            fig.update_layout(height=380, margin=dict(t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Severity bar chart
        if edc_db:
            sevs = {"low": 0, "moderate": 0, "high": 0, "critical": 0}
            for e in edc_db:
                s = e.get("severity", "low")
                if s in sevs:
                    sevs[s] += 1
            fig = px.bar(x=list(sevs.keys()), y=list(sevs.values()),
                        title="Distribution par sévérité",
                        color=list(sevs.keys()),
                        color_discrete_map={"critical": "#b71c1c", "high": "#e65100",
                                            "moderate": "#f9a825", "low": "#2e7d32"})
            fig.update_layout(height=380, showlegend=False, margin=dict(t=50, b=20),
                            xaxis_title="", yaxis_title="Nombre d'EDCs")
            st.plotly_chart(fig, use_container_width=True)

    # Architecture overview
    st.subheader("Architecture de l'Axe 3")
    arch_cols = st.columns(4)
    with arch_cols[0]:
        st.markdown("""
        <div class="metric-card">
            <h2>🤖</h2>
            <p><b>Agent 5 — RL</b></p>
            <p>DQN / Double / Dueling<br>Safety override médical<br>87.4% accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    with arch_cols[1]:
        st.markdown("""
        <div class="metric-card">
            <h2>🔄</h2>
            <p><b>Substitution Engine</b></p>
            <p>Scoring 9 dimensions<br>Cross-toxicity check<br>Disponibilité Tunisie</p>
        </div>
        """, unsafe_allow_html=True)
    with arch_cols[2]:
        st.markdown("""
        <div class="metric-card">
            <h2>💬</h2>
            <p><b>Agent 6 — LLM</b></p>
            <p>Groq + Llama 3.3-70b<br>Chain-of-Thought<br>Validateur légal RGPD</p>
        </div>
        """, unsafe_allow_html=True)
    with arch_cols[3]:
        st.markdown("""
        <div class="metric-card">
            <h2>⚡</h2>
            <p><b>MCP Server</b></p>
            <p>8 tools JSON-RPC 2.0<br>Intégration Axe 1 & 2<br>FastAPI + Pydantic</p>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# Page 2: Product Analysis (CORE DEMO)
# ══════════════════════════════════════════════

def render_analyze(edc_db, products, user_profile):
    st.subheader("🔬 Analyse de produit")

    if not products:
        st.error("Aucun produit chargé. Exécutez les scripts de scraping.")
        return

    # Search + select
    col_search, col_or, col_manual = st.columns([3, 0.5, 3])

    with col_search:
        st.markdown("**Sélectionner un produit de la base**")
        search = st.text_input("Rechercher par nom ou marque", "", placeholder="ex: Nivea, Dove, Bioderma...")
        filtered = [p for p in products if search.lower() in
                    (p.get("name", "") + " " + p.get("brand", "")).lower()] if search else products

        if filtered:
            names = [f"{p.get('brand', '?')} — {p.get('name', '?')}" for p in filtered]
            idx = st.selectbox("Produit", range(len(filtered)), format_func=lambda i: names[i],
                              label_visibility="collapsed")
            selected_product = filtered[idx]
        else:
            st.warning("Aucun produit trouvé")
            selected_product = None

    with col_or:
        st.markdown("<br><br><center><b>OU</b></center>", unsafe_allow_html=True)

    with col_manual:
        st.markdown("**Saisir les ingrédients manuellement**")
        manual_name = st.text_input("Nom du produit", "", placeholder="ex: Ma crème maison")
        manual_ingredients = st.text_area("Liste INCI (séparés par des virgules)",
            "", placeholder="AQUA, GLYCERIN, METHYLPARABEN, BUTYLPARABEN...", height=100)

    # Determine which product to analyze
    use_manual = bool(manual_name and manual_ingredients)

    if use_manual:
        product = {
            "name": manual_name,
            "brand": "Manuel",
            "ingredients_text": manual_ingredients,
            "ingredients_tags": [],
            "categories": "",
            "barcode": "",
        }
        st.info(f"📝 Analyse manuelle : **{manual_name}**")
    elif selected_product:
        product = selected_product
    else:
        return

    # Product info card
    if not use_manual:
        with st.expander("📋 Détails du produit", expanded=False):
            pc1, pc2 = st.columns([3, 1])
            with pc1:
                st.markdown(f"**Nom :** {product.get('name', '?')}")
                st.markdown(f"**Marque :** {product.get('brand', '?')}")
                st.markdown(f"**Catégorie :** {product.get('categories', 'N/A')[:100]}")
                st.markdown(f"**Code-barres :** `{product.get('barcode', 'N/A')}`")
                tn = product.get("tunisia", {})
                if tn.get("available"):
                    st.success(f"🇹🇳 Disponible en Tunisie — {tn.get('price_tnd', '?')} TND ({tn.get('store', '?')})")
                ing = product.get("ingredients_text", "")
                if ing:
                    st.text_area("Ingrédients INCI", ing[:1500], height=80, disabled=True)
            with pc2:
                img = product.get("image_url", "")
                if img and img.startswith("http"):
                    try:
                        st.image(img, width=150)
                    except:
                        pass

    # ── ANALYZE BUTTON ──
    if st.button("🧬 LANCER L'ANALYSE COMPLÈTE", type="primary", use_container_width=True):
        _run_full_analysis(product, edc_db, user_profile)


def _run_full_analysis(product, edc_db, user_profile):
    """Run the complete Axe 3 pipeline and display results."""

    progress = st.progress(0, text="Initialisation...")
    t0 = time.time()

    # ── Step 1: EDC Detection ──
    progress.progress(15, text="🔍 Détection des perturbateurs endocriniens...")
    scraper = ProductScraper()
    detected = scraper.detect_edcs(product, edc_db)
    product["detected_edcs"] = detected
    time.sleep(0.3)

    # ── Step 2: RL Recommendation ──
    progress.progress(40, text="🤖 Agent 5 — Recommandation RL (Dueling DQN)...")
    recommender = get_recommender()
    rec = recommender.recommend(product, user_profile) if recommender else {"action": "UNKNOWN", "confidence": 0}
    time.sleep(0.3)

    # ── Step 3: Alternatives ──
    progress.progress(60, text="🔄 Recherche d'alternatives plus sûres...")
    products_db = load_products()
    engine = SubstitutionEngine(edc_db)
    alternatives = engine.find_alternatives(product, products_db, user_profile, top_k=5) if detected else []
    time.sleep(0.3)

    # ── Step 4: LLM Explanation ──
    progress.progress(80, text="💬 Agent 6 — Génération de l'explication (Llama 3.3)...")
    explainer = get_explainer()
    explanation = None
    if explainer and detected:
        try:
            explanation = explainer.explain_product(product, rec, user_profile)
        except:
            pass
    time.sleep(0.2)

    elapsed = time.time() - t0
    progress.progress(100, text=f"✅ Analyse terminée en {elapsed:.1f}s")
    time.sleep(0.5)
    progress.empty()

    # ═══════════════════════════════════════
    # RESULTS DISPLAY
    # ═══════════════════════════════════════

    st.markdown("---")
    st.subheader(f"Résultats pour : {product.get('name', '?')}")

    # ── Row 1: Key metrics ──
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("EDCs détectés", len(detected))
    m2.metric("Action", rec.get("action", "?"))
    m3.metric("Confiance", f"{rec.get('confidence', 0):.0%}")
    m4.metric("Temps", f"{elapsed:.1f}s")

    # ── Row 2: EDC Detection Results ──
    st.markdown("### 🔬 Étape 1 — Détection des perturbateurs endocriniens")

    if not detected:
        st.success("✅ **Aucun perturbateur endocrinien détecté** — ce produit ne contient aucun EDC connu dans notre base de 55 substances.")
    else:
        st.error(f"⚠️ **{len(detected)} perturbateur(s) endocrinien(s) détecté(s)**")

        for edc in detected:
            sev = edc.get("severity", "low")
            colors = {"critical": "#b71c1c", "high": "#e65100", "moderate": "#f9a825", "low": "#2e7d32"}
            icons = {"critical": "🔴", "high": "🟠", "moderate": "🟡", "low": "🟢"}
            st.markdown(f"""
            <div class="edc-card" style="border-left: 4px solid {colors.get(sev, '#999')}">
                <b>{icons.get(sev, '⚪')} {edc.get('edc_name', '?')}</b>
                <span style="float:right;color:{colors.get(sev)};font-weight:bold">{sev.upper()}</span><br>
                <small>CAS: {edc.get('cas', '?')} | Catégorie: {edc.get('category', '?')}</small><br>
                <small>Mécanisme: {edc.get('mechanism', '?')}</small><br>
                <small>Score de risque: <b>{edc.get('risk_score', '?')}/100</b> | Confiance détection: {edc.get('confidence', 0):.0%}</small>
            </div>
            """, unsafe_allow_html=True)

        # Risk gauge
        avg_risk = sum(e.get("risk_score", 50) for e in detected) / len(detected)
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=avg_risk,
            delta={"reference": 30, "increasing": {"color": "#b71c1c"}, "decreasing": {"color": "#2e7d32"}},
            title={"text": "Score de risque moyen", "font": {"size": 16}},
            number={"suffix": "/100"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#b71c1c" if avg_risk > 60 else "#e65100" if avg_risk > 30 else "#2e7d32"},
                "steps": [
                    {"range": [0, 30], "color": "#c8e6c9"},
                    {"range": [30, 60], "color": "#fff9c4"},
                    {"range": [60, 100], "color": "#ffcdd2"},
                ],
            },
        ))
        fig.update_layout(height=250, margin=dict(t=60, b=10, l=30, r=30))
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 3: RL Recommendation ──
    st.markdown("### 🤖 Étape 2 — Recommandation RL (Agent 5)")

    action = rec.get("action", "?")
    css_class = f"action-{action.lower()}"
    action_labels = {
        "KEEP": ("✅ GARDER", "Ce produit est sûr — vous pouvez continuer à l'utiliser."),
        "REDUCE": ("⚠️ RÉDUIRE", "Réduisez la fréquence d'utilisation de ce produit."),
        "SUBSTITUTE": ("🔄 SUBSTITUER", "Remplacez ce produit par une alternative plus sûre."),
        "ELIMINATE": ("🚫 ÉLIMINER", "Arrêtez l'utilisation de ce produit immédiatement."),
    }
    label, desc = action_labels.get(action, ("❓", ""))

    st.markdown(f"""
    <div class="{css_class}">
        <h3 style="margin:0">{label}</h3>
        <p style="margin:0.3rem 0 0">{desc}</p>
        <p style="margin:0.3rem 0 0"><b>Confiance du modèle :</b> {rec.get('confidence', 0):.0%}
        | <b>Niveau de risque :</b> {rec.get('risk_level', 0)*100:.0f}/100</p>
    </div>
    """, unsafe_allow_html=True)

    if rec.get("safety_override"):
        st.markdown(f"""
        <div class="safety-banner">
            <b>⚠️ SAFETY OVERRIDE MÉDICAL</b><br>
            {rec.get('reason', '')}
        </div>
        """, unsafe_allow_html=True)

    # Reasoning
    with st.expander("📝 Raisonnement détaillé de l'Agent 5"):
        for reason in rec.get("reasoning", []):
            st.markdown(f"  {reason}")

    # Feature importance
    if explanation and explanation.get("feature_importance"):
        st.markdown("**Feature importance (SHAP-like) :**")
        feats = explanation["feature_importance"][:6]
        feat_names = [f["feature"] for f in feats]
        feat_vals = [f["importance"] for f in feats]
        feat_colors = ["#b71c1c" if f["direction"] == "risk" else "#2e7d32" for f in feats]
        fig_fi = go.Figure(go.Bar(x=feat_vals, y=feat_names, orientation="h",
                                   marker_color=feat_colors))
        fig_fi.update_layout(height=200, margin=dict(t=10, b=10, l=10, r=10),
                            xaxis_title="Importance", yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_fi, use_container_width=True)

    # ── Row 4: Alternatives ──
    if alternatives:
        st.markdown("### 🔄 Étape 3 — Alternatives plus sûres")

        for i, alt in enumerate(alternatives[:3]):
            alt_prod = alt["product"]
            scores = alt["dimension_scores"]

            with st.container():
                ac1, ac2 = st.columns([2, 1])
                with ac1:
                    st.markdown(f"""
                    <div class="alt-card">
                        <b>#{i+1} — {alt_prod.get('brand', '?')} — {alt_prod.get('name', '?')[:60]}</b>
                        <span style="float:right;background:#2e7d32;color:white;padding:2px 10px;border-radius:12px">
                            Score: {alt['total_score']:.2f}
                        </span><br>
                        {''.join(f'<small>✓ {r}</small><br>' for r in alt.get('recommendation_reasons', []))}
                    </div>
                    """, unsafe_allow_html=True)
                with ac2:
                    # Radar chart
                    dims = list(scores.keys())
                    vals = [scores[d] for d in dims]
                    labels = [d.replace("_", " ").title()[:15] for d in dims]
                    fig_r = go.Figure(go.Scatterpolar(r=vals + [vals[0]],
                        theta=labels + [labels[0]], fill="toself",
                        fillcolor="rgba(76,175,80,0.2)", line=dict(color="#4CAF50")))
                    fig_r.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                        showlegend=False, height=200, margin=dict(t=20, b=20, l=40, r=40))
                    st.plotly_chart(fig_r, use_container_width=True)

    # ── Row 5: LLM Explanation ──
    if explanation:
        st.markdown("### 💬 Étape 4 — Explication LLM (Agent 6 — Llama 3.3)")
        with st.expander("Voir l'explication complète", expanded=True):
            text = explanation.get("explanation", "")
            st.markdown(text[:3000])

        if explanation.get("sources"):
            with st.expander("📚 Sources scientifiques"):
                for src in explanation["sources"]:
                    st.markdown(f"- [{src['source']}]({src.get('url', '#')}) — {src.get('relevance', '')}")


# ══════════════════════════════════════════════
# Page: Routine Analysis (Cumulative Multi-Product)
# ══════════════════════════════════════════════

def render_routine(edc_db, products, user_profile):
    st.subheader("Ma Routine Beaute — Analyse Cumulative")
    st.caption("Ajoutez tous les produits de votre routine pour analyser l'effet cumulatif des perturbateurs endocriniens. Verrouillez les produits que vous voulez garder.")

    if not products:
        st.error("Aucun produit charge.")
        return

    # ── Product selection ──
    st.markdown("### Composez votre routine")

    col_db, col_manual = st.columns(2)

    with col_db:
        st.markdown("**Depuis la base de donnees**")
        product_names = [f"{p.get('brand', '?')} — {p.get('name', '?')}" for p in products]
        selected_indices = st.multiselect(
            "Selectionnez vos produits",
            range(len(products)),
            format_func=lambda i: product_names[i],
            help="Selectionnez plusieurs produits de votre routine quotidienne"
        )

    with col_manual:
        st.markdown("**Ajouter manuellement**")
        manual_count = st.number_input("Nombre de produits manuels", 0, 10, 0)
        manual_products = []
        for i in range(int(manual_count)):
            with st.expander(f"Produit manuel #{i+1}", expanded=True):
                name = st.text_input("Nom du produit", key=f"mp_name_{i}",
                    placeholder="ex: Ma creme de jour")
                ings = st.text_input("Ingredients INCI", key=f"mp_ings_{i}",
                    placeholder="AQUA, GLYCERIN, METHYLPARABEN...")
                if name and ings:
                    manual_products.append({
                        "name": name, "brand": "Manuel",
                        "ingredients_text": ings, "ingredients_tags": [],
                    })

    # Build routine
    routine_products = [products[i] for i in selected_indices]
    routine_products.extend(manual_products)

    if not routine_products:
        st.info("Selectionnez ou ajoutez des produits pour commencer l'analyse cumulative.")
        return

    # ── Show selected products with lock toggles ──
    st.markdown(f"### Votre routine : {len(routine_products)} produit(s)")
    st.caption("Verrouillez les produits que vous voulez absolument garder dans votre routine.")

    locked_indices = []
    for i, p in enumerate(routine_products):
        col_name, col_lock = st.columns([4, 1])
        with col_name:
            st.markdown(f"**{i+1}.** {p.get('brand', '?')} — {p.get('name', '?')[:50]}")
        with col_lock:
            locked = st.checkbox("Garder", key=f"lock_{i}", value=False,
                help="Cochez si vous ne voulez pas que ce produit soit remplace")
            if locked:
                locked_indices.append(i)

    if locked_indices:
        locked_names = [routine_products[i].get('name', '?') for i in locked_indices]
        st.info(f"Produits verrouilles : {', '.join(locked_names)}")

    # ── ANALYZE BUTTON ──
    if st.button("ANALYSER MA ROUTINE COMPLETE", type="primary", use_container_width=True):
        _run_routine_analysis(routine_products, edc_db, user_profile, locked_indices)


def _run_routine_analysis(routine_products, edc_db, user_profile, locked_indices):
    """Run cumulative routine analysis."""
    from src.engines.routine_analyzer import RoutineAnalyzer

    progress = st.progress(0, text="Initialisation de l'analyse cumulative...")
    t0 = time.time()

    progress.progress(20, text="Detection des EDC dans chaque produit...")
    products_db = load_products()
    analyzer = RoutineAnalyzer(edc_db, products_db)

    progress.progress(50, text="Analyse cumulative multi-produits...")
    result = analyzer.analyze_routine(routine_products, user_profile, locked_indices)
    time.sleep(0.3)

    # LLM explanation
    progress.progress(75, text="Generation de l'explication cumulative (Llama 3.3)...")
    explainer = get_explainer()
    cumul_explanation = None
    if explainer and result["total_edcs"] > 0:
        try:
            synth = {"name": f"Routine ({result['routine_size']} produits)", "detected_edcs": []}
            for r in result["individual_results"]:
                synth["detected_edcs"].extend(r["edcs"])
            rec_synth = {"action": result["cumulative"]["risk_level"],
                        "risk_level": result["cumulative"]["cumulative_risk"]}
            cumul_explanation = explainer.explain_product(synth, rec_synth, user_profile)
        except:
            pass

    elapsed = time.time() - t0
    progress.progress(100, text=f"Analyse terminee en {elapsed:.1f}s")
    time.sleep(0.4)
    progress.empty()

    st.markdown("---")

    # ═══════════════════════════════════════
    # CUMULATIVE VERDICT (Avatar)
    # ═══════════════════════════════════════
    cumul = result["cumulative"]
    summary = result["summary"]
    plan = result["substitution_plan"]

    risk_labels = {
        "SAFE": {"color": "#4CAF50", "bg": "#e8f5e9", "emoji": "✅", "label": "ROUTINE SURE"},
        "LOW": {"color": "#8BC34A", "bg": "#f1f8e9", "emoji": "✅", "label": "RISQUE FAIBLE"},
        "MODERATE": {"color": "#FF9800", "bg": "#fff3e0", "emoji": "⚠️", "label": "RISQUE MODERE"},
        "HIGH": {"color": "#f44336", "bg": "#fce4ec", "emoji": "🔄", "label": "MODIFIER LA ROUTINE"},
        "CRITICAL": {"color": "#b71c1c", "bg": "#ffcdd2", "emoji": "🚫", "label": "ROUTINE DANGEREUSE"},
    }
    cfg = risk_labels.get(cumul["risk_level"], risk_labels["SAFE"])

    agent5_avatar = "https://img.icons8.com/fluency/96/artificial-intelligence.png"
    st.markdown(f"""
    <div class="avatar-bubble agent5" style="background:{cfg['bg']}">
        <img src="{agent5_avatar}" alt="Dr. OVERDOSE"/>
        <div class="bubble-content">
            <div class="bubble-name">
                Dr. OVERDOSE — Analyse Cumulative
                <span class="bubble-tag" style="background:{cfg['color']};color:white">{cfg['emoji']} {cfg['label']}</span>
            </div>
            <div class="bubble-text">
                <p style="margin:8px 0"><b>{summary['verdict_text']}</b></p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Warnings ──
    if cumul.get("interaction_warnings"):
        safety_avatar = "https://img.icons8.com/fluency/96/shield.png"
        warnings_html = "<br>".join(f"• {w}" for w in cumul["interaction_warnings"])
        st.markdown(f"""
        <div class="avatar-bubble safety">
            <img src="{safety_avatar}" alt="Alerte"/>
            <div class="bubble-content">
                <div class="bubble-name">Alertes Exposition Cumulative
                    <span class="bubble-tag" style="background:#FF6D00;color:white">ATTENTION</span>
                </div>
                <div class="bubble-text">{warnings_html}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Key metrics ──
    st.markdown("### Metriques cumulatives")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Produits", result["routine_size"])
    m2.metric("EDCs totaux", cumul["total_edc_count"])
    m3.metric("EDCs uniques", cumul["unique_edc_count"])
    m4.metric("Mecanismes", cumul["mechanism_diversity"])
    m5.metric("Risque cumule", f"{cumul['cumulative_risk']:.0%}")

    # ── Cumulative risk gauge ──
    import plotly.graph_objects as go
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=cumul["cumulative_risk"] * 100,
        title={"text": "Risque cumulatif de la routine"},
        number={"suffix": "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": cfg["color"]},
            "steps": [
                {"range": [0, 15], "color": "#c8e6c9"},
                {"range": [15, 30], "color": "#fff9c4"},
                {"range": [30, 50], "color": "#ffe0b2"},
                {"range": [50, 75], "color": "#ffcdd2"},
                {"range": [75, 100], "color": "#ef9a9a"},
            ],
        },
    ))
    fig.update_layout(height=250, margin=dict(t=60, b=10))
    st.plotly_chart(fig, use_container_width=True)

    # ── Per-product breakdown ──
    st.markdown("### Detail par produit")

    for r in result["individual_results"]:
        act = r["action"]
        act_colors = {"KEEP": "#4CAF50", "REDUCE": "#FF9800", "SUBSTITUTE": "#f44336", "ELIMINATE": "#b71c1c"}
        act_icons = {"KEEP": "✅", "REDUCE": "⚠️", "SUBSTITUTE": "🔄", "ELIMINATE": "🚫"}
        lock_icon = " 🔒" if r["is_locked"] else ""

        with st.expander(
            f"{act_icons.get(act, '?')} {r['brand']} — {r['name'][:40]}{lock_icon} | "
            f"{act} | {r['edc_count']} EDC | conf={r['confidence']:.0%}",
            expanded=r["edc_count"] > 0
        ):
            if not r["edcs"]:
                st.success("Aucun EDC detecte — produit sur")
            else:
                for edc in r["edcs"]:
                    sev = edc.get("severity", "low")
                    sev_colors = {"critical": "#b71c1c", "high": "#e65100", "moderate": "#f9a825", "low": "#2e7d32"}
                    st.markdown(f"""
                    <div class="edc-card" style="border-left: 4px solid {sev_colors.get(sev, '#999')}">
                        <b>{edc.get('edc_name', '?')}</b> — {sev.upper()}
                        <br><small>Mecanisme: {edc.get('mechanism', '?')} | Score: {edc.get('risk_score', '?')}/100</small>
                    </div>
                    """, unsafe_allow_html=True)

    # ═══════════════════════════════════════
    # TARGETED SUBSTITUTION PLAN
    # ═══════════════════════════════════════
    if plan.get("action_needed"):
        st.markdown("### Plan de substitution cible")
        st.markdown(f"**{plan['message']}**")

        if plan.get("products_to_keep"):
            keep_names = ", ".join(plan["products_to_keep"])
            st.success(f"Produits a garder : {keep_names}")

        for sub in plan.get("substitutions", []):
            st.markdown("---")
            st.markdown(f"""
            <div class="avatar-bubble agent5" style="background:#fce4ec">
                <img src="{agent5_avatar}" alt="Dr. OVERDOSE"/>
                <div class="bubble-content">
                    <div class="bubble-name">
                        Remplacer : {sub['product_brand']} — {sub['product_name']}
                        <span class="bubble-tag" style="background:#f44336;color:white">SUBSTITUER</span>
                    </div>
                    <div class="bubble-text">
                        <p style="margin:4px 0"><b>Pourquoi ce produit et pas un autre ?</b></p>
                        <p style="margin:4px 0">{sub['justification']}</p>
                        <p style="margin:4px 0;font-size:0.82rem;color:#666">
                            EDCs retires : {', '.join(e['name'] for e in sub['edcs_removed'])} |
                            Contribution au risque : {sub['risk_contribution']:.0%}
                        </p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Show alternatives
            if sub.get("alternatives"):
                st.markdown("**Alternatives recommandees :**")
                for j, alt in enumerate(sub["alternatives"][:3]):
                    ap = alt["product"]
                    st.markdown(f"""
                    <div class="alt-card">
                        <b>#{j+1} — {ap.get('brand', '?')} — {ap.get('name', '?')[:50]}</b>
                        <span style="float:right;background:#2e7d32;color:white;padding:2px 10px;border-radius:12px">
                            Score: {alt['total_score']:.2f}
                        </span><br>
                        {''.join(f'<small>✓ {r}</small><br>' for r in alt.get('recommendation_reasons', []))}
                    </div>
                    """, unsafe_allow_html=True)
    else:
        if result["total_edcs"] == 0:
            st.success("Votre routine est parfaitement sure — aucun perturbateur endocrinien detecte dans aucun de vos produits.")
        else:
            st.success(f"Bien que {result['total_edcs']} EDC(s) aient ete detectes, le risque cumule reste acceptable ({cumul['cumulative_risk']:.0%}). Aucune substitution necessaire.")

    # ── LLM Explanation (Avatar) ──
    if cumul_explanation:
        text = cumul_explanation.get("explanation", "")
        agent6_avatar = "https://img.icons8.com/fluency/96/teacher.png"
        st.markdown(f"""
        <div class="avatar-bubble agent6">
            <img src="{agent6_avatar}" alt="Dr. SARA"/>
            <div class="bubble-content">
                <div class="bubble-name">
                    Dr. SARA — Analyse Cumulative Detaillee
                    <span class="bubble-tag" style="background:#00BFA5;color:white">Llama 3.3-70B</span>
                </div>
                <div class="bubble-text">{text[:2500]}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_edc_explorer(edc_db):
    st.subheader(f"📊 Base de données EDC — {len(edc_db)} substances")

    if not edc_db:
        st.error("Base EDC non chargée.")
        return

    # Search
    search = st.text_input("🔎 Rechercher par nom, CAS, INCI ou catégorie",
                           placeholder="ex: paraben, 99-76-3, TRICLOSAN...")

    filtered = [e for e in edc_db if search.lower() in json.dumps(e, ensure_ascii=False).lower()] if search else edc_db

    # Stats row
    c1, c2, c3 = st.columns(3)
    c1.metric("Résultats", len(filtered))
    cats = set(e.get("category") for e in filtered)
    c2.metric("Catégories", len(cats))
    critical = sum(1 for e in filtered if e.get("severity") == "critical")
    c3.metric("Critiques", critical)

    # Display
    for edc in filtered[:30]:
        sev = edc.get("severity", "low")
        icons = {"critical": "🔴", "high": "🟠", "moderate": "🟡", "low": "🟢"}
        pubchem = edc.get("pubchem", {})

        with st.expander(f"{icons.get(sev, '⚪')} **{edc.get('name')}** — {sev.upper()} | CAS: {edc.get('cas')} | Score: {edc.get('risk_score', '?')}"):
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                st.markdown(f"**INCI :** `{edc.get('inci', '?')}`")
                st.markdown(f"**Catégorie :** {edc.get('category', '?')}")
                st.markdown(f"**Mécanisme :** {edc.get('mechanism', '?')}")
            with ec2:
                st.markdown(f"**Score risque :** {edc.get('risk_score', '?')}/100")
                st.markdown(f"**Sévérité :** {sev}")
                if pubchem.get("molecular_formula"):
                    st.markdown(f"**Formule :** {pubchem['molecular_formula']}")
            with ec3:
                if pubchem.get("molecular_weight"):
                    st.markdown(f"**Poids mol. :** {pubchem['molecular_weight']}")
                if pubchem.get("xlogp") is not None:
                    st.markdown(f"**XLogP :** {pubchem['xlogp']}")
                if pubchem.get("cid"):
                    st.markdown(f"[🔗 PubChem](https://pubchem.ncbi.nlm.nih.gov/compound/{pubchem['cid']})")


# ══════════════════════════════════════════════
# Page 4: RL Performance
# ══════════════════════════════════════════════

def render_rl_performance():
    st.subheader("🏋️ Performance du modèle de Reinforcement Learning")

    meta = load_model_meta()
    if not meta:
        st.warning("Pas de métadonnées. Exécutez `python scripts/03_train_rl.py`")
        return

    sens = meta.get("safety_sensitivity", {})
    per_class = sens.get("per_class_metrics", {})

    # Top metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Meilleur modèle", meta.get("best_variant", "?").upper().replace("_", " "))
    c2.metric("Accuracy", f"{sens.get('accuracy', 0)*100:.1f}%")
    c3.metric("Mean Reward", f"{meta.get('mean_reward', 0):.2f}")
    c4.metric("Scénarios validés", f"{sens.get('total_correct', 0)}/{sens.get('total_scenarios', 0)}")

    # Training curves
    settings = get_settings()
    if settings.training_curve_path.exists():
        st.image(str(settings.training_curve_path),
                caption="Courbes d'entraînement — Comparaison DQN / Double DQN / Dueling DQN")

    # Per-class metrics
    if per_class:
        st.markdown("### Métriques par classe")

        classes = ["KEEP", "REDUCE", "SUBSTITUTE", "ELIMINATE"]
        prec = [per_class.get(c, {}).get("precision", 0) for c in classes]
        rec = [per_class.get(c, {}).get("recall", 0) for c in classes]
        f1 = [per_class.get(c, {}).get("f1", 0) for c in classes]

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Precision", x=classes, y=prec, marker_color="#4CAF50"))
        fig.add_trace(go.Bar(name="Recall", x=classes, y=rec, marker_color="#2196F3"))
        fig.add_trace(go.Bar(name="F1-Score", x=classes, y=f1, marker_color="#FF9800"))
        fig.update_layout(barmode="group", height=350, yaxis_range=[0, 1.1],
                         title="Precision / Recall / F1 par action")
        st.plotly_chart(fig, use_container_width=True)

    # Confusion matrix
    confusion = sens.get("confusion_matrix")
    if confusion:
        st.markdown("### Matrice de confusion (175 scénarios de validation)")
        fig_cm = px.imshow(confusion, x=["KEEP", "REDUCE", "SUBSTITUTE", "ELIMINATE"],
                          y=["KEEP", "REDUCE", "SUBSTITUTE", "ELIMINATE"],
                          text_auto=True, color_continuous_scale="Blues",
                          labels={"x": "Prédit", "y": "Attendu", "color": "Count"})
        fig_cm.update_layout(height=400)
        st.plotly_chart(fig_cm, use_container_width=True)

    # Category accuracy
    cat_acc = sens.get("category_accuracy", {})
    if cat_acc:
        st.markdown("### Accuracy par catégorie de scénario")
        fig_cat = px.bar(x=list(cat_acc.keys()), y=[v * 100 for v in cat_acc.values()],
                        title="", color=list(cat_acc.keys()),
                        labels={"x": "Catégorie", "y": "Accuracy (%)"})
        fig_cat.update_layout(showlegend=False, height=300, yaxis_range=[0, 105])
        st.plotly_chart(fig_cat, use_container_width=True)


# ══════════════════════════════════════════════
# Page 5: Chat with Agent 6
# ══════════════════════════════════════════════

def render_chat(edc_db, user_profile):
    st.subheader("💬 Posez vos questions sur les perturbateurs endocriniens")
    st.caption("Agent 6 utilise Groq + Llama 3.3-70b-versatile pour répondre en langage naturel.")

    explainer = get_explainer()
    if not explainer:
        st.error("Agent LLM non configuré. Vérifiez votre clé GROQ_API_KEY dans .env")
        return

    # Suggested questions
    st.markdown("**Questions suggérées :**")
    suggestions = [
        "Qu'est-ce qu'un perturbateur endocrinien ?",
        "Les parabènes sont-ils dangereux pendant la grossesse ?",
        "Quels ingrédients éviter pour un enfant ?",
        "Comment lire une liste INCI ?",
        "Quelle est la différence entre BHA et BHT ?",
    ]
    cols = st.columns(len(suggestions))
    selected_q = None
    for i, q in enumerate(suggestions):
        if cols[i].button(q, key=f"sug_{i}", use_container_width=True):
            selected_q = q

    question = st.text_input("Votre question", value=selected_q or "",
                              placeholder="Tapez votre question ici...")

    if question:
        with st.spinner("Agent 6 réfléchit..."):
            try:
                result = explainer.answer_question(question, {
                    "product_name": "Contexte général",
                    "edcs": [],
                    "recommendation": None,
                })
                st.markdown("### Réponse")
                st.markdown(result.get("answer", "Pas de réponse disponible."))
            except Exception as e:
                st.error(f"Erreur Agent 6 : {e}")


# ══════════════════════════════════════════════
if __name__ == "__main__":
    main()
