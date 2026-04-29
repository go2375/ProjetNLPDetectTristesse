"""
app.py — Interface SoutienMoral
Détection de la tristese · 4 approches NLP comparées
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import time
import re
import string
import requests
from modele4 import predire_groq, charger_groq, GROQ_MODELS

if "historique" not in st.session_state:
    st.session_state["historique"] = []

# ─── Configuration de la page ─────────────────────────────────────────────────
st.set_page_config(
    page_title="SoutienMoral · Détecteur d'émotions",
    page_icon="💙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Styles CSS personnalisés ─────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

/* Reset & base */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Fond général */
.stApp {
    background: #f8f7f4;
}

/* Titre principal */
.main-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    color: #1a1a2e;
    margin-bottom: 0;
    line-height: 1.1;
}
.main-subtitle {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.95rem;
    color: #6b7280;
    margin-top: 4px;
    font-weight: 300;
    letter-spacing: 0.02em;
}

/* Zone de texte */
.stTextArea textarea {
    border: 2px solid #e5e7eb !important;
    border-radius: 12px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1.05rem !important;
    background: #ffffff !important;
    padding: 16px !important;
    transition: border-color 0.2s;
}
.stTextArea textarea:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.1) !important;
}

/* Bouton principal */
.stButton > button[kind="primary"] {
    background: #1a1a2e !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 1rem !important;
    padding: 0.65rem 2rem !important;
    transition: all 0.2s !important;
    letter-spacing: 0.02em;
}
.stButton > button[kind="primary"]:hover {
    background: #2d2d4e !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(26,26,46,0.25) !important;
}

/* Cards résultat */
.emotion-card {
    background: white;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08), 0 4px 16px rgba(0,0,0,0.04);
    margin-bottom: 16px;
    border: 1px solid #f0f0f0;
}
.emotion-card-title {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.75rem;
    font-weight: 600;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 10px;
}
.emotion-result {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #1a1a2e;
    margin-bottom: 4px;
}
.emotion-score {
    font-size: 1.1rem;
    color: #6b7280;
    font-weight: 300;
}

/* Alerte tristesse */
.tristesse-alerte {
    background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
    border: 2px solid #3b82f6;
    border-radius: 14px;
    padding: 20px 24px;
    margin: 16px 0;
}
.tristesse-alerte-title {
    font-family: 'DM Serif Display', serif;
    color: #1d4ed8;
    font-size: 1.2rem;
    margin-bottom: 6px;
}
.tristesse-alerte-text {
    color: #1e40af;
    font-size: 0.9rem;
    line-height: 1.5;
}

/* Séparateur stylisé */
.separator {
    border: none;
    height: 1px;
    background: linear-gradient(to right, transparent, #e5e7eb, transparent);
    margin: 24px 0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #1a1a2e;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
    color: white !important;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stRadio label {
    color: #d1d5db !important;
    font-size: 0.85rem;
}
section[data-testid="stSidebar"] h2, 
section[data-testid="stSidebar"] h3 {
    color: white !important;
    font-family: 'DM Serif Display', serif !important;
}

/* Badge modèle */
.model-badge {
    display: inline-block;
    background: #f3f4f6;
    border: 1px solid #e5e7eb;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    color: #374151;
    font-weight: 500;
    margin-bottom: 12px;
}

/* Tableau comparatif */
.compare-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.4rem;
    color: #1a1a2e;
    margin-bottom: 16px;
}

/* Métriques de performance */
.metric-card {
    background: white;
    border-radius: 10px;
    padding: 14px 18px;
    border: 1px solid #f0f0f0;
    text-align: center;
}
.metric-value {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    color: #1a1a2e;
}
.metric-label {
    font-size: 0.72rem;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 2px;
}
</style>
""",
    unsafe_allow_html=True,
)


# ─── Constantes ───────────────────────────────────────────────────────────────
LABELS = ["colère", "dégoût", "joie", "neutre", "peur", "surprise", "tristesse"]

CAMEMBERT_API_URL = "http://127.0.0.1:8000/predict"

CAMEMBERT_LABELS_TO_APP = {
    "colere": "colère",
    "degout": "dégoût",
    "joie": "joie",
    "neutre": "neutre",
    "peur": "peur",
    "surprise": "surprise",
    "tristesse": "tristesse",
}

COULEURS_EMOTIONS = {
    "joie": "#10b981",
    "tristesse": "#3b82f6",
    "colère": "#ef4444",
    "peur": "#8b5cf6",
    "dégoût": "#f97316",
    "surprise": "#f59e0b",
    "neutre": "#6b7280",
}

EMOJIS_EMOTIONS = {
    "joie": "😊",
    "tristesse": "😢",
    "colère": "😠",
    "peur": "😨",
    "dégoût": "🤢",
    "surprise": "😲",
    "neutre": "😐",
}

DESCRIPTIONS_MODELES = {
    "① SVM + TF-IDF": "ML classique — rapide, interprétable, baseline",
    "② CamemBERT fine-tuné": "BERT français — fine-tuné sur ce dataset",
    "③ DistilCamemBERT zero-shot": "NLI zero-shot — sans entraînement spécifique",
    "④ LLM Groq (Llama)": "Llama via API Groq — zero-shot ou few-shot",
}


# ─── Chargement des modèles ────────────────────────────────────────────────────


@st.cache_resource
def charger_svm():
    """Charge le pipeline SVM + TF-IDF."""
    try:
        import joblib

        artefact = joblib.load("models/svm_tfidf_emotions.pkl")
        return artefact["pipeline"], artefact.get("pretraiter_fn", None)
    except Exception as e:
        st.error(f"❌ Erreur chargement SVM : {e}")
        return None, None


def charger_camembert():
    """Vérifier que l'API locale CamemBERT est accessible."""
    try:
        response = requests.get("http://127.0.0.1:8000/", timeout=5)
        response.raise_for_status()
        return True
    except requests.RequestException as e:
        st.error(f"❌ API CamemBERT inaccessible : {e}")
        return False


@st.cache_resource
def charger_zeroshot():
    """Charge DistilCamemBERT NLI pour la classification zero-shot."""
    try:
        from transformers import pipeline as hf_pipeline

        modele = hf_pipeline(
            task="zero-shot-classification",
            model="cmarkea/distilcamembert-base-nli",
            tokenizer="cmarkea/distilcamembert-base-nli",
            device=-1,
        )
        return modele
    except Exception as e:
        return None


@st.cache_resource
def charger_llm():
    """Charge le client API pour le LLM open-source."""
    try:
        from huggingface_hub import InferenceClient

        token = st.secrets.get("HF_TOKEN", None)
        client = InferenceClient(
            model="mistralai/Mistral-7B-Instruct-v0.3", token=token
        )
        return client
    except Exception as e:
        return None


# ─── Prétraitement (pour SVM) ──────────────────────────────────────────────────


def pretraiter_texte(texte: str) -> str:
    """Prétraitement standard pour TF-IDF."""
    try:
        from nltk.corpus import stopwords

        stops = set(stopwords.words("french"))
    except Exception:
        stops = set()
    texte = texte.lower()
    texte = re.sub(r"http\S+|www\S+", "", texte)
    texte = re.sub(r"\d+", "", texte)
    texte = texte.translate(str.maketrans("", "", string.punctuation))
    texte = re.sub(r"\s+", " ", texte).strip()
    tokens = [t for t in texte.split() if t not in stops and len(t) > 1]
    return " ".join(tokens)


# ─── Fonctions de prédiction ──────────────────────────────────────────────────


def predire_svm(texte: str) -> dict | None:
    """Prédiction avec SVM + TF-IDF."""
    pipeline, pretraiter_fn = charger_svm()
    if pipeline is None:
        return None
    fn = pretraiter_fn if pretraiter_fn else pretraiter_texte
    texte_pp = fn(texte)
    probas = pipeline.predict_proba([texte_pp])[0]
    return dict(zip(pipeline.classes_, probas))


def predire_camembert(texte: str) -> dict | None:
    """Prédiction avec CamemBERT fine-tuné via API locale."""
    if not charger_camembert():
        return None

    try:
        response = requests.post(
            CAMEMBERT_API_URL,
            json={"text": texte},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        scores_api = data.get("scores", {})

        # Convertir les labels du modèle vers les labels affichés dans l'interface
        scores = {
            CAMEMBERT_LABELS_TO_APP.get(label, label): float(score)
            for label, score in scores_api.items()
        }

        # Garantir que les 7 émotions sont présentes dans l'ordre attendu
        return {
            label: scores.get(label, 0.0)
            for label in LABELS
        }

    except requests.RequestException as e:
        st.error(f"❌ Erreur appel API CamemBERT : {e}")
        return None


def predire_zeroshot(texte: str) -> dict | None:
    """Prédiction zero-shot avec DistilCamemBERT NLI."""
    modele = charger_zeroshot()
    if modele is None:
        return None
    # Template en français — crucial pour la qualité du zero-shot
    res = modele(
        texte,
        candidate_labels=LABELS,
        hypothesis_template="Ce texte exprime de la {}.",
        multi_label=False,
    )
    return dict(zip(res["labels"], res["scores"]))


def predire_llm(
    texte: str, mode: str = "zero-shot", modele_llm: str = "Mistral 7B"
) -> dict | None:
    """Prédiction avec LLM open-source (zero-shot ou few-shot)."""
    client = charger_llm()
    if client is None:
        return None

    labels_str = " | ".join(LABELS)

    if mode == "zero-shot":
        prompt = f"""Tu es un système expert en analyse d'émotions pour une association d'aide psychologique.

Ta tâche : classer le texte suivant dans exactement UNE des 7 émotions.

Émotions possibles : {labels_str}

Texte à analyser : "{texte}"

Réponds UNIQUEMENT avec ce JSON (rien d'autre, pas de texte avant ou après) :
{{"emotion": "nom_emotion", "confiance": 0.XX, "explication": "courte raison"}}"""

    else:  # few-shot
        exemples = [
            (
                "Je n'arrête pas de pleurer depuis hier, tout me semble sans espoir.",
                "tristesse",
            ),
            ("Quelle journée magnifique, je me sens léger et heureux !", "joie"),
            (
                "Je vais te faire regretter ça, tu ne perds rien pour attendre.",
                "colère",
            ),
            (
                "Je ne sais pas trop comment me sentir, c'est une journée normale.",
                "neutre",
            ),
            (
                "J'entends des bruits bizarres la nuit, j'ai trop peur de rester seul.",
                "peur",
            ),
        ]
        exemples_str = "\n".join(
            f'Texte: "{t}" → {{"emotion": "{e}", "confiance": 0.92}}'
            for t, e in exemples
        )
        prompt = f"""Tu es un système expert en analyse d'émotions pour une association d'aide psychologique.

Émotions possibles : {labels_str}

Exemples :
{exemples_str}

Texte à analyser : "{texte}"

Réponds UNIQUEMENT avec ce JSON :
{{"emotion": "nom_emotion", "confiance": 0.XX, "explication": "courte raison"}}"""

    try:
        response = client.text_generation(prompt, max_new_tokens=80, temperature=0.1)
        import json

        match = re.search(r"\{[^}]+\}", response, re.DOTALL)
        if match:
            data = json.loads(match.group())
            emotion = data.get("emotion", "neutre").lower()
            confiance = float(data.get("confiance", 0.5))
            # On construit un dict avec la confidence sur l'émotion prédite
            result = {
                label: round((1 - confiance) / (len(LABELS) - 1), 3) for label in LABELS
            }
            if emotion in result:
                result[emotion] = confiance
            return result
    except Exception:
        pass
    return {label: 1 / len(LABELS) for label in LABELS}


# ─── Affichage des résultats ──────────────────────────────────────────────────


def afficher_carte_resultat(nom_modele: str, scores: dict, seuil_tristesse: float):
    """Affiche une carte de résultat pour un modèle."""
    emotion_top = max(scores, key=scores.get)
    score_top = scores[emotion_top]
    score_tristesse = scores.get("tristesse", 0)
    couleur = COULEURS_EMOTIONS.get(emotion_top, "#6b7280")
    emoji = EMOJIS_EMOTIONS.get(emotion_top, "❓")

    # Carte principale
    st.markdown(
        f"""
    <div class="emotion-card">
        <div class="emotion-card-title">{nom_modele}</div>
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">
            <span style="font-size:2.2rem">{emoji}</span>
            <div>
                <div class="emotion-result" style="color:{couleur}">{emotion_top.upper()}</div>
                <div class="emotion-score">{score_top:.1%} de confiance</div>
            </div>
        </div>
        <div style="font-size:0.82rem; color:#6b7280; margin-top:8px;">
            Score tristesse : <b style="color:#3b82f6">{score_tristesse:.1%}</b>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Alerte tristesse
    if score_tristesse >= seuil_tristesse:
        st.markdown(
            f"""
        <div class="tristesse-alerte">
            <div class="tristesse-alerte-title">💙 Signal de tristesse détecté</div>
            <div class="tristesse-alerte-text">
                Le score de tristesse ({score_tristesse:.1%}) dépasse le seuil configuré ({seuil_tristesse:.0%}).
                Ce message mérite une attention prioritaire des bénévoles.
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # Graphique en barres Plotly
    df_scores = pd.DataFrame(
        {
            "Émotion": list(scores.keys()),
            "Score": list(scores.values()),
        }
    ).sort_values("Score", ascending=True)

    def hex_to_rgba(hex_color, alpha):
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    colors = [
        hex_to_rgba(
            COULEURS_EMOTIONS.get(e, "#6b7280"), 1.0 if e == emotion_top else 0.4
        )
        for e in df_scores["Émotion"]
    ]

    fig = go.Figure(
        go.Bar(
            x=df_scores["Score"],
            y=df_scores["Émotion"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1%}" for v in df_scores["Score"]],
            textposition="outside",
            textfont=dict(size=11, family="DM Sans"),
        )
    )
    fig.update_layout(
        margin=dict(l=0, r=60, t=10, b=10),
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            showgrid=True,
            gridcolor="#f3f4f6",
            tickformat=".0%",
            range=[0, 1.1],
            showline=False,
            zeroline=False,
        ),
        yaxis=dict(showgrid=False, showline=False),
        font=dict(family="DM Sans", size=12),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    # Sélection du modèle
    st.markdown("### Modèle")
    modele_choisi = st.selectbox(
        "Modèle", list(DESCRIPTIONS_MODELES.keys()), label_visibility="collapsed"
    )
    st.caption(DESCRIPTIONS_MODELES[modele_choisi])

    # Options LLM
    if "LLM" in modele_choisi:
        st.markdown("### Options LLM")
        llm_mode = st.radio("Stratégie de prompt", ["zero-shot", "few-shot"])
        llm_modele = st.selectbox("Modèle", list(GROQ_MODELS.keys()))
    else:
        llm_mode = "zero-shot"
        llm_modele = "Llama 3.1 8B"

    st.markdown("---")

    # Seuil tristesse
    st.markdown("### 💙 Seuil d'alerte tristesse")
    seuil_pct = st.slider(
        "Seuil",
        min_value=10,
        max_value=90,
        value=40,
        step=5,
        format="%d%%",
        label_visibility="collapsed",
    )
    seuil_tristesse = seuil_pct / 100
    st.caption(f"Alerte si score tristesse ≥ **{seuil_pct}%**")


# ─── EN-TÊTE PRINCIPAL ────────────────────────────────────────────────────────

col_titre, col_info = st.columns([3, 1])
with col_titre:
    st.markdown(
        """
    <div class="main-title">💙 SoutienMoral</div>
    <div class="main-subtitle">Détecteur de la tristesse · 4 approches NLP comparées</div>
    """,
        unsafe_allow_html=True,
    )

with col_info:
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Dataset : JusteLeo/French-emotion · 14 000 phrases · 7 classes")

st.markdown('<hr class="separator">', unsafe_allow_html=True)


# ─── ZONE DE SAISIE ───────────────────────────────────────────────────────────

st.markdown("#### Saisissez un message à analyser")

col_input, col_btn = st.columns([5, 1])
with col_input:
    texte_input = st.text_area(
        "Texte",
        placeholder="Ex : Je n'arrive plus à dormir, tout me semble inutile et sans espoir...",
        height=110,
        label_visibility="collapsed",
        key="texte_input",
    )
    nb_mots = len(texte_input.split()) if texte_input.strip() else 0
    if texte_input.strip():
        st.caption(f"{nb_mots} mot{'s' if nb_mots > 1 else ''}")

with col_btn:
    st.markdown("<br><br>", unsafe_allow_html=True)
    analyser = st.button("Analyser →", type="primary", use_container_width=True)

# Exemples cliquables
st.markdown("**Exemples rapides :**")
col_ex1, col_ex2, col_ex3, col_ex4 = st.columns(4)
exemples = [
    (
        "😶 Tristesse voilée",
        "Je regarde les photos d'avant et je ne reconnais plus la personne que j'étais.",
    ),
    (
        "😶 Vide intérieur",
        "J'ai l'impression que les journées se ressemblent toutes et que rien n'a vraiment d'importance.",
    ),
    (
        "😊 Joie",
        "Quelle nouvelle incroyable ! Je suis tellement fier de ce qu'on a accompli ensemble !",
    ),
    ("😠 Colère", "C'est inadmissible, on m'a encore menti. Je suis hors de moi."),
]


def set_exemple(texte):
    st.session_state["texte_input"] = texte


for col, (label_ex, texte_ex) in zip([col_ex1, col_ex2, col_ex3, col_ex4], exemples):
    col.button(
        label_ex, on_click=set_exemple, args=(texte_ex,), use_container_width=True
    )


# ─── ANALYSE ──────────────────────────────────────────────────────────────────

if analyser and texte_input.strip():
    st.markdown('<hr class="separator">', unsafe_allow_html=True)

    with st.spinner(f"Analyse en cours avec {modele_choisi}..."):
        t0 = time.time()

        if "① SVM" in modele_choisi:
            scores = predire_svm(texte_input)
        elif "② CamemBERT" in modele_choisi:
            scores = predire_camembert(texte_input)
        elif "③ Distil" in modele_choisi:
            scores = predire_zeroshot(texte_input)
        else:
            scores = predire_groq(texte_input, mode=llm_mode, modele_llm=llm_modele)

        duree = time.time() - t0

    if scores is None:
        st.error(
            f"⚠️ Le modèle **{modele_choisi}** n'est pas encore chargé. "
            f"Vérifiez que le fichier modèle est présent ou que l'API est configurée."
        )
    else:
        emotion_top = max(scores, key=scores.get)

        # Sauvegarder dans l'historique
        st.session_state["historique"].append(
            {
                "texte": texte_input[:80] + ("…" if len(texte_input) > 80 else ""),
                "émotion": emotion_top,
                "score": scores[emotion_top],
                "modèle": modele_choisi,
                "stratégie": llm_mode if "④" in modele_choisi else "—",
            }
        )

        col_res, col_info = st.columns([1, 1])
        with col_res:
            afficher_carte_resultat(modele_choisi, scores, seuil_tristesse)
            st.caption(f"⏱ Temps d'inférence : {duree:.2f}s")
        with col_info:
            if "④" in modele_choisi:
                badge_modele = llm_modele
                badge_strategie = llm_mode
            else:
                badge_modele = modele_choisi
                badge_strategie = "—"

            DESCRIPTIONS_EMOTIONS = {
                "tristesse": "Chagrin, mélancolie, vide intérieur, perte de sens ou épuisement émotionnel détectés.",
                "joie": "Bonheur, satisfaction, enthousiasme ou plaisir détectés.",
                "colère": "Frustration, agacement, rage ou indignation détectés.",
                "peur": "Anxiété, inquiétude, terreur ou appréhension détectées.",
                "dégoût": "Répulsion, aversion ou écœurement détectés.",
                "surprise": "Étonnement, stupéfaction ou incrédulité détectés.",
                "neutre": "Absence d'émotion marquée — ton factuel ou informatif.",
            }

            st.markdown(
                f"""
            <div class="emotion-card" style="margin-top:0">
                <div class="emotion-card-title">Modèle utilisé</div>
                <div style="margin-bottom:12px">
                    <span class="model-badge">{badge_modele}</span>
                    <span class="model-badge" style="margin-left:6px">{badge_strategie}</span>
                </div>
                <div class="emotion-card-title">Interprétation</div>
                <div style="font-size:0.92rem; color:#374151; line-height:1.6">
                    {DESCRIPTIONS_EMOTIONS.get(emotion_top, '')}
                </div>
                <div style="margin-top:16px; font-size:0.8rem; color:#9ca3af">
                    Confiance : <b>{scores[emotion_top]:.0%}</b> ·
                    Texte analysé : <b>{len(texte_input.split())} mots</b>
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

elif analyser and not texte_input.strip():
    st.warning("Veuillez saisir un texte à analyser.")


# ─── HISTORIQUE ───────────────────────────────────────────────────────────────
if st.session_state["historique"]:
    st.markdown('<hr class="separator">', unsafe_allow_html=True)
    col_hist, col_clear = st.columns([5, 1])
    with col_hist:
        st.markdown("#### 🕓 Historique de la session")
    with col_clear:
        if st.button("Effacer", use_container_width=True):
            st.session_state["historique"] = []
            st.rerun()

    df_hist = pd.DataFrame(reversed(st.session_state["historique"]))
    df_hist["émotion"] = df_hist["émotion"].apply(
        lambda e: f"{EMOJIS_EMOTIONS.get(e, '')} {e}"
    )
    df_hist["score"] = df_hist["score"].apply(lambda s: f"{s:.0%}")
    st.dataframe(
        df_hist[["texte", "émotion", "score", "modèle", "stratégie"]],
        use_container_width=True,
        hide_index=True,
        height=min(60 + 35 * len(df_hist), 300),
    )

# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown('<hr class="separator">', unsafe_allow_html=True)
st.caption(
    "SoutienMoral · Projet NLP · Dataset JusteLeo/French-emotion (MIT) · "
    "4 approches : SVM+TF-IDF · CamemBERT · DistilCamemBERT · LLM Groq"
)
