"""
modele4.py — Approche 4 : LLMs open-source via API Groq
Modèles : Llama 3.1 8B · Llama 3.3 70B
Stratégies : zero-shot · few-shot
"""

import os
import re
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ─── Modèles disponibles ───────────────────────────────────────────────────────

GROQ_MODELS = {
    "Llama 3.1 8B":  "llama-3.1-8b-instant",
    "Llama 3.3 70B": "llama-3.3-70b-versatile",
}

LABELS = ['colère', 'dégoût', 'joie', 'neutre', 'peur', 'surprise', 'tristesse']

# ─── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """Tu es un expert en analyse des émotions dans des textes en français.
Tu travailles pour une association de soutien psychologique.
Ta priorité est de détecter avec précision la tristesse, y compris quand elle est exprimée de façon implicite ou subtile.

Les 7 émotions possibles :
- colère    : frustration, agacement, rage, indignation
- dégoût    : répulsion, aversion, écœurement
- joie      : bonheur, satisfaction, enthousiasme, plaisir
- neutre    : absence d'émotion marquée, ton factuel
- peur      : anxiété, inquiétude, terreur, appréhension
- surprise  : étonnement, stupéfaction, incrédulité
- tristesse : chagrin, mélancolie, deuil, désespoir, abattement,
              vide intérieur, isolement, perte de sens, épuisement émotionnel

Ta tâche : attribuer un score entre 0 et 1 à chacune des 7 émotions.
La somme des scores doit être égale à 1.

Réponds UNIQUEMENT avec ce JSON (aucun texte avant ou après) :
{"colère": 0.XX, "dégoût": 0.XX, "joie": 0.XX, "neutre": 0.XX, "peur": 0.XX, "surprise": 0.XX, "tristesse": 0.XX}"""

FEW_SHOT_EXAMPLES = """Voici des exemples :

Phrase : "Je n'arrive plus à sortir du lit le matin."
{"colère": 0.02, "dégoût": 0.02, "joie": 0.02, "neutre": 0.03, "peur": 0.03, "surprise": 0.02, "tristesse": 0.86}

Phrase : "Cette nouvelle m'a rendu fou de rage !"
{"colère": 0.84, "dégoût": 0.04, "joie": 0.02, "neutre": 0.02, "peur": 0.03, "surprise": 0.03, "tristesse": 0.02}

Phrase : "Je suis tellement heureux d'avoir réussi mon examen !"
{"colère": 0.02, "dégoût": 0.02, "joie": 0.87, "neutre": 0.02, "peur": 0.02, "surprise": 0.03, "tristesse": 0.02}

Phrase : "J'entends des bruits bizarres la nuit, j'ai trop peur de rester seul."
{"colère": 0.02, "dégoût": 0.02, "joie": 0.02, "neutre": 0.02, "peur": 0.87, "surprise": 0.03, "tristesse": 0.02}

Phrase : "La réunion est prévue à 9h dans la salle B."
{"colère": 0.02, "dégoût": 0.02, "joie": 0.02, "neutre": 0.88, "peur": 0.02, "surprise": 0.02, "tristesse": 0.02}

"""

# ─── Client Groq ───────────────────────────────────────────────────────────────

_client = None

def charger_groq() -> OpenAI | None:
    """Retourne le client Groq (singleton). Lit GROQ_API_KEY depuis .env."""
    global _client
    if _client is not None:
        return _client
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    _client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    return _client


# ─── Parsing JSON ──────────────────────────────────────────────────────────────

def _normaliser(scores: dict) -> dict:
    """Normalise les scores pour qu'ils somment à 1."""
    total = sum(scores.values())
    if total == 0:
        return {l: 1 / len(LABELS) for l in LABELS}
    return {l: round(scores[l] / total, 4) for l in LABELS}

def _corriger_cles(raw: dict) -> dict | None:
    """Corrige les clés sans accents et vérifie que les 7 labels sont présents."""
    corrections = {
        "colere": "colère",
        "degout": "dégoût",
        "tristesse": "tristesse",
        "joie": "joie",
        "peur": "peur",
        "surprise": "surprise",
        "neutre": "neutre",
        "colère": "colère",
        "dégoût": "dégoût",
    }
    corrected = {corrections.get(k, k): float(v) for k, v in raw.items()}
    if all(l in corrected for l in LABELS):
        return corrected
    return None

def _parser_json(text: str) -> dict | None:
    """Extrait et parse le premier JSON valide trouvé dans la réponse."""
    match = re.search(r'\{[^}]+\}', text, re.DOTALL)
    if not match:
        return None
    try:
        raw = json.loads(match.group())
        return _corriger_cles(raw)
    except (json.JSONDecodeError, ValueError):
        return None


# ─── Prédiction ────────────────────────────────────────────────────────────────

def predire_groq(
    texte: str,
    mode: str = "zero-shot",
    modele_llm: str = "Llama 3.1 8B",
) -> dict | None:
    """
    Classifie une phrase parmi les 7 émotions via Groq.

    Paramètres
    ----------
    texte      : phrase à analyser
    mode       : 'zero-shot' ou 'few-shot'
    modele_llm : clé dans GROQ_MODELS ('Llama 3.1 8B' ou 'Llama 3.3 70B')

    Retourne
    --------
    dict {label: score} avec les vrais scores pour les 7 émotions (somme = 1).
    None si le client n'est pas disponible.
    """
    client = charger_groq()
    if client is None:
        return None

    model_id = GROQ_MODELS.get(modele_llm, "llama-3.1-8b-instant")

    if mode == "few-shot":
        user_content = f"{FEW_SHOT_EXAMPLES}Phrase : \"{texte}\"\n"
    else:
        user_content = f"Phrase : {texte}"

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_content},
            ],
            max_tokens=80,
            temperature=0,
        )
        raw_text = response.choices[0].message.content.strip()
        scores = _parser_json(raw_text)
        if scores:
            return _normaliser(scores)

    except Exception as e:
        print(f"[modele4] Erreur Groq : {e}")

    return {l: round(1 / len(LABELS), 4) for l in LABELS}
