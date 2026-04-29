from pathlib import Path
from typing import Dict

import json
import numpy as np
import torch

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = Path("models/camembert")
LABELS_CONFIG_PATH = MODEL_DIR / "labels_config.json"
MAX_LENGTH = 128


class PredictionRequest(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    texte: str
    emotion_predite: str
    score_tristesse: float
    scores: Dict[str, float]


app = FastAPI(title="API CamemBERT - Détection des émotions")


def load_labels_config():
    with open(LABELS_CONFIG_PATH, "r", encoding="utf-8") as file:
        labels_config = json.load(file)

    label_names = labels_config["label_names"]
    id2label = {int(key): value for key, value in labels_config["id2label"].items()}
    tristesse_id = labels_config["tristesse_id"]

    return label_names, id2label, tristesse_id


label_names, id2label, TRISTESSE_ID = load_labels_config()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
model.to(device)
model.eval()


@app.get("/")
def read_root():
    return {
        "message": "API CamemBERT active",
        "model_dir": str(MODEL_DIR),
        "device": str(device),
        "labels": label_names,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_emotion(request: PredictionRequest):
    text = request.text.strip()

    if not text:
        raise ValueError("Le texte fourni est vide.")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
    predicted_id = int(np.argmax(probabilities))
    predicted_label = id2label[predicted_id]

    scores = {
        id2label[idx]: float(probabilities[idx])
        for idx in range(len(label_names))
    }

    return {
        "texte": text,
        "emotion_predite": predicted_label,
        "score_tristesse": float(probabilities[TRISTESSE_ID]),
        "scores": scores,
    }
