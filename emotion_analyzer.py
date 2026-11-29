"""
emotion_analyzer.py — 8-Class Emotion Classifier (DistilBERT + ML Fallback)
===========================================================================
Replaces pure lexicon matching with a trained 8-class emotion classifier:
  1. Primary: Fine-tuned DistilBERT 8-class emotion classifier (models/distilbert_emotion/)
  2. ML Fallback: Trained TF-IDF + Calibrated LinearSVC 8-class model (models/emotion_model.pkl)
  3. Last-resort Lexicon fallback: models/goemotions_lexicon.json

8 Consistent Plutchik Emotion Categories:
  joy, sadness, anger, fear, surprise, disgust, anticipation, trust
"""

import os
import json
import re
import pickle
from collections import defaultdict
from preprocessing import preprocess_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DISTILBERT_EMO_DIR = os.path.join(BASE_DIR, "models", "distilbert_emotion")
EMO_MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_model.pkl")
EMO_VEC_PATH = os.path.join(BASE_DIR, "models", "emotion_vectorizer.pkl")
LEXICON_PATH = os.path.join(BASE_DIR, "models", "goemotions_lexicon.json")

EMOTION_KEYS = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "anticipation", "trust"]


class EmotionAnalyzer:
    """Computes an 8-class emotion probability vector using fine-tuned DistilBERT or trained 8-class ML model."""

    def __init__(self, mode: str = "auto"):
        self.mode = mode
        self.db_model = None
        self.db_tokenizer = None
        self.db_device = None
        self.ml_model = None
        self.ml_vectorizer = None
        self.lexicon = defaultdict(set)

        # 1. Primary: Fine-tuned DistilBERT 8-Class Emotion Classifier
        if mode in ("auto", "distilbert") and os.path.isdir(DISTILBERT_EMO_DIR):
            try:
                import torch
                from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

                self.db_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.db_tokenizer = DistilBertTokenizerFast.from_pretrained(DISTILBERT_EMO_DIR)
                self.db_model = DistilBertForSequenceClassification.from_pretrained(DISTILBERT_EMO_DIR).to(self.db_device)
                self.db_model.eval()
            except Exception:
                self.db_model = None
                self.db_tokenizer = None

        # 2. Trained 8-Class TF-IDF + LinearSVC Fallback
        if os.path.exists(EMO_MODEL_PATH) and os.path.exists(EMO_VEC_PATH):
            try:
                with open(EMO_MODEL_PATH, "rb") as f:
                    self.ml_model = pickle.load(f)
                with open(EMO_VEC_PATH, "rb") as f:
                    self.ml_vectorizer = pickle.load(f)
            except Exception:
                self.ml_model = None
                self.ml_vectorizer = None

        # 3. Lexicon backup
        if os.path.exists(LEXICON_PATH):
            try:
                with open(LEXICON_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        if k in EMOTION_KEYS:
                            self.lexicon[k].update(v)
            except Exception:
                pass

    @property
    def active_backend(self) -> str:
        if self.db_model is not None and self.mode != "baseline":
            return "DistilBERT 8-Class (Fine-tuned)"
        if self.ml_model is not None:
            return "TF-IDF + LinearSVC 8-Class"
        return "Lexicon Fallback"

    def analyze(self, raw_text: str) -> dict:
        text = (raw_text or "").strip()
        if not text:
            return {
                "dominant_emotion": "trust",
                "emotions": {e: 0.125 for e in EMOTION_KEYS},
                "model_used": self.active_backend,
            }

        # 1. Fine-tuned DistilBERT 8-Class Prediction
        if self.db_model is not None and self.db_tokenizer is not None and self.mode != "baseline":
            try:
                import torch
                enc = self.db_tokenizer(
                    text, truncation=True, padding=True, max_length=128, return_tensors="pt"
                ).to(self.db_device)
                with torch.no_grad():
                    logits = self.db_model(**enc).logits
                    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

                emotions = {EMOTION_KEYS[i]: round(float(probs[i]), 4) for i in range(len(EMOTION_KEYS))}
                dominant = max(emotions, key=emotions.get)
                return {
                    "dominant_emotion": dominant,
                    "emotions": emotions,
                    "model_used": "DistilBERT 8-Class (Fine-tuned)",
                }
            except Exception:
                pass

        # 2. Trained 8-Class TF-IDF + LinearSVC Prediction
        cleaned = preprocess_text(text)
        if self.ml_model is not None and self.ml_vectorizer is not None and cleaned.strip():
            try:
                vec = self.ml_vectorizer.transform([cleaned])
                probs = self.ml_model.predict_proba(vec)[0]
                emotions = {EMOTION_KEYS[i]: round(float(probs[i]), 4) for i in range(len(EMOTION_KEYS))}
                dominant = max(emotions, key=emotions.get)
                return {
                    "dominant_emotion": dominant,
                    "emotions": emotions,
                    "model_used": "TF-IDF + LinearSVC 8-Class",
                }
            except Exception:
                pass

        # 3. Lexicon Fallback
        words = set(re.findall(r"\b[a-z]{3,}\b", f"{text.lower()} {cleaned}"))
        counts = {e: float(len(words.intersection(self.lexicon.get(e, set())))) for e in EMOTION_KEYS}
        total = sum(counts.values())
        if total > 0:
            emotions = {e: round(counts[e] / total, 4) for e in EMOTION_KEYS}
            dominant = max(emotions, key=emotions.get)
        else:
            emotions = {e: 0.125 for e in EMOTION_KEYS}
            dominant = "trust"

        return {
            "dominant_emotion": dominant,
            "emotions": emotions,
            "model_used": "Lexicon Fallback",
        }
