"""
sentiment_analyzer.py — Dual-Backend Sentiment Prediction Engine
================================================================
Supports:
  1. Fine-tuned DistilBERT Classifier (models/distilbert_sentiment/) for deep contextual understanding
  2. Baseline TF-IDF (1,2 n-grams) + Calibrated LinearSVC (models/sentiment_model.pkl)
Classifies text into: Positive, Negative, Neutral with calibrated confidence & polarity score.
"""

import os
import pickle
import numpy as np
from preprocessing import preprocess_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
DISTILBERT_SENT_DIR = os.path.join(BASE_DIR, "models", "distilbert_sentiment")

LABEL_NAMES_3 = {0: "Negative", 1: "Neutral", 2: "Positive"}


class SentimentAnalyzer:
    """Predicts sentiment polarity (Positive, Negative, Neutral) using DistilBERT or TF-IDF + LinearSVC baseline."""

    def __init__(self, mode: str = "auto"):
        self.mode = mode
        self.baseline_model = None
        self.vectorizer = None
        self.db_model = None
        self.db_tokenizer = None
        self.db_device = None

        # 1. Try loading Fine-tuned DistilBERT if available
        if mode in ("auto", "distilbert") and os.path.isdir(DISTILBERT_SENT_DIR):
            try:
                import torch
                from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

                self.db_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.db_tokenizer = DistilBertTokenizerFast.from_pretrained(DISTILBERT_SENT_DIR)
                self.db_model = DistilBertForSequenceClassification.from_pretrained(DISTILBERT_SENT_DIR).to(self.db_device)
                self.db_model.eval()
            except Exception:
                self.db_model = None
                self.db_tokenizer = None

        # 2. Load Baseline TF-IDF + LinearSVC
        if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    self.baseline_model = pickle.load(f)
                with open(VECTORIZER_PATH, "rb") as f:
                    self.vectorizer = pickle.load(f)
            except Exception:
                self.baseline_model = None
                self.vectorizer = None

    @property
    def active_backend(self) -> str:
        if self.db_model is not None and self.mode != "baseline":
            return "DistilBERT (Fine-tuned)"
        if self.baseline_model is not None:
            return "TF-IDF + LinearSVC (Baseline)"
        return "Lexical Fallback"

    def _map_binary_proba(self, p_neg: float, p_pos: float) -> tuple[str, float, float]:
        score = p_pos - p_neg
        if abs(score) < 0.22:
            return "Neutral", 1.0 - abs(score), score
        if score >= 0:
            return "Positive", p_pos, score
        return "Negative", p_neg, score

    def analyze(self, raw_text: str, cleaned_text: str | None = None) -> dict:
        if not cleaned_text:
            cleaned_text = preprocess_text(raw_text)

        if not (raw_text or "").strip():
            return {
                "sentiment": "Neutral",
                "confidence": 0.50,
                "cleaned_text": "",
                "score": 0.0,
                "model_used": self.active_backend,
            }

        # 1. Fine-tuned DistilBERT Prediction (contextual raw text)
        if self.db_model is not None and self.db_tokenizer is not None and self.mode != "baseline":
            try:
                import torch
                enc = self.db_tokenizer(
                    raw_text, truncation=True, padding=True, max_length=128, return_tensors="pt"
                ).to(self.db_device)
                with torch.no_grad():
                    logits = self.db_model(**enc).logits
                    proba = torch.softmax(logits, dim=-1)[0].cpu().numpy()

                sentiment, confidence, score = self._map_binary_proba(float(proba[0]), float(proba[1]))
                return {
                    "sentiment": sentiment,
                    "confidence": round(confidence, 4),
                    "cleaned_text": cleaned_text,
                    "score": round(score, 4),
                    "model_used": "DistilBERT (Fine-tuned)",
                }
            except Exception:
                pass

        # 2. Baseline TF-IDF + LinearSVC Prediction
        if self.baseline_model is not None and self.vectorizer is not None and cleaned_text.strip():
            try:
                vec = self.vectorizer.transform([cleaned_text])
                proba = self.baseline_model.predict_proba(vec)[0]

                if len(proba) == 2:
                    sentiment, confidence, score = self._map_binary_proba(float(proba[0]), float(proba[1]))
                elif len(proba) == 3:
                    pred_class = int(self.baseline_model.predict(vec)[0])
                    sentiment = LABEL_NAMES_3.get(pred_class, "Neutral")
                    confidence = float(np.max(proba))
                    score = float(proba[2] - proba[0])
                else:
                    pred_class = int(self.baseline_model.predict(vec)[0])
                    sentiment = "Positive" if pred_class == 1 else "Negative"
                    confidence = float(np.max(proba))
                    score = 1.0 if sentiment == "Positive" else -1.0

                return {
                    "sentiment": sentiment,
                    "confidence": round(confidence, 4),
                    "cleaned_text": cleaned_text,
                    "score": round(score, 4),
                    "model_used": "TF-IDF + LinearSVC (Baseline)",
                }
            except Exception:
                pass

        # 3. Lexical Fallback
        words = cleaned_text.split()
        pos_words = {"good", "great", "love", "amazing", "excellent", "fast", "awesome", "perfect", "happy", "joy", "thank"}
        neg_words = {"bad", "terrible", "awful", "worst", "hate", "slow", "broken", "useless", "sad", "angry", "fear"}
        pos_count = sum(1 for w in words if w in pos_words or (w.startswith("not_") and w[4:] in neg_words))
        neg_count = sum(1 for w in words if w in neg_words or (w.startswith("not_") and w[4:] in pos_words))
        total = pos_count + neg_count
        if total == 0:
            return {"sentiment": "Neutral", "confidence": 0.60, "cleaned_text": cleaned_text, "score": 0.0, "model_used": "Lexical Fallback"}

        score = (pos_count - neg_count) / total
        sentiment = "Positive" if score > 0.15 else ("Negative" if score < -0.15 else "Neutral")
        conf = 0.55 + 0.45 * abs(score) if sentiment != "Neutral" else 0.60
        return {
            "sentiment": sentiment,
            "confidence": round(conf, 4),
            "cleaned_text": cleaned_text,
            "score": round(score, 4),
            "model_used": "Lexical Fallback",
        }
