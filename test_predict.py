"""
test_predict.py — Model Evaluation & Comparison Suite
======================================================
Evaluates models on the exact 80% / 10% / 10% stratified split of unified_emotions_v1.0.0.csv:
  • Compares Accuracy, Precision (Macro), Recall (Macro), and Macro-F1 Score
  • Evaluates Baseline TF-IDF + LinearSVC vs Fine-tuned DistilBERT (if available)
  • Evaluates 8-Class Emotion Classifier (DistilBERT / LinearSVC fallback)
  • Saves confusion_matrix.png and models/evaluation_metrics.json
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from preprocessing import preprocess_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASET_PATH = os.path.join(BASE_DIR, "data", "datasets", "unified_emotions_v1.0.0.csv")

EMOTION_CATEGORIES = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "anticipation", "trust"]
EMOTION_TO_8 = {
    "joy": "joy", "love": "joy",
    "sadness": "sadness", "shame": "sadness", "guilt": "sadness", "pessimism": "sadness",
    "anger": "anger",
    "fear": "fear",
    "surprise": "surprise",
    "disgust": "disgust",
    "anticipation": "anticipation", "optimism": "anticipation",
    "trust": "trust",
}
EMO_LABEL2ID = {label: idx for idx, label in enumerate(EMOTION_CATEGORIES)}
SENT_LABEL_MAP = {"negative": 0, "positive": 1}


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def evaluate_distilbert_dir(model_dir: str, texts: list[str], batch_size: int = 64) -> np.ndarray | None:
    if not os.path.isdir(model_dir):
        return None
    try:
        import torch
        from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
    except ImportError:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(batch_texts, truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
            logits = model(**enc).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
    return np.array(preds)


def main():
    if not os.path.exists(DATASET_PATH):
        print("❌ Dataset not found at", DATASET_PATH)
        return

    df = pd.read_csv(DATASET_PATH).dropna(subset=["text", "sentiment", "emotion"]).reset_index(drop=True)
    df["sent_label"] = df["sentiment"].str.lower().str.strip().map(SENT_LABEL_MAP)
    df["emotion_8"] = df["emotion"].str.lower().str.strip().map(EMOTION_TO_8)
    df = df.dropna(subset=["sent_label", "emotion_8"]).reset_index(drop=True)
    df["sent_label"] = df["sent_label"].astype(int)
    df["emo_label"] = df["emotion_8"].map(EMO_LABEL2ID).astype(int)

    strat_key = df["sent_label"].astype(str) + "_" + df["emo_label"].astype(str)
    _, temp_df = train_test_split(df, test_size=0.20, random_state=42, stratify=strat_key)
    temp_strat = temp_df["sent_label"].astype(str) + "_" + temp_df["emo_label"].astype(str)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_strat)

    X_test_raw = test_df["text"].astype(str).tolist()
    X_test_clean = [preprocess_text(t) for t in X_test_raw]
    y_test_sent = test_df["sent_label"].values
    y_test_emo = test_df["emo_label"].values

    comparison_rows = []
    results_json = {"split": {"train": "80%", "validation": "10%", "test": "10%", "test_samples": len(test_df)}}

    # 1. Baseline Sentiment (TF-IDF + LinearSVC)
    sent_model_path = os.path.join(MODELS_DIR, "sentiment_model.pkl")
    sent_vec_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    if os.path.exists(sent_model_path) and os.path.exists(sent_vec_path):
        sent_model = pickle.load(open(sent_model_path, "rb"))
        sent_vec = pickle.load(open(sent_vec_path, "rb"))
        y_pred_sent_base = sent_model.predict(sent_vec.transform(X_test_clean))
        m_sb = compute_metrics(y_test_sent, y_pred_sent_base)
        comparison_rows.append({"Task": "Sentiment (2-Class)", "Model": "TF-IDF + LinearSVC (Baseline)", **m_sb})
        results_json["sentiment_baseline"] = m_sb
    else:
        y_pred_sent_base = None

    # 2. Fine-tuned DistilBERT Sentiment
    db_sent_preds = evaluate_distilbert_dir(os.path.join(MODELS_DIR, "distilbert_sentiment"), X_test_raw)
    if db_sent_preds is not None:
        m_sd = compute_metrics(y_test_sent, db_sent_preds)
        comparison_rows.append({"Task": "Sentiment (2-Class)", "Model": "DistilBERT (Fine-tuned)", **m_sd})
        results_json["sentiment_distilbert"] = m_sd

    # 3. 8-Class Emotion Baseline (TF-IDF + LinearSVC)
    emo_model_path = os.path.join(MODELS_DIR, "emotion_model.pkl")
    emo_vec_path = os.path.join(MODELS_DIR, "emotion_vectorizer.pkl")
    if os.path.exists(emo_model_path) and os.path.exists(emo_vec_path):
        emo_model = pickle.load(open(emo_model_path, "rb"))
        emo_vec = pickle.load(open(emo_vec_path, "rb"))
        y_pred_emo_base = emo_model.predict(emo_vec.transform(X_test_clean))
        m_eb = compute_metrics(y_test_emo, y_pred_emo_base)
        comparison_rows.append({"Task": "Emotion (8-Class)", "Model": "TF-IDF + LinearSVC (Baseline)", **m_eb})
        results_json["emotion_baseline"] = m_eb
    else:
        y_pred_emo_base = None

    # 4. Fine-tuned DistilBERT 8-Class Emotion
    db_emo_preds = evaluate_distilbert_dir(os.path.join(MODELS_DIR, "distilbert_emotion"), X_test_raw)
    if db_emo_preds is not None:
        m_ed = compute_metrics(y_test_emo, db_emo_preds)
        comparison_rows.append({"Task": "Emotion (8-Class)", "Model": "DistilBERT (Fine-tuned)", **m_ed})
        results_json["emotion_distilbert"] = m_ed

    print("\n" + "=" * 82)
    print(f"MODEL EVALUATION COMPARISON (10% Hold-Out Test Split: {len(test_df):,} samples)")
    print("=" * 82)
    if comparison_rows:
        comp_df = pd.DataFrame(comparison_rows)
        print(comp_df.to_string(index=False))

    if y_pred_sent_base is not None:
        print("\n--- Sentiment Baseline Classification Report ---")
        print(classification_report(y_test_sent, y_pred_sent_base, target_names=["Negative", "Positive"]))

    best_emo_preds = db_emo_preds if db_emo_preds is not None else y_pred_emo_base
    if best_emo_preds is not None:
        emo_title = "DistilBERT 8-Class Emotion" if db_emo_preds is not None else "8-Class Emotion Baseline"
        print(f"\n--- {emo_title} Classification Report ---")
        print(classification_report(y_test_emo, best_emo_preds, target_names=EMOTION_CATEGORIES))

    with open(os.path.join(MODELS_DIR, "evaluation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2)

    # Plot Confusion Matrices (Raw Counts + Normalized)
    try:
        sent_preds_plot = db_sent_preds if db_sent_preds is not None else y_pred_sent_base
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        if sent_preds_plot is not None:
            cm_s_counts = confusion_matrix(y_test_sent, sent_preds_plot)
            ConfusionMatrixDisplay(cm_s_counts, display_labels=["Negative", "Positive"]).plot(
                ax=axes[0, 0], cmap="Blues", colorbar=False, values_format="d"
            )
            axes[0, 0].set_title("Sentiment Confusion Matrix (Counts)", fontweight="bold")

            cm_s_norm = confusion_matrix(y_test_sent, sent_preds_plot, normalize="true")
            ConfusionMatrixDisplay(cm_s_norm, display_labels=["Negative", "Positive"]).plot(
                ax=axes[0, 1], cmap="Blues", colorbar=False, values_format=".2f"
            )
            axes[0, 1].set_title("Sentiment Confusion Matrix (Normalized)", fontweight="bold")

        if best_emo_preds is not None:
            cm_e_counts = confusion_matrix(y_test_emo, best_emo_preds)
            ConfusionMatrixDisplay(cm_e_counts, display_labels=EMOTION_CATEGORIES).plot(
                ax=axes[1, 0], cmap="Purples", colorbar=False, values_format="d", xticks_rotation=35
            )
            axes[1, 0].set_title("8-Class Emotion Confusion Matrix (Counts)", fontweight="bold")

            cm_e_norm = confusion_matrix(y_test_emo, best_emo_preds, normalize="true")
            ConfusionMatrixDisplay(cm_e_norm, display_labels=EMOTION_CATEGORIES).plot(
                ax=axes[1, 1], cmap="Purples", colorbar=False, values_format=".2f", xticks_rotation=35
            )
            axes[1, 1].set_title("8-Class Emotion Confusion Matrix (Normalized)", fontweight="bold")

        plt.tight_layout()
        plt.savefig(os.path.join(BASE_DIR, "confusion_matrix.png"), dpi=150)
        print("\n✅ Saved confusion_matrix.png & models/evaluation_metrics.json")
    except Exception as e:
        print(f"Note: Could not save confusion matrix plot ({e})")


if __name__ == "__main__":
    main()