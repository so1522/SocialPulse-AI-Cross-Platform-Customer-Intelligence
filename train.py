"""
train_on_real_datasets.py — Model Training Pipeline (Baseline & DistilBERT)
=============================================================================
Dataset: data/datasets/unified_emotions_v1.0.0.csv (65,004 samples)
Data Split: 80% Training | 10% Validation | 10% Testing (Stratified)

Models Trained:
  1. Sentiment Analysis:
     - Baseline: TF-IDF (1, 2 n-grams) + Calibrated LinearSVC -> models/sentiment_model.pkl
     - Transformer (optional via --distilbert or auto if GPU+torch available):
       Fine-tuned DistilBERT (distilbert-base-uncased) -> models/distilbert_sentiment/
  2. Emotion Detection (8-Class Consistent Mapping):
     - Transformer: Fine-tuned DistilBERT 8-class classifier -> models/distilbert_emotion/
     - Baseline ML fallback: TF-IDF + Calibrated LinearSVC 8-class -> models/emotion_model.pkl
     - Lexicon reference -> models/goemotions_lexicon.json
"""

import os
import sys
import json
import pickle
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from preprocessing import preprocess_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASET_PATH = os.path.join(BASE_DIR, "data", "datasets", "unified_emotions_v1.0.0.csv")
os.makedirs(MODELS_DIR, exist_ok=True)

# Consistent 13 -> 8 Plutchik Emotion Mapping
EMOTION_CATEGORIES = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "anticipation", "trust"]
EMOTION_TO_8 = {
    "joy": "joy",
    "love": "joy",
    "sadness": "sadness",
    "shame": "sadness",
    "guilt": "sadness",
    "pessimism": "sadness",
    "anger": "anger",
    "fear": "fear",
    "surprise": "surprise",
    "disgust": "disgust",
    "anticipation": "anticipation",
    "optimism": "anticipation",
    "trust": "trust",
}
EMO_LABEL2ID = {label: idx for idx, label in enumerate(EMOTION_CATEGORIES)}
EMO_ID2LABEL = {idx: label for idx, label in enumerate(EMOTION_CATEGORIES)}

SENT_LABEL_MAP = {"negative": 0, "positive": 1}


def compute_metrics_dict(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }


def load_and_split_dataset():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH).dropna(subset=["text", "sentiment", "emotion"]).reset_index(drop=True)
    df["sent_label"] = df["sentiment"].str.lower().str.strip().map(SENT_LABEL_MAP)
    df["emotion_8"] = df["emotion"].str.lower().str.strip().map(EMOTION_TO_8)
    df = df.dropna(subset=["sent_label", "emotion_8"]).reset_index(drop=True)
    df["sent_label"] = df["sent_label"].astype(int)
    df["emo_label"] = df["emotion_8"].map(EMO_LABEL2ID).astype(int)

    # Create combined stratification key so both sentiment and 8-class emotion stay balanced
    strat_key = df["sent_label"].astype(str) + "_" + df["emo_label"].astype(str)

    # 80% Train, 20% Temp
    train_df, temp_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=strat_key
    )
    # Split 20% Temp into 10% Validation and 10% Test
    temp_strat = temp_df["sent_label"].astype(str) + "_" + temp_df["emo_label"].astype(str)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_strat
    )

    print(f"Dataset loaded: {len(df):,} total rows")
    print(f"Split -> Train: {len(train_df):,} (80%) | Val: {len(val_df):,} (10%) | Test: {len(test_df):,} (10%)")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def train_tfidf_baselines(train_df, val_df, test_df) -> dict:
    print("\n" + "=" * 70)
    print("1. Training TF-IDF + LinearSVC Baselines (Sentiment & 8-Class Emotion)")
    print("=" * 70)

    X_train_clean = [preprocess_text(t) for t in train_df["text"].astype(str)]
    X_val_clean = [preprocess_text(t) for t in val_df["text"].astype(str)]
    X_test_clean = [preprocess_text(t) for t in test_df["text"].astype(str)]

    # --- A. Sentiment Baseline ---
    sent_vec = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_tr_s = sent_vec.fit_transform(X_train_clean)
    X_va_s = sent_vec.transform(X_val_clean)
    X_te_s = sent_vec.transform(X_test_clean)

    sent_clf = CalibratedClassifierCV(
        LinearSVC(C=1.0, max_iter=3000, class_weight="balanced", random_state=42), cv=3
    )
    sent_clf.fit(X_tr_s, train_df["sent_label"].values)

    val_pred_s = sent_clf.predict(X_va_s)
    test_pred_s = sent_clf.predict(X_te_s)
    sent_val_m = compute_metrics_dict(val_df["sent_label"].values, val_pred_s)
    sent_test_m = compute_metrics_dict(test_df["sent_label"].values, test_pred_s)

    print(f"Sentiment Baseline Val  -> Acc: {sent_val_m['accuracy']*100:.2f}% | Macro-F1: {sent_val_m['macro_f1']*100:.2f}%")
    print(f"Sentiment Baseline Test -> Acc: {sent_test_m['accuracy']*100:.2f}% | Macro-F1: {sent_test_m['macro_f1']*100:.2f}%")
    print(classification_report(test_df["sent_label"].values, test_pred_s, target_names=["Negative", "Positive"]))

    with open(os.path.join(MODELS_DIR, "sentiment_model.pkl"), "wb") as f:
        pickle.dump(sent_clf, f)
    with open(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(sent_vec, f)

    # --- B. 8-Class Emotion Baseline ---
    emo_vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_tr_e = emo_vec.fit_transform(X_train_clean)
    X_va_e = emo_vec.transform(X_val_clean)
    X_te_e = emo_vec.transform(X_test_clean)

    emo_clf = CalibratedClassifierCV(
        LinearSVC(C=1.0, max_iter=3000, class_weight="balanced", random_state=42), cv=3
    )
    emo_clf.fit(X_tr_e, train_df["emo_label"].values)

    val_pred_e = emo_clf.predict(X_va_e)
    test_pred_e = emo_clf.predict(X_te_e)
    emo_val_m = compute_metrics_dict(val_df["emo_label"].values, val_pred_e)
    emo_test_m = compute_metrics_dict(test_df["emo_label"].values, test_pred_e)

    print(f"Emotion Baseline Val    -> Acc: {emo_val_m['accuracy']*100:.2f}% | Macro-F1: {emo_val_m['macro_f1']*100:.2f}%")
    print(f"Emotion Baseline Test   -> Acc: {emo_test_m['accuracy']*100:.2f}% | Macro-F1: {emo_test_m['macro_f1']*100:.2f}%")
    print(classification_report(test_df["emo_label"].values, test_pred_e, target_names=EMOTION_CATEGORIES))

    with open(os.path.join(MODELS_DIR, "emotion_model.pkl"), "wb") as f:
        pickle.dump(emo_clf, f)
    with open(os.path.join(MODELS_DIR, "emotion_vectorizer.pkl"), "wb") as f:
        pickle.dump(emo_vec, f)

    # --- C. Lexicon reference ---
    emotion_lexicon = {}
    train_df_copy = train_df.copy()
    train_df_copy["clean_text"] = X_train_clean
    for emo in EMOTION_CATEGORIES:
        sub = train_df_copy[train_df_copy["emotion_8"] == emo]
        wc = {}
        for txt in sub["clean_text"]:
            for w in txt.split():
                if len(w) > 3 and not w.startswith("not_"):
                    wc[w] = wc.get(w, 0) + 1
        emotion_lexicon[emo] = [w for w, _ in sorted(wc.items(), key=lambda x: x[1], reverse=True)[:150]]

    with open(os.path.join(MODELS_DIR, "goemotions_lexicon.json"), "w", encoding="utf-8") as f:
        json.dump(emotion_lexicon, f, indent=2)

    return {
        "sentiment_baseline": {"validation": sent_val_m, "test": sent_test_m},
        "emotion_baseline": {"validation": emo_val_m, "test": emo_test_m},
    }


def train_distilbert_models(train_df, val_df, test_df, epochs: int = 3, batch_size: int = 32, max_samples: int | None = None):
    """Fine-tunes DistilBERT for 2-class Sentiment and 8-class Emotion classification."""
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            DistilBertTokenizerFast,
            DistilBertForSequenceClassification,
            Trainer,
            TrainingArguments,
        )
    except ImportError as e:
        print(f"\n⚠️ Skipping DistilBERT fine-tuning: PyTorch/Transformers not installed ({e}).")
        print("   Install with: pip install torch transformers accelerate")
        return {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n" + "=" * 70)
    print(f"2. Fine-Tuning DistilBERT Models on device: {device.upper()}")
    print("=" * 70)

    if max_samples:
        train_df = train_df.sample(n=min(max_samples, len(train_df)), random_state=42)
        val_df = val_df.sample(n=min(max(200, max_samples // 8), len(val_df)), random_state=42)
        test_df = test_df.sample(n=min(max(200, max_samples // 8), len(test_df)), random_state=42)

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    class TextClsDataset(Dataset):
        def __init__(self, texts, labels):
            self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=128)
            self.labels = labels

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

        def __len__(self):
            return len(self.labels)

    def hf_compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return compute_metrics_dict(labels, preds)

    results = {}

    # --- A. DistilBERT Sentiment (2-class) ---
    print("\nTraining DistilBERT Sentiment Classifier (Negative / Positive)...")
    s_tr_ds = TextClsDataset(train_df["text"].astype(str).tolist(), train_df["sent_label"].tolist())
    s_va_ds = TextClsDataset(val_df["text"].astype(str).tolist(), val_df["sent_label"].tolist())
    s_te_ds = TextClsDataset(test_df["text"].astype(str).tolist(), test_df["sent_label"].tolist())

    sent_out_dir = os.path.join(MODELS_DIR, "distilbert_sentiment")
    sent_model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
        id2label={0: "Negative", 1: "Positive"},
        label2id={"Negative": 0, "Positive": 1},
    )

    sent_args = TrainingArguments(
        output_dir=os.path.join(MODELS_DIR, "tmp_distilbert_sent"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=100,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    sent_trainer = Trainer(
        model=sent_model,
        args=sent_args,
        train_dataset=s_tr_ds,
        eval_dataset=s_va_ds,
        compute_metrics=hf_compute_metrics,
    )
    sent_trainer.train()
    s_val_res = sent_trainer.evaluate(s_va_ds)
    s_test_res = sent_trainer.evaluate(s_te_ds)

    sent_model.save_pretrained(sent_out_dir)
    tokenizer.save_pretrained(sent_out_dir)
    results["sentiment_distilbert"] = {
        "validation": {k.replace("eval_", ""): round(v, 4) for k, v in s_val_res.items() if k.startswith("eval_")},
        "test": {k.replace("eval_", ""): round(v, 4) for k, v in s_test_res.items() if k.startswith("eval_")},
    }
    print(f"Saved DistilBERT Sentiment -> {sent_out_dir}")

    # --- B. DistilBERT 8-Class Emotion ---
    print("\nTraining DistilBERT 8-Class Emotion Classifier...")
    e_tr_ds = TextClsDataset(train_df["text"].astype(str).tolist(), train_df["emo_label"].tolist())
    e_va_ds = TextClsDataset(val_df["text"].astype(str).tolist(), val_df["emo_label"].tolist())
    e_te_ds = TextClsDataset(test_df["text"].astype(str).tolist(), test_df["emo_label"].tolist())

    emo_out_dir = os.path.join(MODELS_DIR, "distilbert_emotion")
    emo_model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(EMOTION_CATEGORIES),
        id2label=EMO_ID2LABEL,
        label2id=EMO_LABEL2ID,
    )

    emo_args = TrainingArguments(
        output_dir=os.path.join(MODELS_DIR, "tmp_distilbert_emo"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=100,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    emo_trainer = Trainer(
        model=emo_model,
        args=emo_args,
        train_dataset=e_tr_ds,
        eval_dataset=e_va_ds,
        compute_metrics=hf_compute_metrics,
    )
    emo_trainer.train()
    e_val_res = emo_trainer.evaluate(e_va_ds)
    e_test_res = emo_trainer.evaluate(e_te_ds)

    emo_model.save_pretrained(emo_out_dir)
    tokenizer.save_pretrained(emo_out_dir)
    results["emotion_distilbert"] = {
        "validation": {k.replace("eval_", ""): round(v, 4) for k, v in e_val_res.items() if k.startswith("eval_")},
        "test": {k.replace("eval_", ""): round(v, 4) for k, v in e_test_res.items() if k.startswith("eval_")},
    }
    print(f"Saved DistilBERT 8-Class Emotion -> {emo_out_dir}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train SocialPulse-AI Baseline & DistilBERT models")
    parser.add_argument("--distilbert", action="store_true", help="Fine-tune DistilBERT sentiment & 8-class emotion models")
    parser.add_argument("--epochs", type=int, default=3, help="Epochs for DistilBERT fine-tuning")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for DistilBERT")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on training samples for quick DistilBERT runs")
    args = parser.parse_args()

    train_df, val_df, test_df = load_and_split_dataset()
    metrics = train_tfidf_baselines(train_df, val_df, test_df)

    if args.distilbert:
        db_metrics = train_distilbert_models(
            train_df, val_df, test_df,
            epochs=args.epochs, batch_size=args.batch_size, max_samples=args.max_samples
        )
        metrics.update(db_metrics)

    metrics_path = os.path.join(MODELS_DIR, "evaluation_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved evaluation summary to {metrics_path}")


if __name__ == "__main__":
    main()
