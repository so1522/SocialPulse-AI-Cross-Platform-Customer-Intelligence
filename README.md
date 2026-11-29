# 🧠 SocialPulse-AI — Multi-Platform Sentiment & Emotion Intelligence Suite

**SocialPulse-AI** is an NLP and Machine Learning social intelligence platform designed to process, classify, and visualize multi-source customer feedback and discussions across **Twitter**, **Reddit**, and **Custom CSV uploads**.

---

## 🚀 Key Architecture Upgrades (v2.0)

1. **Sentiment Analysis (Baseline vs. Transformer)**:
   - **Baseline**: `TF-IDF (1, 2 n-grams) + Calibrated LinearSVC` (`models/sentiment_model.pkl`).
   - **Contextual Transformer**: Fine-tuned **DistilBERT** (`distilbert-base-uncased` $\rightarrow$ `models/distilbert_sentiment/`) for deep contextual understanding.
2. **8-Class Emotion Detection (DistilBERT + ML Fallback)**:
   - Replaced pure lexicon matching with a fine-tuned **DistilBERT 8-class emotion classifier** (`models/distilbert_emotion/`), backed by a trained **TF-IDF + LinearSVC 8-class classifier** (`models/emotion_model.pkl`) on CPU-only environments.
3. **Consistent 8-Class Emotion Mapping (`unified_emotions_v1.0.0.csv`)**:
   - All 13 source emotion labels across 65,004 records are consistently mapped to Plutchik's 8 core emotions:
     - `joy` $\leftarrow$ `joy`, `love`
     - `sadness` $\leftarrow$ `sadness`, `shame`, `guilt`, `pessimism`
     - `anger` $\leftarrow$ `anger`
     - `fear` $\leftarrow$ `fear`
     - `surprise` $\leftarrow$ `surprise`
     - `disgust` $\leftarrow$ `disgust`
     - `anticipation` $\leftarrow$ `anticipation`, `optimism`
     - `trust` $\leftarrow$ `trust`
4. **Rigorous Data Splitting**:
   - Stratified **80% Training** (52,003) / **10% Validation** (6,500) / **10% Testing** (6,501).
5. **Comprehensive Evaluation**:
   - Compares **Accuracy**, **Precision (Macro)**, **Recall (Macro)**, and **Macro-F1 Score** across models in `test_predict.py` and `/api/evaluation`.

---

## 🗂️ Project Structure

```
SocialPulse-AI/
│
├── app.py                     # Master Flask web application & REST APIs (/api/evaluation, /health)
├── pipeline.py                # Dual-branch orchestration (Sentiment + 8-Class Emotion + Aggregation)
├── data_collector.py          # Unified Emotions dataset ingestion & custom CSV parsing
├── preprocessing.py           # NLP text cleaning, contraction & slang expansion, lemmatizer
├── sentiment_analyzer.py      # Dual-backend Sentiment Engine (DistilBERT + TF-IDF LinearSVC baseline)
├── emotion_analyzer.py        # 8-Class Emotion Classifier (DistilBERT + TF-IDF LinearSVC fallback)
├── aggregator.py              # Aggregation layer, topic clustering, trend benchmarks & GenAI insights
│
├── train_on_real_datasets.py  # 80/10/10 split training script (Baselines + --distilbert fine-tuning)
├── test_predict.py            # Model comparison suite (Accuracy, Precision, Recall, Macro-F1)
│
├── models/
│   ├── sentiment_model.pkl    # Baseline TF-IDF + Calibrated LinearSVC sentiment model
│   ├── tfidf_vectorizer.pkl   # Pre-trained (1, 2) n-gram TF-IDF vectorizer
│   ├── emotion_model.pkl      # Trained 8-class TF-IDF + Calibrated LinearSVC emotion model
│   ├── emotion_vectorizer.pkl # Pre-trained 8-class emotion TF-IDF vectorizer
│   ├── goemotions_lexicon.json# Lexicon backup extracted from 80% training split
│   ├── evaluation_metrics.json# Saved Accuracy, Precision, Recall, Macro-F1 comparison
│   ├── distilbert_sentiment/  # (Created when trained with --distilbert)
│   └── distilbert_emotion/    # (Created when trained with --distilbert)
│
├── data/
│   └── datasets/
│       └── unified_emotions_v1.0.0.csv
│
├── templates/
│   └── index.html             # Interactive dashboard interface
│
├── static/
│   ├── style.css              # Dashboard UI stylesheet
│   └── script.js              # Frontend application logic & Chart.js visualizations
│
├── requirements.txt           # Python dependencies (including torch, transformers, accelerate)
├── README.md                  # Documentation
└── .gitignore                 # Ignore rules
```

---

