"""
app.py — Master SocialPulse-AI Flask Web Application
=====================================================
Multi-platform sentiment and emotion intelligence suite following the exact architecture:
  • START
  • INPUT DATA SELECTION (Twitter / Reddit / CSV / Unified)
  • DATA COLLECTION
  • UNIFIED DATASET
  • TEXT PREPROCESSING -> CLEANED TEXT
  • PARALLEL BRANCHES:
      - Branch A: TF-IDF FEATURE EXTRACTION -> LINEAR SVC CLASSIFIER -> SENTIMENT PREDICTION (Positive, Negative, Neutral)
      - Branch B: EMOTION ANALYSIS -> EMOTION DETECTION -> EMOTION PREDICTION (8 Plutchik Dimensions)
  • RESULT AGGREGATION
  • INTERACTIVE DASHBOARD & VISUALIZATIONS
  • FINAL REPORT GENERATION & CSV EXPORT
  • END
"""

import os
import io
import csv
import json
import sqlite3
import time
from datetime import datetime
from flask import (Flask, render_template, request, jsonify,
                   session, redirect, url_for, Response)

from data_collector import DataCollector
from pipeline import SocialIntelligencePipeline

# ── App Configuration ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "history.db")
os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "socialpulse-ai-secret-key-2026")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

# ── Initialize Pipeline ──────────────────────────────────────────────
pipeline = SocialIntelligencePipeline()

# In-memory store for fast access, backed by SQLite
RUNS_STORE = {}


def init_db():
    """Initializes local SQLite run history table."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS analysis_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                data_source TEXT,
                query_keyword TEXT,
                total_records INTEGER,
                positive_pct REAL,
                negative_pct REAL,
                neutral_pct REAL,
                dominant_emotion TEXT,
                summary_insights TEXT,
                payload_json TEXT
            )
        """)
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Database init warning: {e}")


def save_run(run_data: dict) -> int:
    """Persists run to store and SQLite, returns run ID."""
    run_id = int(time.time())
    run_data["run_id"] = run_id
    RUNS_STORE[run_id] = run_data
    RUNS_STORE["latest"] = run_data

    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO analysis_runs (
                data_source, query_keyword, total_records,
                positive_pct, negative_pct, neutral_pct,
                dominant_emotion, summary_insights, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            run_data.get("data_source", "Unified"),
            run_data.get("query", ""),
            run_data.get("sentiment_summary", {}).get("total_records", 0),
            run_data.get("sentiment_summary", {}).get("positive_pct", 0),
            run_data.get("sentiment_summary", {}).get("negative_pct", 0),
            run_data.get("sentiment_summary", {}).get("neutral_pct", 0),
            run_data.get("emotion_summary", {}).get("dominant", "trust"),
            run_data.get("genai_insights", {}).get("executive_summary", ""),
            json.dumps(run_data)
        ))
        db_id = cur.lastrowid
        conn.commit()
        conn.close()
        run_data["db_id"] = db_id
    except Exception:
        pass

    return run_id


def get_run(run_id) -> dict | None:
    """Retrieves run details by ID or 'latest'."""
    if run_id in RUNS_STORE:
        return RUNS_STORE[run_id]

    try:
        numeric_id = int(run_id)
        if numeric_id in RUNS_STORE:
            return RUNS_STORE[numeric_id]

        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT payload_json FROM analysis_runs WHERE id = ? ORDER BY id DESC LIMIT 1", (numeric_id,))
        row = cur.fetchone()
        conn.close()
        if row and row[0]:
            data = json.loads(row[0])
            RUNS_STORE[numeric_id] = data
            return data
    except Exception:
        pass

    return RUNS_STORE.get("latest")


init_db()


# ── Dashboard & Navigation Routes ────────────────────────────────────
@app.route("/")
def index():
    user = {"username": session.get("username", "Analyst"), "role": session.get("role", "Lead Analyst")}
    return render_template("index.html", user=user)


@app.route("/login")
def login_page():
    return redirect(url_for("index"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


# ── Pipeline Execution APIs ──────────────────────────────────────────
@app.route("/api/pipeline/run", methods=["POST"])
def run_pipeline():
    """
    Executes the full pipeline for selected data sources (Twitter, Reddit, CSV, or Unified).
    """
    data = request.get_json(force=True) if request.is_json else {}
    sources = data.get("sources", ["all"])
    query = data.get("query", "").strip()

    results = pipeline.run(sources=sources, query=query)
    if "error" in results:
        return jsonify(results), 400

    run_id = save_run(results)
    results["run_id"] = run_id
    return jsonify(results)


@app.route("/api/pipeline/upload_csv", methods=["POST"])
def run_pipeline_csv():
    """
    Parses user-uploaded custom CSV and feeds into Unified Pipeline.
    """
    data = request.get_json(force=True) if request.is_json else {}
    csv_content = data.get("csv_content", "")
    query = data.get("query", "").strip()

    if not csv_content.strip():
        return jsonify({"error": "Empty CSV content provided"}), 400

    try:
        custom_records = DataCollector.parse_csv_upload(csv_content)
        if not custom_records:
            return jsonify({"error": "No valid text records found in CSV"}), 400

        results = pipeline.run(
            sources=["custom_upload"],
            query=query,
            custom_records=custom_records
        )
        if "error" in results:
            return jsonify(results), 400

        run_id = save_run(results)
        results["run_id"] = run_id
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": f"Failed to process CSV: {str(e)}"}), 400


@app.route("/api/pipeline/predict_single", methods=["POST"])
def predict_single_text():
    """
    Live playground API: Single input prediction through Dual Branches.
    """
    data = request.get_json(force=True) if request.is_json else {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Please enter a statement or tweet to analyze."}), 400

    result = pipeline.predict_single(text)
    return jsonify(result)


# ── Executive Report & Export Routes ─────────────────────────────────
@app.route("/report/<run_id>")
def view_report(run_id):
    """Renders comprehensive printable executive report for an analysis run."""
    details = get_run(run_id)
    if not details:
        return "<h2 style='font-family:sans-serif;text-align:center;margin-top:4rem;'>No analysis run available. Please run an analysis from the dashboard first.</h2>", 404

    sent = details.get("sentiment_summary", {})
    emo = details.get("emotion_summary", {})
    genai = details.get("genai_insights", {})
    topics = details.get("topics", [])
    platforms = details.get("trend_data", {}).get("platforms", {})
    records = details.get("records", [])

    topics_html = "".join([f"<span style='background:#1e293b;color:#38bdf8;padding:4px 10px;border-radius:12px;font-size:12px;margin:3px;display:inline-block;'>{t['topic']} ({t['mention_count']})</span>" for t in topics])

    recs_html = "".join([
        f"<div style='background:#0f172a;border-left:4px solid {'#ef4444' if r['priority']=='High' else '#3b82f6'};padding:12px 16px;margin-bottom:12px;border-radius:6px;'>"
        f"<div style='font-weight:bold;color:#f8fafc;'>{r['department']} &bull; <span style='font-size:12px;color:{'#ef4444' if r['priority']=='High' else '#3b82f6'};'>Priority: {r['priority']}</span></div>"
        f"<p style='color:#cbd5e1;font-size:13px;margin:6px 0;'><strong>Issue:</strong> {r['issue']}</p>"
        f"<p style='color:#38bdf8;font-size:13px;margin:4px 0;'><strong>Action:</strong> {r['recommendation']}</p>"
        f"<p style='color:#10b981;font-size:12px;margin:4px 0;'>🎯 {r['expected_impact']}</p>"
        f"</div>"
        for r in genai.get("recommendations", [])
    ])

    rows_html = "".join([
        f"<tr>"
        f"<td style='padding:8px 12px;border-bottom:1px solid #334155;'>{r.get('source')}</td>"
        f"<td style='padding:8px 12px;border-bottom:1px solid #334155;'>{r.get('author')}</td>"
        f"<td style='padding:8px 12px;border-bottom:1px solid #334155;max-width:320px;'>{r.get('text')}</td>"
        f"<td style='padding:8px 12px;border-bottom:1px solid #334155;'><strong style='color:{'#10b981' if r.get('sentiment')=='Positive' else ('#ef4444' if r.get('sentiment')=='Negative' else '#f59e0b')}'>{r.get('sentiment')}</strong></td>"
        f"<td style='padding:8px 12px;border-bottom:1px solid #334155;text-transform:capitalize;'>{r.get('dominant_emotion')}</td>"
        f"</tr>"
        for r in records[:25]
    ])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>SocialPulse-AI — Executive Intelligence Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #020617; color: #f8fafc; padding: 2rem; max-width: 1000px; margin: 0 auto; line-height: 1.5; }}
        .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #334155; padding-bottom: 1rem; margin-bottom: 2rem; }}
        .metrics-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }}
        .metric-card {{ background: #0f172a; border: 1px solid #1e293b; padding: 1rem; border-radius: 8px; text-align: center; }}
        .metric-val {{ font-size: 1.8rem; font-weight: bold; margin-top: 4px; }}
        .section {{ background: #1e293b44; border: 1px solid #334155; padding: 1.5rem; border-radius: 8px; margin-bottom: 2rem; }}
        .btn-print {{ background: #3b82f6; color: white; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; text-decoration: none; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 13px; text-align: left; }}
        th {{ background: #0f172a; padding: 10px 12px; border-bottom: 2px solid #334155; }}
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1 style="margin: 0; color: #38bdf8;">🧠 SocialPulse AI — Executive Intelligence Report</h1>
            <p style="margin: 4px 0 0; color: #94a3b8; font-size: 14px;">Source: {details.get('data_source')} &bull; Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
        </div>
        <div>
            <button onclick="window.print()" class="btn-print">🖨️ Print / Save PDF</button>
            <a href="/" class="btn-print" style="background:#475569;margin-left:8px;">← Dashboard</a>
        </div>
    </div>

    <div class="metrics-grid">
        <div class="metric-card">
            <div style="font-size:12px;color:#94a3b8;">Total Records</div>
            <div class="metric-val">{sent.get('total_records', len(records))}</div>
        </div>
        <div class="metric-card">
            <div style="font-size:12px;color:#94a3b8;">Positive Sentiment</div>
            <div class="metric-val" style="color:#10b981;">{sent.get('positive_pct', 0)}%</div>
        </div>
        <div class="metric-card">
            <div style="font-size:12px;color:#94a3b8;">Negative Sentiment</div>
            <div class="metric-val" style="color:#ef4444;">{sent.get('negative_pct', 0)}%</div>
        </div>
        <div class="metric-card">
            <div style="font-size:12px;color:#94a3b8;">Dominant Emotion</div>
            <div class="metric-val" style="color:#f59e0b;text-transform:capitalize;">{emo.get('dominant', 'trust')}</div>
        </div>
    </div>

    <div class="section">
        <h3 style="margin-top:0;color:#f8fafc;">📋 Executive Synthesis</h3>
        <p style="color:#cbd5e1;font-size:14px;">{genai.get('executive_summary', 'Synthesis complete.')}</p>
        <div style="margin-top:1rem;">
            <strong>Trending Discussion Topics:</strong>
            <div style="margin-top:6px;">{topics_html}</div>
        </div>
    </div>

    <div class="section">
        <h3 style="margin-top:0;color:#f8fafc;">🎯 Strategic Action Recommendations</h3>
        {recs_html}
    </div>

    <div class="section">
        <h3 style="margin-top:0;color:#f8fafc;">📄 Sample Evaluated Records (Top 25)</h3>
        <table>
            <thead>
                <tr>
                    <th>Source</th>
                    <th>Author</th>
                    <th>Text</th>
                    <th>Sentiment</th>
                    <th>Emotion</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
    </div>
</body>
</html>"""
    return html


@app.route("/api/report/export_csv/<run_id>", methods=["GET"])
def export_csv(run_id):
    """Generates and downloads a CSV of the processed records for a run."""
    details = get_run(run_id)
    if not details:
        return "Run not found", 404

    records = details.get("records", [])
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Record ID", "Source", "Author", "Timestamp",
        "Raw Text", "Cleaned Text", "Sentiment", "Confidence",
        "Dominant Emotion"
    ])

    for r in records:
        writer.writerow([
            r.get("id", ""),
            r.get("source", ""),
            r.get("author", ""),
            r.get("timestamp", ""),
            r.get("text", "") or r.get("raw_text", ""),
            r.get("cleaned_text", ""),
            r.get("sentiment", ""),
            r.get("confidence", ""),
            r.get("dominant_emotion", "")
        ])

    csv_data = output.getvalue()
    response = Response(csv_data, mimetype="text/csv")
    response.headers["Content-Disposition"] = f"attachment; filename=SocialPulse_Run_{run_id}_Report.csv"
    return response


# ── System Health & Evaluation Info ───────────────────────────────────
@app.route("/api/evaluation", methods=["GET"])
def evaluation_metrics():
    """Returns model comparison metrics (Accuracy, Precision, Recall, Macro-F1)."""
    metrics_path = os.path.join(BASE_DIR, "models", "evaluation_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"error": "Evaluation metrics not found. Run test_predict.py first."}), 404


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "project": "SocialPulse-AI",
        "version": "2.0.0",
        "data_split": "80% Train / 10% Validation / 10% Test",
        "models": {
            "sentiment_active": pipeline.sentiment_analyzer.active_backend,
            "emotion_active": pipeline.emotion_analyzer.active_backend,
            "sentiment_baseline": "TF-IDF (1, 2) + Calibrated LinearSVC",
            "sentiment_transformer": "Fine-tuned DistilBERT (distilbert-base-uncased)",
            "emotion_classifier": "Fine-tuned DistilBERT 8-Class (with TF-IDF + LinearSVC fallback)"
        },
        "timestamp": datetime.utcnow().isoformat() + "Z"
    })


# ── Entry Point ──────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)
