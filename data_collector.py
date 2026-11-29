"""
data_collector.py — Unified Emotions Dataset Ingestion Engine
=============================================================
Ingests and normalizes records from:
  1. unified_emotions_v1.0.0.csv (65,004 authentic emotional & sentiment texts)
  2. Custom CSV uploads (user uploaded dataset files)
"""

import os
import csv
import io
import random
from datetime import datetime, timedelta
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "datasets", "unified_emotions_v1.0.0.csv")

_CACHED_DF = None


def _get_dataset_df() -> pd.DataFrame | None:
    global _CACHED_DF
    if _CACHED_DF is not None:
        return _CACHED_DF
    if os.path.exists(DATASET_PATH):
        try:
            df = pd.read_csv(DATASET_PATH).dropna(subset=["text", "sentiment", "emotion"]).reset_index(drop=True)
            _CACHED_DF = df
            return _CACHED_DF
        except Exception:
            return None
    return None


class DataCollector:
    """Collects, integrates, and normalizes social feeds from unified_emotions_v1.0.0.csv."""

    @staticmethod
    def load_twitter_feed(limit: int = 40, query: str = "") -> list[dict]:
        """Samples authentic records from unified_emotions_v1.0.0.csv as Twitter stream."""
        df = _get_dataset_df()
        if df is None or df.empty:
            return []

        if query:
            mask = df["text"].str.contains(query, case=False, na=False)
            sub = df[mask]
        else:
            # First half of dataset for Twitter stream
            sub = df.iloc[:len(df) // 2]

        if sub.empty:
            return []

        sample_df = sub.sample(n=min(limit, len(sub)), random_state=random.randint(1, 10000))
        now = datetime.utcnow()
        records = []

        for i, (_, row) in enumerate(sample_df.iterrows()):
            dt = (now - timedelta(hours=random.randint(1, 72))).isoformat() + "Z"
            records.append({
                "id": f"tw_{i+1:03d}",
                "source": "Twitter",
                "text": str(row["text"]).strip(),
                "author": f"@user_{random.randint(100, 999)}",
                "timestamp": dt,
                "engagement": {
                    "likes": random.randint(15, 850),
                    "shares": random.randint(2, 190),
                    "comments": random.randint(1, 65)
                },
                "ground_truth_sentiment": str(row["sentiment"]).capitalize(),
                "ground_truth_emotion": str(row["emotion"]).lower(),
                "url": f"https://twitter.com/post/{i+1000}"
            })
        return records

    @staticmethod
    def load_reddit_feed(limit: int = 40, query: str = "") -> list[dict]:
        """Samples authentic records from unified_emotions_v1.0.0.csv as Reddit stream."""
        df = _get_dataset_df()
        if df is None or df.empty:
            return []

        if query:
            mask = df["text"].str.contains(query, case=False, na=False)
            sub = df[mask]
        else:
            # Second half of dataset for Reddit stream
            sub = df.iloc[len(df) // 2:]

        if sub.empty:
            return []

        sample_df = sub.sample(n=min(limit, len(sub)), random_state=random.randint(1, 10000))
        now = datetime.utcnow()
        subreddits = ["r/technology", "r/community", "r/feedback", "r/discussions", "r/thoughts"]
        records = []

        for i, (_, row) in enumerate(sample_df.iterrows()):
            dt = (now - timedelta(hours=random.randint(1, 96))).isoformat() + "Z"
            sub_name = subreddits[i % len(subreddits)]
            records.append({
                "id": f"re_{i+1:03d}",
                "source": "Reddit",
                "text": str(row["text"]).strip(),
                "author": f"u/reddit_user_{random.randint(100, 999)}",
                "timestamp": dt,
                "engagement": {
                    "likes": random.randint(50, 1900),
                    "shares": random.randint(5, 340),
                    "comments": random.randint(10, 180)
                },
                "ground_truth_sentiment": str(row["sentiment"]).capitalize(),
                "ground_truth_emotion": str(row["emotion"]).lower(),
                "url": f"https://reddit.com/{sub_name}/comments/{i+2000}"
            })
        return records

    @staticmethod
    def collect_dataset(sources: list[str] | str, query: str = "", limit: int = 60) -> list[dict]:
        """
        Integrates records from chosen sources into a Unified Social Dataset.
        Sources: ['twitter'], ['reddit'], or ['all'] / ['unified'].
        """
        if isinstance(sources, str):
            sources = [sources]

        selected = set(s.lower().strip() for s in sources)
        if "all" in selected or "unified" in selected:
            selected = {"twitter", "reddit"}

        unified_records = []
        if "twitter" in selected:
            unified_records.extend(DataCollector.load_twitter_feed(limit=35, query=query))
        if "reddit" in selected:
            unified_records.extend(DataCollector.load_reddit_feed(limit=35, query=query))

        unified_records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
        return unified_records[:limit]

    @staticmethod
    def parse_csv_upload(csv_content: str, source_label: str = "CSV Upload") -> list[dict]:
        """Parses user-uploaded CSV file into Unified Dataset format."""
        stream = io.StringIO(csv_content.strip())
        reader = csv.DictReader(stream)
        fieldnames = [f.lower().strip() for f in (reader.fieldnames or [])]

        text_col = None
        for candidate in ["text", "sentence", "comment", "tweet", "body", "content", "review"]:
            if candidate in fieldnames:
                text_col = candidate
                break

        if not text_col:
            text_col = fieldnames[0] if fieldnames else "text"

        records = []
        for i, row in enumerate(reader):
            raw_text = ""
            for k, v in row.items():
                if k.lower().strip() == text_col:
                    raw_text = str(v).strip()
                    break

            if not raw_text:
                continue

            author = row.get("author") or row.get("user") or f"user_{i+1}"
            records.append({
                "id": f"upload_{i+1:03d}",
                "source": source_label,
                "text": raw_text,
                "author": author,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "engagement": {
                    "likes": int(row.get("likes") or 0) if str(row.get("likes", "")).isdigit() else 0,
                    "shares": int(row.get("shares") or 0) if str(row.get("shares", "")).isdigit() else 0,
                    "comments": int(row.get("comments") or 0) if str(row.get("comments", "")).isdigit() else 0
                },
                "url": "#"
            })
        return records
