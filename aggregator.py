"""
aggregator.py — Result Aggregation & Strategic Analytics Layer
===============================================================
Synthesizes:
  1. Branch A: Sentiment Predictions (Positive, Negative, Neutral, Net Sentiment Score)
  2. Branch B: Emotion Distributions (8-Class Plutchik / GoEmotions Profile)
  3. Topic Detection & Clustering
  4. Temporal Trends & Platform Benchmarks
  5. AI Strategic Recommendations & Executive Insights
"""

from collections import defaultdict, Counter
import re
import numpy as np

STOPWORDS = {
    "the", "and", "this", "that", "with", "for", "from", "have", "been", "they",
    "what", "when", "where", "which", "more", "most", "some", "such", "than",
    "will", "would", "could", "should", "just", "very", "into", "over", "about",
    "their", "there", "were", "your", "only", "also", "then", "them", "after",
    "before", "while", "here", "http", "https", "com", "www", "post", "review"
}


class ResultAggregator:
    """Aggregates sentiment predictions and emotion distributions across unified feeds."""

    @staticmethod
    def aggregate(processed_records: list[dict], sources_label: str = "Unified") -> dict:
        total = len(processed_records)
        if total == 0:
            return {
                "total_records": 0,
                "sentiment_summary": {"positive_pct": 0, "negative_pct": 0, "neutral_pct": 0, "counts": {}},
                "emotion_summary": {"dominant": "neutral", "profile": {}, "dominant_counts": {}},
                "cross_tabulation": {},
                "platform_breakdown": {},
                "net_sentiment_score": 0.0
            }

        sent_counts = {"Positive": 0, "Negative": 0, "Neutral": 0}
        emotion_totals = defaultdict(float)
        dominant_emotion_counts = defaultdict(int)

        sentiment_emotion_cross = {
            "Positive": defaultdict(int),
            "Negative": defaultdict(int),
            "Neutral": defaultdict(int)
        }

        platform_stats = defaultdict(lambda: {
            "total": 0,
            "Positive": 0,
            "Negative": 0,
            "Neutral": 0,
            "emotions": defaultdict(float),
            "engagements": []
        })

        for r in processed_records:
            sent = r.get("sentiment", "Neutral")
            dom_emo = r.get("dominant_emotion", "trust")
            src = r.get("source", "Custom")

            sent_counts[sent] = sent_counts.get(sent, 0) + 1
            dominant_emotion_counts[dom_emo] += 1
            sentiment_emotion_cross[sent][dom_emo] += 1

            emotions = r.get("emotions", {})
            for emo_k, emo_val in emotions.items():
                emotion_totals[emo_k] += emo_val
                platform_stats[src]["emotions"][emo_k] += emo_val

            platform_stats[src]["total"] += 1
            platform_stats[src][sent] += 1
            eng = r.get("engagement", {})
            if isinstance(eng, dict):
                total_eng = eng.get("likes", 0) + eng.get("shares", 0) + eng.get("comments", 0)
                platform_stats[src]["engagements"].append(total_eng)

        pos_pct = round((sent_counts["Positive"] / total) * 100, 1)
        neg_pct = round((sent_counts["Negative"] / total) * 100, 1)
        neu_pct = round((sent_counts["Neutral"] / total) * 100, 1)
        net_sentiment_score = round(pos_pct - neg_pct, 1)

        all_emo_sum = sum(emotion_totals.values()) or 1.0
        normalized_emotions = {
            k: round(v / all_emo_sum, 4) for k, v in emotion_totals.items()
        }
        dominant_overall_emotion = max(normalized_emotions, key=normalized_emotions.get) if normalized_emotions else "trust"

        platform_breakdown = {}
        for p_name, p_data in platform_stats.items():
            p_tot = p_data["total"]
            p_pos_pct = round((p_data["Positive"] / p_tot) * 100, 1) if p_tot else 0.0
            p_neg_pct = round((p_data["Negative"] / p_tot) * 100, 1) if p_tot else 0.0
            p_neu_pct = round((p_data["Neutral"] / p_tot) * 100, 1) if p_tot else 0.0
            avg_eng = round(float(np.mean(p_data["engagements"])), 1) if p_data["engagements"] else 0.0

            platform_breakdown[p_name] = {
                "total": p_tot,
                "positive_pct": p_pos_pct,
                "negative_pct": p_neg_pct,
                "neutral_pct": p_neu_pct,
                "avg_engagement": avg_eng,
                "nss": round(p_pos_pct - p_neg_pct, 1)
            }

        return {
            "total_records": total,
            "sources_label": sources_label,
            "sentiment_summary": {
                "positive_pct": pos_pct,
                "negative_pct": neg_pct,
                "neutral_pct": neu_pct,
                "counts": sent_counts
            },
            "emotion_summary": {
                "dominant": dominant_overall_emotion,
                "profile": normalized_emotions,
                "dominant_counts": dict(dominant_emotion_counts)
            },
            "sentiment_emotion_cross": {
                k: dict(v) for k, v in sentiment_emotion_cross.items()
            },
            "platform_breakdown": platform_breakdown,
            "net_sentiment_score": net_sentiment_score
        }


class TopicDetector:
    """Extracts top trending topics and phrase clusters from text collections."""

    def extract_topics(self, records: list[dict], top_n: int = 6) -> list[dict]:
        if not records:
            return []

        word_pairs = Counter()
        single_words = Counter()

        for r in records:
            text = r.get("cleaned_text") or r.get("text", "")
            words = [w for w in re.findall(r'\b[a-z]{3,}\b', text.lower()) if w not in STOPWORDS]

            single_words.update(words)
            for i in range(len(words) - 1):
                w1, w2 = words[i], words[i + 1]
                if w1 != w2:
                    word_pairs[f"{w1} {w2}"] += 1

        topics = []
        seen = set()

        for phrase, count in word_pairs.most_common(top_n * 2):
            if count >= 2:
                topics.append({
                    "topic": phrase.title(),
                    "mention_count": count,
                    "type": "Key Phrase"
                })
                for w in phrase.split():
                    seen.add(w)
            if len(topics) >= top_n:
                break

        if len(topics) < top_n:
            for word, count in single_words.most_common(top_n * 2):
                if word not in seen and count >= 2:
                    topics.append({
                        "topic": word.title(),
                        "mention_count": count,
                        "type": "Trending Keyword"
                    })
                    seen.add(word)
                if len(topics) >= top_n:
                    break

        return topics


class TrendAnalyzer:
    """Analyzes temporal sentiment movements and benchmarks performance across platforms."""

    def analyze_trends(self, records: list[dict]) -> dict:
        if not records:
            return {"timeline": [], "platforms": {}, "net_sentiment_score": 0.0}

        daily_stats = defaultdict(lambda: {"positive": 0, "negative": 0, "neutral": 0, "total": 0})
        platform_stats = defaultdict(lambda: {
            "positive": 0, "negative": 0, "neutral": 0, "total": 0,
            "likes": 0, "shares": 0
        })

        total_pos = 0
        total_neg = 0
        total_valid = 0

        for r in records:
            ts = r.get("timestamp", "")
            date_str = ts.split("T")[0] if "T" in ts else "Recent"
            sent = r.get("sentiment", "Neutral")
            source = r.get("source", "Unknown").capitalize()
            eng = r.get("engagement", {})

            daily_stats[date_str]["total"] += 1
            daily_stats[date_str][sent.lower()] += 1

            platform_stats[source]["total"] += 1
            platform_stats[source][sent.lower()] += 1
            platform_stats[source]["likes"] += eng.get("likes", 0)
            platform_stats[source]["shares"] += eng.get("shares", 0)

            total_valid += 1
            if sent == "Positive":
                total_pos += 1
            elif sent == "Negative":
                total_neg += 1

        timeline = []
        for day in sorted(daily_stats.keys()):
            s = daily_stats[day]
            timeline.append({
                "date": day,
                "positive": s["positive"],
                "negative": s["negative"],
                "neutral": s["neutral"],
                "total": s["total"]
            })

        platforms_summary = {}
        for p_name, p_data in platform_stats.items():
            tot = p_data["total"] or 1
            platforms_summary[p_name] = {
                "total": p_data["total"],
                "positive_pct": round(p_data["positive"] / tot * 100, 1),
                "negative_pct": round(p_data["negative"] / tot * 100, 1),
                "neutral_pct": round(p_data["neutral"] / tot * 100, 1),
                "avg_engagement": round((p_data["likes"] + p_data["shares"]) / tot, 1)
            }

        nss = round(((total_pos - total_neg) / (total_valid or 1)) * 100, 1)

        return {
            "timeline": timeline,
            "platforms": platforms_summary,
            "net_sentiment_score": nss
        }


class GenAIInsightEngine:
    """Synthesizes sentiment, emotion, and topic signals into strategic executive insights."""

    def generate_insights(self, sentiment_summary: dict,
                          emotion_summary: dict, topics: list[dict],
                          trend_data: dict) -> dict:
        pos_pct = sentiment_summary.get("positive_pct", 0)
        neg_pct = sentiment_summary.get("negative_pct", 0)
        nss = trend_data.get("net_sentiment_score", 0)

        if nss > 25:
            health_status = "Robust & Favorable"
            tone_description = "High customer satisfaction and brand loyalty across social channels."
        elif nss > 0:
            health_status = "Moderate / Divided"
            tone_description = "Positive sentiment outweighs criticism, but friction areas require attention."
        else:
            health_status = "Critical Risk / High Friction"
            tone_description = "Negative public perception dominates recent discussions, signaling urgent operational defects."

        top_topics_str = ", ".join([t["topic"] for t in topics[:3]]) if topics else "general feedback"

        dominant_emo = "trust"
        if isinstance(emotion_summary, dict):
            dominant_emo = max(emotion_summary, key=emotion_summary.get) if emotion_summary else "trust"
        elif isinstance(emotion_summary, str):
            dominant_emo = emotion_summary

        executive_summary = (
            f"Overall brand health is evaluated as {health_status} with a Net Sentiment Score (NSS) of {nss:+0.1f}. "
            f"Of all analyzed feedback, {pos_pct:.1f}% expresses positive delight, while {neg_pct:.1f}% reports friction. "
            f"Core conversation vectors are currently centered around {top_topics_str}, with the prevailing emotional atmosphere driven by '{dominant_emo.capitalize()}'. "
            f"{tone_description}"
        )

        recommendations = []

        # Customer Experience & Support
        if neg_pct > 30 or dominant_emo in ["anger", "disgust"]:
            recommendations.append({
                "department": "Customer Support & CX",
                "priority": "High",
                "issue": "Elevated frustration signals detected in incoming social conversations.",
                "recommendation": "Deploy rapid-response protocols and prioritize resolving critical service complaints.",
                "expected_impact": "+18% CSAT improvement within 30 days"
            })
        else:
            recommendations.append({
                "department": "Customer Support & CX",
                "priority": "Low",
                "issue": "Support and customer sentiment remain stable.",
                "recommendation": "Maintain proactive engagement and monitor first-contact resolution rates.",
                "expected_impact": "Sustain high customer retention"
            })

        # Product & Operations
        if neg_pct > 25:
            recommendations.append({
                "department": "Product & Engineering",
                "priority": "High",
                "issue": f"Frequent discussion clusters around operational defects: {top_topics_str}.",
                "recommendation": "Prioritize bug triage tickets matching top discussion clusters and deploy targeted fixes.",
                "expected_impact": "Reduce recurring negative mentions by 25-30%"
            })
        else:
            recommendations.append({
                "department": "Product & Engineering",
                "priority": "Medium",
                "issue": "Users indicate satisfaction with baseline features.",
                "recommendation": "Leverage positive feedback vectors to guide upcoming roadmap enhancements.",
                "expected_impact": "Accelerate product-market fit"
            })

        # Brand Strategy
        if pos_pct > 40 or dominant_emo in ["joy", "trust", "anticipation"]:
            recommendations.append({
                "department": "Brand Strategy & Communications",
                "priority": "Medium",
                "issue": "Strong customer advocacy and organic satisfaction detected.",
                "recommendation": "Amplify top positive testimonials on social channels and engage community advocates.",
                "expected_impact": "Boost organic brand reach and positive referral volume"
            })
        else:
            recommendations.append({
                "department": "Brand Strategy & Communications",
                "priority": "High",
                "issue": "Public sentiment dips below benchmark.",
                "recommendation": "Issue transparent product updates and address customer friction points publicly.",
                "expected_impact": "Restore brand equity and mitigate churn"
            })

        return {
            "health_status": health_status,
            "executive_summary": executive_summary,
            "recommendations": recommendations
        }
