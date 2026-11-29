"""
pipeline.py — Master End-to-End Social Intelligence Pipeline
=============================================================
Coordinates the full analytical workflow:
  1. Input Data Selection (Twitter, Reddit, CSV)
  2. Data Collection & Unified Dataset Creation
  3. Text Preprocessing -> Cleaned Text
  4. Parallel Prediction Branches:
     - Branch A: TF-IDF Feature Extraction -> Linear SVC Classifier -> Sentiment Prediction (Pos, Neg, Neu)
     - Branch B: Emotion Analysis -> Emotion Detection -> 8-Dimension Emotion Profiling
  5. Result Aggregation & Metric Synthesis
  6. Topic Detection, Temporal Trends, and GenAI Executive Insights
"""

from data_collector import DataCollector
from preprocessing import preprocess_text
from sentiment_analyzer import SentimentAnalyzer
from emotion_analyzer import EmotionAnalyzer
from aggregator import ResultAggregator, TopicDetector, TrendAnalyzer, GenAIInsightEngine


class SocialIntelligencePipeline:
    """Executes the complete social intelligence analytical pipeline."""

    def __init__(self):
        self.sentiment_analyzer = SentimentAnalyzer()
        self.emotion_analyzer = EmotionAnalyzer()
        self.topic_detector = TopicDetector()
        self.trend_analyzer = TrendAnalyzer()
        self.genai_engine = GenAIInsightEngine()
        self.aggregator = ResultAggregator()

    def predict_single(self, text: str) -> dict:
        """
        Runs a single text through the exact dual-branch architecture:
        Text Preprocessing -> Cleaned Text ->
          Branch A: TF-IDF + Linear SVC -> Sentiment Prediction (Positive/Negative/Neutral)
          Branch B: Emotion Detection -> 8-Class Emotion Vector
        -> Result Synthesis
        """
        raw_text = (text or "").strip()
        if not raw_text:
            return {"error": "Empty text provided"}

        cleaned = preprocess_text(raw_text)
        sent_res = self.sentiment_analyzer.analyze(raw_text, cleaned_text=cleaned)
        emo_res = self.emotion_analyzer.analyze(raw_text)

        return {
            "raw_text": raw_text,
            "cleaned_text": cleaned,
            "sentiment": sent_res["sentiment"],
            "confidence": sent_res["confidence"],
            "sentiment_score": sent_res.get("score", 0.0),
            "dominant_emotion": emo_res["dominant_emotion"],
            "emotions": emo_res["emotions"],
            "model_architecture": {
                "branch_a": sent_res.get("model_used", self.sentiment_analyzer.active_backend),
                "branch_b": emo_res.get("model_used", self.emotion_analyzer.active_backend),
                "sentiment_classes": ["Positive", "Negative", "Neutral"],
                "emotion_classes": ["joy", "sadness", "anger", "fear", "surprise", "disgust", "anticipation", "trust"]
            }
        }

    def run(self, sources: list[str] | str, query: str = "",
            user_id: int | None = None, custom_records: list[dict] | None = None) -> dict:
        """
        Executes all pipeline stages across the selected dataset.
        """
        # Step 1: Input Data Selection & Collection
        if custom_records is not None:
            raw_records = custom_records
            source_label = "CSV Upload"
        else:
            raw_records = DataCollector.collect_dataset(sources, query=query)
            source_label = ", ".join(sources) if isinstance(sources, list) else sources

        if not raw_records:
            return {"error": "No records found for the selected data source or search query."}

        # Step 2: Unified Dataset Processing via Dual Branches
        processed_records = []
        for r in raw_records:
            text = r.get("text", "")
            cleaned = preprocess_text(text)
            sent_res = self.sentiment_analyzer.analyze(text, cleaned_text=cleaned)
            emo_res = self.emotion_analyzer.analyze(text)

            enriched_record = {
                **r,
                "raw_text": text,
                "cleaned_text": cleaned,
                "sentiment": sent_res["sentiment"],
                "confidence": sent_res["confidence"],
                "sentiment_score": sent_res.get("score", 0.0),
                "dominant_emotion": emo_res["dominant_emotion"],
                "emotions": emo_res["emotions"]
            }
            processed_records.append(enriched_record)

        # Step 3: Result Aggregation Layer
        agg_results = self.aggregator.aggregate(processed_records, sources_label=source_label)

        sentiment_summary = agg_results["sentiment_summary"]
        sentiment_summary["total_records"] = len(processed_records)
        sentiment_summary["valid_records"] = len(processed_records)
        sentiment_summary["positive_count"] = sentiment_summary["counts"].get("Positive", 0)
        sentiment_summary["negative_count"] = sentiment_summary["counts"].get("Negative", 0)
        sentiment_summary["neutral_count"] = sentiment_summary["counts"].get("Neutral", 0)

        emotion_summary = agg_results["emotion_summary"]

        # Step 4: Topic Detection & Modeling
        topics = self.topic_detector.extract_topics(processed_records, top_n=6)

        # Step 5: Trend & Platform Benchmarking
        trend_data = self.trend_analyzer.analyze_trends(processed_records)
        if "platform_breakdown" in agg_results:
            trend_data["platform_breakdown"] = agg_results["platform_breakdown"]

        # Step 6: Generative AI Strategic Recommendations & Executive Report
        genai_insights = self.genai_engine.generate_insights(
            sentiment_summary=sentiment_summary,
            emotion_summary=emotion_summary["profile"],
            topics=topics,
            trend_data=trend_data
        )

        # Step 7: Return Complete Intelligence Payload
        return {
            "run_id": "latest",
            "data_source": source_label,
            "query": query,
            "sentiment_summary": sentiment_summary,
            "emotion_summary": emotion_summary,
            "sentiment_emotion_cross": agg_results.get("sentiment_emotion_cross", {}),
            "topics": topics,
            "trend_data": trend_data,
            "genai_insights": genai_insights,
            "records": processed_records
        }
