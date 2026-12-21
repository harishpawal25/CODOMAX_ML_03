"""Unit and integration tests for the Amazon Review Sentiment Analysis pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.config import DATA_PATH
from src.predict import predict_sentiment
from src.preprocessing import clean_text, load_and_clean_data
from src.train import train_and_evaluate


class TestSentimentPipeline(unittest.TestCase):
    def test_clean_text_preserves_negations_and_strips_noise(self) -> None:
        raw = "<p>Not worth the money! Visit https://example.com</p> 123"
        cleaned = clean_text(raw)
        self.assertIn("not", cleaned)
        self.assertIn("worth", cleaned)
        self.assertIn("money", cleaned)
        self.assertNotIn("http", cleaned)
        self.assertNotIn("<p>", cleaned)
        self.assertNotIn("123", cleaned)

    def test_load_and_clean_data_removes_missing_and_duplicates(self) -> None:
        df, stats = load_and_clean_data(DATA_PATH)
        self.assertGreater(stats["missing_rows_removed"], 0)
        self.assertGreater(stats["duplicate_rows_removed"], 0)
        self.assertEqual(stats["clean_rows"], len(df))
        self.assertFalse(df["cleaned_text"].isna().any())
        self.assertTrue(set(df["sentiment_label"].unique()).issubset({0, 1}))

    def test_kaggle_schema_compatibility(self) -> None:
        sample = pd.DataFrame({
            "Text": [
                "Amazing quality, works great every day!",
                "Okay product, average build.",
                "Terrible quality, broke on day one.",
                "",
            ],
            "Score": [5, 3, 1, 5],
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "kaggle_sample.csv"
            sample.to_csv(csv_path, index=False)
            df, stats = load_and_clean_data(csv_path)

        self.assertEqual(stats["neutral_ratings_dropped"], 1)
        self.assertEqual(stats["clean_rows"], 2)
        self.assertEqual(list(df["sentiment"]), ["Positive", "Negative"])

    def test_trained_models_and_predictions(self) -> None:
        results = train_and_evaluate(DATA_PATH)
        for model_key in ["Logistic Regression", "Naive Bayes"]:
            metrics = results["models"][model_key]
            for metric_name in ["accuracy", "precision", "recall", "f1_score"]:
                self.assertGreaterEqual(metrics[metric_name], 0.0)
                self.assertLessEqual(metrics[metric_name], 1.0)

        pos_res = predict_sentiment(
            "Great build quality, works smoothly, and worth every penny!",
            model_name="Logistic Regression",
        )
        neg_res = predict_sentiment(
            "Terrible product, stopped working immediately and returning for a refund.",
            model_name="Naive Bayes",
        )
        self.assertEqual(pos_res["sentiment"], "Positive")
        self.assertEqual(neg_res["sentiment"], "Negative")

        with self.assertRaises(ValueError):
            predict_sentiment("   ")


if __name__ == "__main__":
    unittest.main()
