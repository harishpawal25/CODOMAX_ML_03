"""Inference utilities for predicting sentiment on new Amazon product reviews."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np

from src.config import (
    LABEL_TO_SENTIMENT,
    LOGREG_MODEL_PATH,
    NB_MODEL_PATH,
    VECTORIZER_PATH,
)
from src.preprocessing import clean_text

MODEL_PATHS = {
    "Logistic Regression": LOGREG_MODEL_PATH,
    "Naive Bayes": NB_MODEL_PATH,
}


@lru_cache(maxsize=4)
def load_artifacts(model_name: str = "Logistic Regression") -> tuple[Any, Any]:
    """Load and cache the saved TF-IDF vectorizer and chosen classifier."""
    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from: {list(MODEL_PATHS)}")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"TF-IDF vectorizer not found at {VECTORIZER_PATH}. Run 'python main.py' first to train models."
        )

    model_path = MODEL_PATHS[model_name]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run 'python main.py' first to train models."
        )

    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(model_path)
    return vectorizer, model


def predict_sentiment(review_text: str, model_name: str = "Logistic Regression") -> dict[str, Any]:
    """Predict Positive or Negative sentiment and confidence for a raw review string."""
    if not isinstance(review_text, str) or not review_text.strip():
        raise ValueError("Please enter a non-empty product review.")

    cleaned = clean_text(review_text)
    if not cleaned:
        raise ValueError("Review contains no valid words after text cleaning. Please enter descriptive text.")

    vectorizer, model = load_artifacts(model_name)
    features = vectorizer.transform([cleaned])

    pred_label = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    neg_prob = float(probabilities[0])
    pos_prob = float(probabilities[1])
    confidence = float(max(neg_prob, pos_prob))

    # Identify matched vocabulary terms present in this review
    feature_names = np.array(vectorizer.get_feature_names_out())
    nonzero_indices = features.nonzero()[1]
    matched_terms = [str(feature_names[idx]) for idx in nonzero_indices]

    return {
        "raw_text": review_text,
        "cleaned_text": cleaned,
        "model_name": model_name,
        "sentiment": LABEL_TO_SENTIMENT[pred_label],
        "confidence": confidence,
        "positive_probability": pos_prob,
        "negative_probability": neg_prob,
        "matched_terms": matched_terms[:12],
    }
