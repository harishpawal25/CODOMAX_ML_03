"""TF-IDF feature extraction, model training, evaluation, and artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.config import (
    DATA_PATH,
    LOGREG_MODEL_PATH,
    METRICS_PATH,
    MODELS_DIR,
    NB_MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    VECTORIZER_PATH,
)
from src.preprocessing import load_and_clean_data


def _evaluate_classifier(model: Any, X_test_vec: Any, y_test: Any) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1-score, and confusion matrix."""
    y_pred = model.predict(X_test_vec)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
        "classification_report": classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Negative", "Positive"],
            output_dict=True,
            zero_division=0,
        ),
    }


def _extract_top_features(
    vectorizer: TfidfVectorizer, logreg_model: LogisticRegression, top_n: int = 12
) -> dict[str, list[dict[str, Any]]]:
    """Return top positive and negative TF-IDF features learned by Logistic Regression."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = logreg_model.coef_[0]

    top_pos_idx = np.argsort(coefs)[-top_n:][::-1]
    top_neg_idx = np.argsort(coefs)[:top_n]

    return {
        "positive": [
            {"term": str(feature_names[i]), "weight": float(coefs[i])} for i in top_pos_idx
        ],
        "negative": [
            {"term": str(feature_names[i]), "weight": float(coefs[i])} for i in top_neg_idx
        ],
    }


def train_and_evaluate(csv_path: Path | str = DATA_PATH) -> dict[str, Any]:
    """Run the full ML pipeline: load/clean data, TF-IDF, train LR & NB, evaluate, and save."""
    df, prep_stats = load_and_clean_data(csv_path)

    X = df["cleaned_text"]
    y = df["sentiment_label"]

    # 80% training, 20% testing with stratified class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Fit TF-IDF strictly on training text to prevent test-set data leakage
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train Model 1: Logistic Regression
    logreg_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    logreg_model.fit(X_train_tfidf, y_train)

    # Train Model 2: Multinomial Naive Bayes
    nb_model = MultinomialNB(alpha=1.0)
    nb_model.fit(X_train_tfidf, y_train)

    # Evaluate both models on the held-out 20% test set
    logreg_metrics = _evaluate_classifier(logreg_model, X_test_tfidf, y_test)
    nb_metrics = _evaluate_classifier(nb_model, X_test_tfidf, y_test)

    best_model = (
        "Logistic Regression"
        if logreg_metrics["f1_score"] >= nb_metrics["f1_score"]
        else "Naive Bayes"
    )

    top_features = _extract_top_features(vectorizer, logreg_model, top_n=12)

    results: dict[str, Any] = {
        "preprocessing": prep_stats,
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "tfidf_vocab_size": int(len(vectorizer.vocabulary_)),
        },
        "models": {
            "Logistic Regression": logreg_metrics,
            "Naive Bayes": nb_metrics,
        },
        "best_model": best_model,
        "top_features": top_features,
    }

    # Persist trained vectorizer, models, and real metrics JSON
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(logreg_model, LOGREG_MODEL_PATH)
    joblib.dump(nb_model, NB_MODEL_PATH)

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
