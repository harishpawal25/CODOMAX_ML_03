"""Data loading, cleaning, and text preprocessing utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_PATH, SENTIMENT_TO_LABEL

# Keep negation words intact so phrases like "not good" or "no complaints"
# retain their true sentiment signal during TF-IDF vectorization.
CUSTOM_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "her", "hers", "him", "his", "i", "in", "is", "it",
    "its", "me", "my", "of", "on", "or", "our", "ours", "she", "so", "that",
    "the", "their", "theirs", "them", "they", "this", "to", "us", "was", "we",
    "were", "which", "who", "will", "with", "you", "your", "yours",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s']")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: Any, remove_stopwords: bool = True) -> str:
    """Normalize a raw product review string for TF-IDF feature extraction.

    Steps:
    1. Convert to lowercase.
    2. Strip URLs and HTML tags.
    3. Remove punctuation/digits while keeping apostrophes inside contractions.
    4. Collapse extra whitespace and optionally filter non-negation stopwords.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = text.replace("'", "")
    text = _WHITESPACE_RE.sub(" ", text).strip()

    if not text:
        return ""

    if remove_stopwords:
        tokens = [tok for tok in text.split() if tok not in CUSTOM_STOPWORDS]
        return " ".join(tokens)

    return text


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common Amazon CSV column names (e.g., Kaggle datasets) to our standard schema."""
    df = df.copy()
    rename_map: dict[str, str] = {}

    if "review_text" not in df.columns:
        for candidate in ["Text", "reviewText", "reviews.text", "review", "content"]:
            if candidate in df.columns:
                rename_map[candidate] = "review_text"
                break

    if "review_title" not in df.columns:
        for candidate in ["Summary", "summary", "reviews.title", "title"]:
            if candidate in df.columns:
                rename_map[candidate] = "review_title"
                break

    if "rating" not in df.columns:
        for candidate in ["Score", "overall", "reviews.rating", "stars", "Rating"]:
            if candidate in df.columns:
                rename_map[candidate] = "rating"
                break

    if rename_map:
        df = df.rename(columns=rename_map)

    if "review_text" not in df.columns:
        raise ValueError(
            "Dataset must contain a 'review_text' column (or a supported Kaggle equivalent like 'Text' or 'reviewText')."
        )

    return df


def _derive_sentiment_from_rating(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Derive binary Positive/Negative sentiment from star ratings when 'sentiment' is absent."""
    if "sentiment" in df.columns:
        return df, 0

    if "rating" not in df.columns:
        raise ValueError("Dataset must contain either a 'sentiment' or 'rating' column.")

    df = df.copy()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    before = len(df)
    # Exclude neutral 3-star reviews for clear binary classification
    df = df[df["rating"].isin([1, 2, 4, 5])].copy()
    neutral_dropped = before - len(df)
    df["sentiment"] = df["rating"].apply(lambda r: "Positive" if r >= 4 else "Negative")
    return df, neutral_dropped


def load_and_clean_data(csv_path: Path | str = DATA_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load an Amazon reviews CSV, clean missing/duplicate rows, and preprocess text.

    Returns:
        cleaned_df: Cleaned DataFrame containing 'cleaned_text' and 'sentiment_label'.
        stats: Summary dictionary documenting every preprocessing step.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {csv_path}")

    raw_df = pd.read_csv(csv_path)
    raw_rows = int(len(raw_df))

    df = _standardize_columns(raw_df)
    df, neutral_dropped = _derive_sentiment_from_rating(df)

    # Normalize whitespace-only review_text or sentiment into NaN so dropna catches them
    df["review_text"] = df["review_text"].astype("string").str.strip()
    df.loc[df["review_text"] == "", "review_text"] = pd.NA

    df["sentiment"] = df["sentiment"].astype("string").str.strip().str.title()
    df.loc[~df["sentiment"].isin(["Positive", "Negative"]), "sentiment"] = pd.NA

    missing_review_text = int(df["review_text"].isna().sum())
    missing_sentiment = int(df["sentiment"].isna().sum())

    before_dropna = len(df)
    df = df.dropna(subset=["review_text", "sentiment"]).copy()
    missing_rows_removed = int(before_dropna - len(df))

    # Remove exact duplicate rows and duplicate review texts
    before_dedup = len(df)
    df = df.drop_duplicates().copy()
    df = df.drop_duplicates(subset=["review_text", "sentiment"]).copy()
    duplicate_rows_removed = int(before_dedup - len(df))

    # Clean text and remove any rows that become empty after stripping symbols/stopwords
    df["cleaned_text"] = df["review_text"].apply(clean_text)
    before_empty_clean = len(df)
    df = df[df["cleaned_text"].str.len() > 0].copy()
    empty_after_cleaning_removed = int(before_empty_clean - len(df))

    df["sentiment_label"] = df["sentiment"].map(SENTIMENT_TO_LABEL).astype(int)
    df["review_length_words"] = df["review_text"].str.split().str.len()
    df = df.reset_index(drop=True)

    sentiment_counts = df["sentiment"].value_counts().to_dict()

    stats = {
        "dataset_path": str(csv_path),
        "raw_rows": raw_rows,
        "neutral_ratings_dropped": int(neutral_dropped),
        "missing_review_text_count": missing_review_text,
        "missing_sentiment_count": missing_sentiment,
        "missing_rows_removed": missing_rows_removed,
        "duplicate_rows_removed": duplicate_rows_removed,
        "empty_after_cleaning_removed": empty_after_cleaning_removed,
        "clean_rows": int(len(df)),
        "positive_count": int(sentiment_counts.get("Positive", 0)),
        "negative_count": int(sentiment_counts.get("Negative", 0)),
    }

    return df, stats
