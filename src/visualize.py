"""Visualization utilities using Matplotlib and Seaborn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR

sns.set_theme(style="whitegrid", context="notebook")


def plot_sentiment_distribution(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> Path:
    """Save a bar chart showing Positive vs Negative review counts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = df["sentiment"].value_counts().reindex(["Positive", "Negative"], fill_value=0)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    colors = ["#10B981", "#EF4444"]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.52, edgecolor="none")

    total = counts.sum()
    for bar, count in zip(bars, counts.values):
        pct = (count / total * 100) if total else 0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.02,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Amazon Review Sentiment Distribution (Cleaned Dataset)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Sentiment Class", fontsize=11)
    ax.set_ylabel("Number of Reviews", fontsize=11)
    ax.set_ylim(0, max(counts.values) * 1.18 if max(counts.values) > 0 else 10)
    sns.despine(ax=ax)
    fig.tight_layout()

    out_path = output_dir / "sentiment_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_rating_vs_sentiment(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> Path | None:
    """Save a grouped count chart of Star Ratings split by Sentiment (if rating column exists)."""
    if "rating" not in df.columns or df["rating"].dropna().empty:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_df = df.dropna(subset=["rating"]).copy()
    plot_df["rating"] = pd.to_numeric(plot_df["rating"], errors="coerce").dropna().astype(int)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    palette = {"Positive": "#10B981", "Negative": "#EF4444"}
    sns.countplot(
        data=plot_df,
        x="rating",
        hue="sentiment",
        hue_order=["Positive", "Negative"],
        palette=palette,
        ax=ax,
    )
    ax.set_title("Star Rating Distribution by Sentiment", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Star Rating", fontsize=11)
    ax.set_ylabel("Number of Reviews", fontsize=11)
    ax.legend(title="Sentiment")
    sns.despine(ax=ax)
    fig.tight_layout()

    out_path = output_dir / "rating_vs_sentiment.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(metrics: dict[str, Any], output_dir: Path = FIGURES_DIR) -> Path:
    """Save a grouped bar chart comparing Logistic Regression and Naive Bayes metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    models_data = metrics["models"]
    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    logreg_vals = [models_data["Logistic Regression"][k] * 100 for k in metric_keys]
    nb_vals = [models_data["Naive Bayes"][k] * 100 for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    bars1 = ax.bar(x - width / 2, logreg_vals, width, label="Logistic Regression", color="#2563EB")
    bars2 = ax.bar(x + width / 2, nb_vals, width, label="Naive Bayes", color="#F59E0B")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_title("Model Performance Comparison (20% Test Set)", fontsize=13, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 118)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=True)
    sns.despine(ax=ax)
    fig.tight_layout()

    out_path = output_dir / "model_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: list[list[int]], model_name: str, filename: str, output_dir: Path = FIGURES_DIR
) -> Path:
    """Save an annotated Seaborn confusion matrix heatmap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cm_array = np.array(cm)
    labels = ["Negative", "Positive"]

    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Sentiment", fontsize=11)
    ax.set_ylabel("Actual Sentiment", fontsize=11)
    fig.tight_layout()

    out_path = output_dir / filename
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_top_tfidf_features(metrics: dict[str, Any], output_dir: Path = FIGURES_DIR) -> Path:
    """Save horizontal bar charts of top positive & negative TF-IDF features."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pos_items = metrics["top_features"]["positive"][::-1]
    neg_items = metrics["top_features"]["negative"][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=150)

    axes[0].barh([d["term"] for d in neg_items], [abs(d["weight"]) for d in neg_items], color="#EF4444")
    axes[0].set_title("Top Negative Indicators (|LR Weight|)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Feature Importance Magnitude")
    sns.despine(ax=axes[0])

    axes[1].barh([d["term"] for d in pos_items], [d["weight"] for d in pos_items], color="#10B981")
    axes[1].set_title("Top Positive Indicators (LR Weight)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Feature Importance Weight")
    sns.despine(ax=axes[1])

    fig.suptitle("Most Influential TF-IDF Words & Bigrams (Logistic Regression)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    out_path = output_dir / "top_tfidf_features.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    df: pd.DataFrame, metrics: dict[str, Any], output_dir: Path = FIGURES_DIR
) -> list[Path]:
    """Generate and save all project charts, returning their file paths."""
    saved_paths: list[Path] = [
        plot_sentiment_distribution(df, output_dir),
    ]

    rating_chart = plot_rating_vs_sentiment(df, output_dir)
    if rating_chart is not None:
        saved_paths.append(rating_chart)

    saved_paths.extend([
        plot_model_comparison(metrics, output_dir),
        plot_confusion_matrix(
            metrics["models"]["Logistic Regression"]["confusion_matrix"],
            "Logistic Regression",
            "confusion_matrix_logistic_regression.png",
            output_dir,
        ),
        plot_confusion_matrix(
            metrics["models"]["Naive Bayes"]["confusion_matrix"],
            "Naive Bayes",
            "confusion_matrix_naive_bayes.png",
            output_dir,
        ),
        plot_top_tfidf_features(metrics, output_dir),
    ])
    return saved_paths
