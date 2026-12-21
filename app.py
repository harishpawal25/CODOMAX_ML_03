"""Interactive Streamlit dashboard for Amazon Product Review Sentiment Analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    DATA_PATH,
    FIGURES_DIR,
    LOGREG_MODEL_PATH,
    METRICS_PATH,
    NB_MODEL_PATH,
    VECTORIZER_PATH,
)
from src.predict import load_artifacts, predict_sentiment
from src.preprocessing import load_and_clean_data
from src.train import train_and_evaluate
from src.visualize import generate_all_visualizations

st.set_page_config(
    page_title="Amazon Review Sentiment Analyzer",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, theme-compatible CSS styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-card {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(16, 185, 129, 0.06));
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        opacity: 0.86;
        margin: 0;
    }
    .result-card {
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        margin-top: 0.75rem;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }
    .result-positive {
        background: rgba(16, 185, 129, 0.12);
        border-left: 6px solid #10B981;
    }
    .result-negative {
        background: rgba(239, 68, 68, 0.12);
        border-left: 6px solid #EF4444;
    }
    .term-pill {
        display: inline-block;
        padding: 0.22rem 0.6rem;
        margin: 0.18rem 0.25rem 0.18rem 0;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.32);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _artifacts_ready() -> bool:
    return all(
        path.exists()
        for path in [VECTORIZER_PATH, LOGREG_MODEL_PATH, NB_MODEL_PATH, METRICS_PATH]
    )


def ensure_models_trained() -> dict[str, Any]:
    """Train models on first launch if saved artifacts do not yet exist."""
    if not _artifacts_ready():
        with st.spinner("Training models and generating charts for first-time setup..."):
            results = train_and_evaluate(DATA_PATH)
            df, _ = load_and_clean_data(DATA_PATH)
            generate_all_visualizations(df, results, FIGURES_DIR)
            load_artifacts.cache_clear()
            return results

    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def get_cleaned_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    return load_and_clean_data(DATA_PATH)


def render_sidebar(metrics: dict[str, Any]) -> str:
    """Render sidebar configuration, model selector, and retrain controls."""
    st.sidebar.title("⚙️ Configuration")
    selected_model = st.sidebar.radio(
        "Choose Classifier for Live Prediction",
        options=["Logistic Regression", "Naive Bayes"],
        index=0 if metrics.get("best_model") == "Logistic Regression" else 1,
        help="Switch between the two trained scikit-learn models.",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("📌 Pipeline Snapshot")
    prep = metrics["preprocessing"]
    split = metrics["split"]
    st.sidebar.write(f"**Clean Reviews:** {prep['clean_rows']:,}")
    st.sidebar.write(f"**Train / Test Split:** {split['train_samples']:,} / {split['test_samples']:,} (80/20)")
    st.sidebar.write(f"**TF-IDF Features:** {split['tfidf_vocab_size']:,}")
    st.sidebar.write(f"**Best Model (F1):** {metrics['best_model']}")

    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Retrain Models & Refresh Charts", width="stretch"):
        with st.spinner("Retraining Logistic Regression and Naive Bayes..."):
            results = train_and_evaluate(DATA_PATH)
            df, _ = load_and_clean_data(DATA_PATH)
            generate_all_visualizations(df, results, FIGURES_DIR)
            load_artifacts.cache_clear()
            get_cleaned_dataset.clear()
        st.sidebar.success("Models retrained and charts updated!")
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Built with Python, Pandas, Scikit-learn (TF-IDF, Logistic Regression, Naive Bayes), "
        "Matplotlib, Seaborn, and Streamlit."
    )
    return selected_model


def render_prediction_tab(selected_model: str) -> None:
    """Render interactive single-review & batch-review sentiment prediction."""
    st.subheader("Predict Sentiment for a New Amazon Review")
    st.write(
        "Type or paste any Amazon product review below, or click one of the sample reviews to test "
        f"real-time classification using **{selected_model}**."
    )

    sample_reviews = {
        "Positive Sample": (
            "Great value for the price! Battery easily lasts all day, pairing took two seconds, "
            "and sound quality is crisp. Would definitely recommend."
        ),
        "Negative Sample": (
            "Very disappointed with this purchase. It stopped working properly after just three days "
            "and feels cheaply made. Returning it for a refund."
        ),
        "Negation / Mixed Sample": (
            "Fast shipping from Amazon, but the build quality is not good at all and it is not worth the money."
        ),
    }

    if "review_input" not in st.session_state:
        st.session_state["review_input"] = ""

    col_s1, col_s2, col_s3 = st.columns(3)
    if col_s1.button("👍 Load Positive Sample", width="stretch"):
        st.session_state["review_input"] = sample_reviews["Positive Sample"]
    if col_s2.button("👎 Load Negative Sample", width="stretch"):
        st.session_state["review_input"] = sample_reviews["Negative Sample"]
    if col_s3.button("⚖️ Load Negation Sample", width="stretch"):
        st.session_state["review_input"] = sample_reviews["Negation / Mixed Sample"]

    review_text = st.text_area(
        "Enter Amazon Product Review:",
        key="review_input",
        height=130,
        placeholder="Example: The blender works quietly, crushes ice easily, and cleans up in seconds!",
    )

    analyze_clicked = st.button("🔍 Analyze Sentiment", type="primary")

    if analyze_clicked:
        if not review_text.strip():
            st.warning("Please enter a product review before clicking Analyze Sentiment.")
        else:
            try:
                result = predict_sentiment(review_text, model_name=selected_model)
                is_positive = result["sentiment"] == "Positive"
                card_class = "result-positive" if is_positive else "result-negative"
                badge = "🟢 POSITIVE" if is_positive else "🔴 NEGATIVE"

                st.markdown(
                    f"""
                    <div class="result-card {card_class}">
                        <h3 style="margin:0 0 0.4rem 0;">Prediction: {badge}</h3>
                        <p style="margin:0; font-size:1.05rem;">
                            <strong>Confidence:</strong> {result['confidence'] * 100:.2f}%
                            &nbsp;|&nbsp;
                            <strong>Model:</strong> {result['model_name']}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                p_col1, p_col2 = st.columns(2)
                with p_col1:
                    st.metric("Positive Probability", f"{result['positive_probability'] * 100:.2f}%")
                    st.progress(result["positive_probability"])
                with p_col2:
                    st.metric("Negative Probability", f"{result['negative_probability'] * 100:.2f}%")
                    st.progress(result["negative_probability"])

                with st.expander("🔎 How the model saw your text (Preprocessing & TF-IDF Tokens)", expanded=True):
                    st.write("**Cleaned Text (after lowercasing, punctuation removal & stopword filtering):**")
                    st.code(result["cleaned_text"], language="text")
                    if result["matched_terms"]:
                        st.write("**Matched TF-IDF Words & Bigrams found in vocabulary:**")
                        pills_html = "".join(
                            f'<span class="term-pill">{term}</span>' for term in result["matched_terms"]
                        )
                        st.markdown(pills_html, unsafe_allow_html=True)
                    else:
                        st.info("No exact vocabulary n-grams matched; prediction relied on prior class probabilities.")
            except ValueError as exc:
                st.warning(str(exc))

    st.markdown("---")
    with st.expander("📦 Batch Prediction (Analyze Multiple Reviews at Once)"):
        st.write("Enter one review per line to classify multiple reviews simultaneously:")
        batch_text = st.text_area(
            "Batch Reviews (one per line):",
            height=120,
            placeholder="Works great and arrived early!\nBroke on the second day, total waste of money.",
        )
        if st.button("Run Batch Prediction"):
            lines = [line.strip() for line in batch_text.splitlines() if line.strip()]
            if not lines:
                st.warning("Enter at least one non-empty line.")
            else:
                records = []
                for line in lines:
                    try:
                        res = predict_sentiment(line, model_name=selected_model)
                        records.append({
                            "Review": line,
                            "Predicted Sentiment": res["sentiment"],
                            "Confidence (%)": round(res["confidence"] * 100, 2),
                        })
                    except ValueError:
                        records.append({
                            "Review": line,
                            "Predicted Sentiment": "Invalid / No valid tokens",
                            "Confidence (%)": 0.0,
                        })
                batch_df = pd.DataFrame(records)
                st.dataframe(batch_df, width="stretch", hide_index=True)


def render_evaluation_tab(metrics: dict[str, Any]) -> None:
    """Render model metrics, comparison chart, confusion matrices, and reports."""
    st.subheader("Model Performance on Held-Out 20% Test Set")
    st.write(
        f"Both classifiers were trained on **{metrics['split']['train_samples']:,} reviews (80%)** "
        f"and evaluated on **{metrics['split']['test_samples']:,} unseen reviews (20%)**."
    )

    col_lr, col_nb = st.columns(2)
    for col, model_name in [(col_lr, "Logistic Regression"), (col_nb, "Naive Bayes")]:
        m = metrics["models"][model_name]
        with col:
            st.markdown(f"### {model_name}")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Accuracy", f"{m['accuracy'] * 100:.2f}%")
            k2.metric("Precision", f"{m['precision'] * 100:.2f}%")
            k3.metric("Recall", f"{m['recall'] * 100:.2f}%")
            k4.metric("F1-Score", f"{m['f1_score'] * 100:.2f}%")

    st.markdown("---")
    comp_path = FIGURES_DIR / "model_comparison.png"
    if comp_path.exists():
        st.image(str(comp_path), caption="Model Comparison: Accuracy, Precision, Recall & F1-Score", width="stretch")

    st.subheader("Confusion Matrices")
    cm_col1, cm_col2 = st.columns(2)
    cm_lr_path = FIGURES_DIR / "confusion_matrix_logistic_regression.png"
    cm_nb_path = FIGURES_DIR / "confusion_matrix_naive_bayes.png"
    with cm_col1:
        if cm_lr_path.exists():
            st.image(str(cm_lr_path), width="stretch")
    with cm_col2:
        if cm_nb_path.exists():
            st.image(str(cm_nb_path), width="stretch")

    st.info(
        "**Reading a Confusion Matrix:** Top-left = True Negatives (correctly caught negative reviews), "
        "Bottom-right = True Positives (correctly caught positive reviews), Top-right = False Positives, "
        "Bottom-left = False Negatives."
    )

    with st.expander("📋 Detailed Classification Reports"):
        for model_name in ["Logistic Regression", "Naive Bayes"]:
            st.markdown(f"**{model_name}**")
            report_dict = metrics["models"][model_name]["classification_report"]
            report_df = pd.DataFrame(report_dict).T.round(4)
            st.dataframe(report_df, width="stretch")


def render_visualizations_tab(metrics: dict[str, Any]) -> None:
    """Render preprocessing summary and exploratory visualizations."""
    prep = metrics["preprocessing"]
    st.subheader("Data Cleaning & Exploratory Charts")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows Loaded", f"{prep['raw_rows']:,}")
    c2.metric("Missing Rows Removed", f"{prep['missing_rows_removed']:,}")
    c3.metric("Duplicates Removed", f"{prep['duplicate_rows_removed']:,}")
    c4.metric("Clean Rows Used", f"{prep['clean_rows']:,}")

    st.markdown("---")
    v_col1, v_col2 = st.columns(2)
    dist_path = FIGURES_DIR / "sentiment_distribution.png"
    rating_path = FIGURES_DIR / "rating_vs_sentiment.png"
    with v_col1:
        if dist_path.exists():
            st.image(str(dist_path), width="stretch")
    with v_col2:
        if rating_path.exists():
            st.image(str(rating_path), width="stretch")

    feat_path = FIGURES_DIR / "top_tfidf_features.png"
    if feat_path.exists():
        st.markdown("---")
        st.image(str(feat_path), width="stretch")


def render_dataset_tab(df: pd.DataFrame) -> None:
    """Render interactive dataset explorer and beginner-friendly pipeline walkthrough."""
    st.subheader("Explore the Cleaned Amazon Reviews Dataset")

    f_col1, f_col2, f_col3 = st.columns(3)
    sentiment_filter = f_col1.selectbox("Filter by Sentiment", ["All", "Positive", "Negative"])
    categories = ["All"] + sorted(df["category"].dropna().unique().tolist()) if "category" in df.columns else ["All"]
    category_filter = f_col2.selectbox("Filter by Category", categories)
    row_limit = f_col3.slider("Rows to Display", min_value=10, max_value=100, value=25, step=5)

    filtered = df.copy()
    if sentiment_filter != "All":
        filtered = filtered[filtered["sentiment"] == sentiment_filter]
    if category_filter != "All" and "category" in filtered.columns:
        filtered = filtered[filtered["category"] == category_filter]

    display_cols = [
        c
        for c in ["review_id", "product_name", "category", "rating", "review_text", "cleaned_text", "sentiment"]
        if c in filtered.columns
    ]
    st.dataframe(filtered[display_cols].head(row_limit), width="stretch", hide_index=True)

    with st.expander("📘 How This Beginner ML Project Works (Step-by-Step)"):
        st.markdown(
            """
            1. **Load & Clean Data (`src/preprocessing.py`)**: Reads the CSV, removes empty/missing rows and duplicate reviews, and normalizes text (lowercase, strip HTML/URLs/punctuation while preserving negation words like `not` and `no`).
            2. **80/20 Train-Test Split (`src/train.py`)**: Holds out 20% of reviews for unbiased evaluation using stratified sampling.
            3. **TF-IDF Vectorization (`TfidfVectorizer`)**: Converts cleaned review text into numerical importance weights for unigrams and bigrams (e.g., `"not worth"`, `"great value"`), fitted only on training data to avoid leakage.
            4. **Train Two Classifiers**: Fits **Logistic Regression** (discriminative linear classifier) and **Multinomial Naive Bayes** (probabilistic generative baseline).
            5. **Evaluate & Visualize (`src/visualize.py`)**: Computes Accuracy, Precision, Recall, F1-Score, and Confusion Matrices, saving charts to `outputs/figures/`.
            6. **Interactive Inference (`src/predict.py` + `app.py`)**: Loads saved `.joblib` artifacts to classify new user reviews instantly.
            """
        )


def main() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🛍️ Amazon Product Review Sentiment Analysis</div>
            <p class="hero-subtitle">
                Beginner-friendly NLP &amp; Machine Learning dashboard using TF-IDF, Logistic Regression, and Naive Bayes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = ensure_models_trained()
    df, _ = get_cleaned_dataset()
    selected_model = render_sidebar(metrics)

    tab_predict, tab_eval, tab_viz, tab_data = st.tabs([
        "🔍 Live Sentiment Prediction",
        "📊 Model Evaluation",
        "📈 Visualizations",
        "🗂️ Dataset Explorer",
    ])

    with tab_predict:
        render_prediction_tab(selected_model)
    with tab_eval:
        render_evaluation_tab(metrics)
    with tab_viz:
        render_visualizations_tab(metrics)
    with tab_data:
        render_dataset_tab(df)


if __name__ == "__main__":
    main()
