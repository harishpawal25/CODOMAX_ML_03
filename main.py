"""Command-line entry point to run preprocessing, training, evaluation, and charts."""

from __future__ import annotations

from src.config import DATA_PATH, FIGURES_DIR, METRICS_PATH
from src.preprocessing import load_and_clean_data
from src.train import train_and_evaluate
from src.visualize import generate_all_visualizations


def main() -> None:
    print("=" * 68)
    print("  Amazon Product Review Sentiment Analysis - Training Pipeline")
    print("=" * 68)

    # 1. Load & clean dataset
    df, prep_stats = load_and_clean_data(DATA_PATH)
    print("\n[1/4] Data Preprocessing Summary")
    print(f"  - Dataset file            : {prep_stats['dataset_path']}")
    print(f"  - Raw rows loaded         : {prep_stats['raw_rows']}")
    print(f"  - Missing rows removed    : {prep_stats['missing_rows_removed']}")
    print(f"  - Duplicate rows removed  : {prep_stats['duplicate_rows_removed']}")
    print(f"  - Clean rows remaining    : {prep_stats['clean_rows']}")
    print(
        f"  - Class balance           : Positive={prep_stats['positive_count']}, "
        f"Negative={prep_stats['negative_count']}"
    )

    # 2. TF-IDF + Train models + Evaluate
    print("\n[2/4] Training Logistic Regression & Naive Bayes (80/20 split)...")
    results = train_and_evaluate(DATA_PATH)
    split = results["split"]
    print(f"  - Training samples (80%)  : {split['train_samples']}")
    print(f"  - Testing samples (20%)   : {split['test_samples']}")
    print(f"  - TF-IDF vocabulary size  : {split['tfidf_vocab_size']} features")

    # 3. Print evaluation metrics
    print("\n[3/4] Model Evaluation Results (Held-out Test Set)")
    for model_name, metrics in results["models"].items():
        cm = metrics["confusion_matrix"]
        print(f"\n  >> {model_name}")
        print(f"     Accuracy  : {metrics['accuracy'] * 100:.2f}%")
        print(f"     Precision : {metrics['precision'] * 100:.2f}%")
        print(f"     Recall    : {metrics['recall'] * 100:.2f}%")
        print(f"     F1-Score  : {metrics['f1_score'] * 100:.2f}%")
        print(f"     Confusion Matrix [[TN, FP], [FN, TP]]: {cm}")

    print(f"\n  Best Model (by F1-Score): {results['best_model']}")
    print(f"  Saved metrics JSON to   : {METRICS_PATH}")

    # 4. Generate charts
    print("\n[4/4] Generating Matplotlib & Seaborn visualizations...")
    chart_paths = generate_all_visualizations(df, results, FIGURES_DIR)
    for path in chart_paths:
        print(f"  - Saved: {path}")

    print("\nPipeline complete! Launch the dashboard with: streamlit run app.py")


if __name__ == "__main__":
    main()
