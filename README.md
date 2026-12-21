# 🛍️ Amazon Product Review Sentiment Analysis

A complete, beginner-friendly **Natural Language Processing (NLP) & Machine Learning** project that classifies Amazon product reviews into **Positive** or **Negative** sentiments using Python, TF-IDF, Logistic Regression, Multinomial Naive Bayes, Matplotlib/Seaborn visualizations, and an interactive **Streamlit** dashboard.

---

## 🎯 Project Objective

Automatically read customer product reviews, convert raw English text into meaningful numerical features with **TF-IDF**, train and compare two classic machine learning classifiers (**Logistic Regression** and **Naive Bayes**), evaluate them on unseen test reviews, and provide an interactive web app where anyone can test new reviews in real time.

---

## 🧰 Technology Stack

- **Language:** Python 3.10+
- **Environment:** VS Code / Google Colab
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning & NLP:** Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `MultinomialNB`)
- **Visualization:** Matplotlib, Seaborn
- **Web Dashboard:** Streamlit
- **Model Persistence:** Joblib

---

## 📁 Project Structure

```text
amazon-product-review-sentiment-analysis/
├── data/
│   └── amazon_reviews.csv                 # Ready-to-run Amazon product reviews CSV
├── models/
│   ├── logistic_regression_model.joblib   # Trained Logistic Regression classifier
│   ├── naive_bayes_model.joblib           # Trained Multinomial Naive Bayes classifier
│   ├── tfidf_vectorizer.joblib            # Fitted TF-IDF vectorizer (unigrams + bigrams)
│   └── model_metrics.json                 # Real evaluation metrics & confusion matrices
├── notebooks/
│   └── Amazon_Sentiment_Analysis_Colab.ipynb  # Step-by-step Colab / Jupyter notebook
├── outputs/
│   └── figures/
│       ├── sentiment_distribution.png
│       ├── rating_vs_sentiment.png
│       ├── model_comparison.png
│       ├── confusion_matrix_logistic_regression.png
│       ├── confusion_matrix_naive_bayes.png
│       └── top_tfidf_features.png
├── src/
│   ├── __init__.py
│   ├── config.py                          # Paths, constants, 80/20 split, random seed
│   ├── preprocessing.py                   # CSV loading, cleaning, deduplication, text normalization
│   ├── train.py                           # TF-IDF vectorization, training, evaluation, saving
│   ├── visualize.py                       # Matplotlib & Seaborn visualization scripts
│   └── predict.py                         # Real-time prediction helper for new reviews
├── tests/
│   └── test_pipeline.py                   # Automated unit & integration tests
├── app.py                                 # Interactive Streamlit web dashboard
├── main.py                                # Single-command CLI training & visualization runner
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset & Kaggle Download Instructions

### Option A: Use the Included Ready-to-Run Dataset (Zero Setup)
This repository includes `data/amazon_reviews.csv` (**1,448 raw rows** across Electronics, Home & Kitchen, Books, Beauty & Personal Care, and Sports & Outdoors). It intentionally includes **16 incomplete/missing rows** and **duplicate reviews** so you can observe the data-cleaning pipeline in action.

### Option B: Scale Up with a Public Kaggle Dataset
`src/preprocessing.py` automatically recognizes standard Kaggle column names (`Text`/`Score`, `reviewText`/`overall`, or `reviews.text`/`reviews.rating`), drops 3-star neutral reviews, and maps 4–5 stars to `Positive` and 1–2 stars to `Negative`.

1. Download a public Amazon reviews CSV from Kaggle, such as:
   - [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (`Reviews.csv`)
   - [Consumer Reviews of Amazon Products](https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products)
2. Replace `data/amazon_reviews.csv` with your downloaded CSV (or update `DATA_PATH` in `src/config.py`).
3. Re-run `python main.py` to retrain both models on the new dataset.

---

## 🚀 Installation & How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/amazon-product-review-sentiment-analysis.git
cd amazon-product-review-sentiment-analysis
```

### 2. Create a Virtual Environment (Recommended)
```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Preprocessing, Training, Evaluation & Chart Generation
```bash
python main.py
```
This single command:
1. Loads and cleans `data/amazon_reviews.csv`.
2. Splits the cleaned reviews into **80% training** and **20% testing**.
3. Fits **TF-IDF** on training text and trains **Logistic Regression** and **Naive Bayes**.
4. Saves trained `.joblib` artifacts and `models/model_metrics.json`.
5. Generates all 6 evaluation & exploratory charts inside `outputs/figures/`.

### 5. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open the local URL printed in your terminal (usually `http://localhost:8501`) to:
- Enter custom Amazon reviews (or batch reviews) and get instant **Positive / Negative** predictions with confidence bars and matched TF-IDF tokens.
- Compare **Logistic Regression** vs **Naive Bayes** metrics and confusion matrices.
- Explore dataset visualizations and inspect cleaned vs raw reviews.

### 6. Run Tests
```bash
python -m unittest discover -s tests -v
```

### 7. Run in Google Colab
Open `notebooks/Amazon_Sentiment_Analysis_Colab.ipynb` in Google Colab, upload `data/amazon_reviews.csv` to the Colab session storage, and run all cells top to bottom.

---

## 📈 Observed Pipeline & Evaluation Results

Running `python main.py` on the included `data/amazon_reviews.csv` produces the following verified results:

### Data Preprocessing Summary
| Metric | Value |
| --- | ---: |
| Raw rows loaded | 1,448 |
| Missing/empty rows removed | 16 |
| Duplicate rows removed | 41 |
| Clean rows remaining | 1,391 |
| Positive reviews | 691 |
| Negative reviews | 700 |
| Training samples (80%) | 1,112 |
| Testing samples (20%) | 279 |
| TF-IDF vocabulary size | 2,529 features |

### Model Evaluation (20% Held-Out Test Set)
| Model | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | --- |
| **Logistic Regression** | 98.57% | 98.56% | 98.56% | 98.56% | `[[138, 2], [2, 137]]` |
| **Naive Bayes** | 98.57% | 98.56% | 98.56% | 98.56% | `[[138, 2], [2, 137]]` |

---

## 🧠 Beginner Guide: Key Concepts Explained

1. **Why keep negation words (`not`, `no`, `never`)?**
   Standard stopword lists often remove `"not"`, turning `"not good"` into `"good"`. Our custom stopword filter in `src/preprocessing.py` preserves negations and combines with TF-IDF bigrams (`ngram_range=(1, 2)`) so phrases like `"not worth"` and `"not good"` carry strong negative weights.
2. **What is TF-IDF?**
   **Term Frequency-Inverse Document Frequency** assigns higher scores to words/bigrams that appear frequently in a specific review but rarely across every review (such as `"disappointed"`, `"refund"`, `"recommended"`), converting text into numerical vectors for Scikit-learn.
3. **Why fit TF-IDF only on `X_train`?**
   Fitting on the full dataset before splitting would leak test vocabulary statistics into training (**data leakage**). We fit on `X_train` and only `.transform()` on `X_test`.
4. **Logistic Regression vs. Naive Bayes:**
   - **Logistic Regression** learns direct positive/negative feature weights for each word and bigram.
   - **Multinomial Naive Bayes** uses word probabilities via Bayes' theorem and serves as a fast, classic NLP baseline.
