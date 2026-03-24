# 📰 Fake News Detection — NLP & Machine Learning Project

A complete machine-learning pipeline that classifies news articles as **Fake** or **Real** using classical NLP techniques and a Streamlit web interface.

---

## 📁 Project Structure

```
Fake News/
│
├── Dataset/                          # Raw & processed data
│   ├── Fake.csv                      # Fake news articles
│   ├── True.csv                      # Real news articles
│   ├── merged_news.csv               # (generated) Merged dataset
│   └── preprocessed_news.csv         # (generated) Cleaned dataset
│
├── notebooks/                        # Step-by-step Jupyter notebooks
│   ├── 01_data_loading_and_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_prediction_pipeline.ipynb
│
├── app/                              # Frontend application
│   └── app.py                        # Streamlit web interface
│
├── models/                           # Saved ML artifacts
│   ├── fake_news_model.pkl           # (generated) Best trained model
│   └── tfidf_vectorizer.pkl          # (generated) Fitted TF-IDF vectorizer
│
├── utils/                            # Reusable Python modules
│   ├── __init__.py
│   └── preprocessing.py              # Text cleaning functions
│
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

---

## 🛠️ Technologies Used

| Category | Tools |
|----------|-------|
| Language | Python 3.8+ |
| Data | Pandas, NumPy |
| NLP | NLTK, Scikit-learn (TF-IDF) |
| ML Models | Naive Bayes, Logistic Regression, Linear SVM |
| Visualization | Matplotlib, Seaborn, WordCloud |
| Frontend | Streamlit |
| Serialization | Joblib |
| Notebooks | Jupyter Notebook |

---

## 📊 Dataset Information

The project uses the **Fake and Real News Dataset** consisting of two CSV files:

| File | Description | Label |
|------|-------------|-------|
| `Fake.csv` | Fake/unreliable news articles | 0 |
| `True.csv` | Real/genuine news articles | 1 |

**Columns:** `title`, `text`, `subject`, `date`

Combined, the dataset contains **~44,000+ articles**.

---

## 🚀 Getting Started

### 1. Clone / Download the Project

```bash
cd "Fake News"
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download NLTK Data (automatic, but just in case)

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

---

## 📓 Running the Notebooks

Run the notebooks **in order** from the `notebooks/` directory:

```bash
cd notebooks
jupyter notebook
```

Then open and execute each notebook sequentially:

| # | Notebook | Purpose |
|---|----------|---------|
| 01 | Data Loading & Understanding | Load CSVs, merge, explore |
| 02 | Data Preprocessing | Clean and normalize text |
| 03 | EDA | Visualize distributions, word clouds |
| 04 | Feature Engineering | TF-IDF vectorization, train/test split |
| 05 | Model Training | Train NB, LR, SVM; select best |
| 06 | Model Evaluation | Metrics, confusion matrix, comparison |
| 07 | Prediction Pipeline | End-to-end prediction function, demo |

> **Important:** Run notebooks **from inside the `notebooks/` folder** so relative paths work correctly.

---

## 🌐 Launching the Frontend

After running all notebooks (which saves the model and vectorizer), launch the Streamlit app:

```bash
# From the project root folder
streamlit run app/app.py
```

The app will open in your browser at `http://localhost:8501`.

### Frontend Features
- ✍️ Text area to paste any news article
- 📝 Example text buttons (fake & real)
- 🔍 One-click prediction
- 📊 Confidence score display
- 🔎 Preprocessing details expander
- ⚠️ Empty input validation

---

## 🔄 ML Pipeline Overview

```
Raw Text
  │
  ▼
Preprocessing (lowercase, remove URLs/HTML/punctuation/stopwords, lemmatize)
  │
  ▼
TF-IDF Vectorization (50K features, unigrams + bigrams)
  │
  ▼
Classification Model (best of: Naive Bayes / Logistic Regression / Linear SVM)
  │
  ▼
Prediction: Fake (0) or Real (1) + Confidence Score
```

---

## 📝 Sample Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter notebooks
cd notebooks && jupyter notebook

# Run the Streamlit frontend
streamlit run app/app.py
```

---

## 📌 Notes

- All file paths are **relative** — no manual path editing needed.
- The project uses **classical ML only** (no deep learning).
- Models are saved with `joblib` for fast serialization.
- The `utils/preprocessing.py` module is shared between notebooks and the frontend.
- NLTK data is downloaded automatically on first run.

---

## 📄 License

This project is for educational purposes.
