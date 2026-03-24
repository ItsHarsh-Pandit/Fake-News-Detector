"""
app.py — Streamlit Frontend for Fake News Detection
=====================================================
A clean, interactive web interface for classifying news articles
as Fake or Real using the trained ML model.

Run from project root:
    streamlit run app/app.py
"""

import streamlit as st
import joblib
import os
import sys

# ── Resolve project root so imports work regardless of launch location ────────
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.preprocessing import clean_text

# ── Paths to saved artifacts ──────────────────────────────────────────────────
MODEL_PATH      = os.path.join(PROJECT_ROOT, "models", "fake_news_model.pkl")
VECTORIZER_PATH = os.path.join(PROJECT_ROOT, "models", "tfidf_vectorizer.pkl")


# ── Load model & vectorizer (cached so they load only once) ──────────────────
@st.cache_resource
def load_artifacts():
    """Load the trained model and TF-IDF vectorizer from disk."""
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_news(text: str, model, vectorizer) -> dict:
    """
    Full prediction pipeline:
      Raw text → clean → TF-IDF → model prediction
    """
    cleaned  = clean_text(text)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]

    # Confidence score
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        confidence = round(max(proba) * 100, 2)
    elif hasattr(model, "decision_function"):
        decision = model.decision_function(features)[0]
        # Normalize decision function to a rough 0-100 scale
        import numpy as np
        confidence = round(min(abs(decision) / 3 * 100, 100), 2)

    label = "Real News ✅" if prediction == 1 else "Fake News ❌"
    return {"prediction": prediction, "label": label, "confidence": confidence}


# ══════════════════════════════════════════════════════════════════════════════
#  STREAMLIT UI
# ══════════════════════════════════════════════════════════════════════════════

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered",
)

# ── Custom CSS for styling ────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 1rem 0;
    }
    .fake-result {
        background-color: #fde8e8;
        border: 2px solid #e74c3c;
    }
    .real-result {
        background-color: #e8fde8;
        border: 2px solid #2ecc71;
    }
    .confidence-text {
        font-size: 1.1rem;
        color: #555;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("<div class='main-header'>", unsafe_allow_html=True)
st.title("📰 Fake News Detector")
st.markdown("*Paste a news article below and let the ML model classify it as **Fake** or **Real**.*")
st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# ── Load model ────────────────────────────────────────────────────────────────
try:
    model, vectorizer = load_artifacts()
except FileNotFoundError:
    st.error(
        "🚨 **Model files not found!**\n\n"
        "Please run the notebooks (01–07) first to train and save the model.\n\n"
        "Expected files:\n"
        f"- `{MODEL_PATH}`\n"
        f"- `{VECTORIZER_PATH}`"
    )
    st.stop()

# ── Example texts ─────────────────────────────────────────────────────────────
EXAMPLE_FAKE = (
    "BREAKING: Secret government documents reveal aliens are controlling the White House. "
    "Top officials have been replaced by extraterrestrial beings according to anonymous sources. "
    "You WON'T BELIEVE what they found!!! SHARE before this gets deleted!!!"
)

EXAMPLE_REAL = (
    "The Federal Reserve announced a 0.25 percentage point interest rate increase on Wednesday, "
    "citing continued economic growth and low unemployment figures. Chair Jerome Powell stated "
    "that the committee remains committed to its dual mandate of maximum employment and price stability."
)

# ── Example buttons ───────────────────────────────────────────────────────────
st.markdown("#### 💡 Try an example:")
col1, col2 = st.columns(2)

with col1:
    if st.button("📝 Load Fake News Example", use_container_width=True):
        st.session_state["news_input"] = EXAMPLE_FAKE

with col2:
    if st.button("📝 Load Real News Example", use_container_width=True):
        st.session_state["news_input"] = EXAMPLE_REAL

# ── Text input ────────────────────────────────────────────────────────────────
st.markdown("#### ✍️ Enter news text:")
news_text = st.text_area(
    label="Paste your news article or headline here",
    value=st.session_state.get("news_input", ""),
    height=200,
    placeholder="Paste a news article, headline, or any text you want to check...",
    label_visibility="collapsed",
)

# ── Predict button ────────────────────────────────────────────────────────────
predict_clicked = st.button("🔍 Analyze", type="primary", use_container_width=True)

if predict_clicked:
    if not news_text or not news_text.strip():
        st.warning("⚠️ Please enter some text before clicking Analyze.")
    else:
        with st.spinner("Analyzing the text..."):
            result = predict_news(news_text, model, vectorizer)

        # Display result
        st.markdown("---")
        st.markdown("### 📊 Result")

        if result["prediction"] == 0:
            st.markdown(
                f"<div class='result-box fake-result'>"
                f"<h2 style='color: #e74c3c; margin: 0;'>❌ Fake News</h2>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='result-box real-result'>"
                f"<h2 style='color: #2ecc71; margin: 0;'>✅ Real News</h2>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Confidence score
        if result["confidence"] is not None:
            st.markdown(
                f"<p class='confidence-text'>🎯 Confidence: <strong>{result['confidence']}%</strong></p>",
                unsafe_allow_html=True,
            )

        # Expander with details
        with st.expander("🔎 See preprocessing details"):
            cleaned = clean_text(news_text)
            st.markdown("**Original text (first 500 chars):**")
            st.text(news_text[:500])
            st.markdown("**Cleaned text (first 500 chars):**")
            st.text(cleaned[:500])

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align: center; color: #888;'>"
    "Built with ❤️ using Streamlit, Scikit-learn & NLP<br>"
    "Fake News Detection — ML Project"
    "</p>",
    unsafe_allow_html=True,
)
