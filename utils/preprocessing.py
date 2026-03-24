"""
preprocessing.py
-----------------
Reusable text preprocessing utilities for the Fake News Detection project.
This module contains functions for cleaning and normalizing news article text.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Download required NLTK data (only runs once) ──────────────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# ── Pre-initialize reusable objects ────────────────────────────────────────────
STOP_WORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Clean a single piece of text through the following pipeline:
      1. Convert to lowercase
      2. Remove URLs
      3. Remove HTML tags
      4. Remove punctuation
      5. Remove digits / numbers
      6. Remove extra whitespace
      7. Remove English stopwords
      8. Apply lemmatization (chosen over stemming for readability)

    Parameters
    ----------
    text : str
        The raw text to clean.

    Returns
    -------
    str
        The cleaned and normalized text.
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # 3. Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # 4. Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 5. Remove digits
    text = re.sub(r"\d+", "", text)

    # 6. Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # 7. Remove stopwords  &  8. Lemmatize
    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in STOP_WORDS
    ]

    return " ".join(tokens)
