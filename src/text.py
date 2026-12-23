"""Part C: ticket text cleaning, TF-IDF, two classifiers and classify_ticket().

Usage:  python -m src.text   (trains both classifiers, writes models/ and docs/_text_tables.md)
"""
import math
import os
import re
import string
from functools import lru_cache

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
ORDER_RE = re.compile(r"(order\s*)?#?\s*ord\d+")
HASHTAG_RE = re.compile(r"#\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")          # punctuation and digits
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)
_STEMMER = PorterStemmer()

CATEGORIES = ["late_delivery", "wrong_or_missing_item", "payment_failure",
              "refund_status", "food_quality", "app_or_account"]
TFIDF_MODEL = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL = os.path.join("models", "ticket_mlp_v1.pt")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
ROUTING_CLASSIFIER = "mlp"        # chosen in docs/text_report.md


def clean_text(s):
    """Lowercase; strip URLs, mentions, order references, hashtags; strip punctuation/digits; tokenise.

    Returns a list of word tokens.
    """
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = ORDER_RE.sub(" ", s)        # before hashtags so "order #ORD000123" goes as a whole
    s = HASHTAG_RE.sub(" ", s)
    s = s.translate(str.maketrans({c: " " for c in string.punctuation}))
    s = NON_LETTER_RE.sub(" ", s)    # digits and any remaining symbol
    return s.split()


def light_clean(s):
    """clean_text joined back into a string (used for sentence embeddings, no stemming)."""
    return " ".join(clean_text(s))


def preprocess(s):
    """clean_text + stop-word removal (scikit-learn English list) + Porter stemming. Returns tokens."""
    return [_STEMMER.stem(t) for t in clean_text(s) if t not in STOP_WORDS]


def preprocess_join(texts):
    """Vectorised helper for the scikit-learn pipeline: list of texts -> list of preprocessed strings."""
    return [" ".join(preprocess(t)) for t in texts]


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in document `doc_index` of `corpus` (a list of token lists).

    tf  = count(term in doc) / total terms in doc
    idf = log(N / number of docs containing term)   (natural log)
    """
    doc = corpus[doc_index]
    tf = doc.count(term) / len(doc) if doc else 0.0
    df = sum(1 for d in corpus if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(corpus) / df)


# ---------------------------------------------------------------- embeddings + MLP
@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL_NAME, device="cpu")


def embed(texts):
    """384-dim sentence embeddings (numpy array) of lightly cleaned texts."""
    E = get_embedder().encode(list(texts), batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    assert E.shape[1] == 384, E.shape
    return E


def make_mlp(n_in=384, n_hidden=128, n_out=6, p_drop=0.3):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(n_hidden, n_out))


@lru_cache(maxsize=1)
def _load_tfidf():
    import joblib
    return joblib.load(TFIDF_MODEL)


@lru_cache(maxsize=1)
def _load_mlp():
    import torch
    net = make_mlp()
    net.load_state_dict(torch.load(MLP_MODEL, map_location="cpu"))
    net.eval()
    return net


def classify_ticket(text):
    """Route a ticket: returns (category, confidence) using the chosen classifier."""
    if ROUTING_CLASSIFIER == "tfidf":
        pipe = _load_tfidf()
        proba = pipe.predict_proba([text])[0]
        i = int(np.argmax(proba))
        return str(pipe.classes_[i]), float(proba[i])
    import torch
    with torch.no_grad():
        logits = _load_mlp()(torch.tensor(embed([light_clean(text)]), dtype=torch.float32))
        proba = torch.softmax(logits, dim=1)[0].numpy()
    i = int(np.argmax(proba))
    return CATEGORIES[i], float(proba[i])
