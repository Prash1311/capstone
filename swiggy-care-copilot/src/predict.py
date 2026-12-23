"""Parts B and F: loading versioned models and scoring orders.

predict_one(order_dict)            -> risk probability of one cleaned order (real-time)
predict_batch(input_csv, out_csv)  -> probabilities + flags for a whole file (batch)
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.segments import SEGMENT_MAP, SEGMENTER
from src.train import model_matrix

RISK_THRESHOLD = 0.2          # cheapest threshold in the Part B cost table (docs/modelling_report.md)
DEFAULT_VERSION = "v2"
MODEL_FILES = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}

_MODELS = {}
_SEGMENTS = None
_SEGMENTER = None


def load_model(version=DEFAULT_VERSION):
    """Load models/model_v1.pkl or models/model_v2.pkl (cached after the first call)."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {list(MODEL_FILES)}")
    if version not in _MODELS:
        _MODELS[version] = joblib.load(MODEL_FILES[version])
    return _MODELS[version]


def _segment_lookup():
    global _SEGMENTS, _SEGMENTER
    if _SEGMENTS is None:
        _SEGMENTS = pd.read_csv(SEGMENT_MAP).set_index("customer_id")["segment"].to_dict()
        _SEGMENTER = joblib.load(SEGMENTER)
    return _SEGMENTS, _SEGMENTER


def attach_segments(orders):
    """Segment per order: customer_segments.csv lookup, falling back to the saved K-Means for new customers."""
    seg_map, segmenter = _segment_lookup()
    seg = orders["customer_id"].map(seg_map)
    unknown = seg.isna()
    if unknown.any():
        X = segmenter["scaler"].transform(orders.loc[unknown, segmenter["columns"]])
        seg.loc[unknown] = segmenter["kmeans"].predict(X)
    return seg.astype(int)


def _features(orders):
    orders = orders.copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"], format="mixed", dayfirst=False)
    feats = build_features(orders)
    feats["segment"] = attach_segments(orders).values
    X = model_matrix(feats)
    return X


def _proba(X, version):
    model = load_model(version)
    cols = list(model.feature_names_in_)
    return model.predict_proba(X[cols])[:, 1]


def predict_one(order_dict, version=DEFAULT_VERSION):
    """Risk probability (float) for one cleaned order given as a dict (refund_requested not needed)."""
    order = {k: v for k, v in order_dict.items() if k != "refund_requested"}
    X = _features(pd.DataFrame([order]))
    return float(_proba(X, version)[0])


def predict_batch(input_csv, output_csv, version=DEFAULT_VERSION):
    """Score every order in input_csv; write order_id, risk_probability, is_risky to output_csv.

    Returns the in-memory probabilities as a DataFrame (order_id, risk_probability, is_risky).
    """
    orders = pd.read_csv(input_csv)
    X = _features(orders.drop(columns=["refund_requested"], errors="ignore"))
    prob = _proba(X, version)
    out = pd.DataFrame({"order_id": orders["order_id"], "risk_probability": prob,
                        "is_risky": prob >= RISK_THRESHOLD})
    out.to_csv(output_csv, index=False)
    return out


if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "processed", "orders_clean.csv")
    outp = sys.argv[2] if len(sys.argv) > 2 else os.path.join("data", "processed", "risk_scores.csv")
    res = predict_batch(inp, outp)
    print(res.head(), "\nflagged:", int(res.is_risky.sum()), "of", len(res))
