"""Part E: the four agent tools. Each returns a dictionary and never raises on bad input."""
import os
import re
from functools import lru_cache

import pandas as pd

from src.data import CLEAN_ORDERS

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
LATE_30, LATE_60 = 30, 60
COMP_30, COMP_60 = 50, 100


@lru_cache(maxsize=1)
def _orders():
    df = pd.read_csv(CLEAN_ORDERS)
    return df.set_index("order_id", drop=False)


def _lookup(order_id):
    if not isinstance(order_id, str) or not ORDER_ID_RE.fullmatch(order_id):
        return None, {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    df = _orders()
    if order_id not in df.index:
        return None, {"error": f"order {order_id} not found"}
    return df.loc[order_id], None


def get_order_details(order_id):
    """Look up an order in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min,
    order_value_inr and membership_level, or {"error": ...} for a malformed or unknown ID.
    """
    row, err = _lookup(order_id)
    if err:
        return err
    return {"order_id": order_id, "city": row["city"], "payment_mode": row["payment_mode"],
            "promised_eta_min": int(row["promised_eta_min"]), "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": int(row["order_value_inr"]), "membership_level": row["membership_level"]}


def compensation_for_delay(delay_min):
    """Policy P01: >= 60 min late -> INR 100, >= 30 min -> INR 50, otherwise INR 0."""
    if delay_min >= LATE_60:
        return COMP_60
    if delay_min >= LATE_30:
        return COMP_30
    return 0


def check_delay_compensation(order_id):
    """Apply policy P01 to an order. Returns order_id, delay_min, compensation_inr, policy_id (or error)."""
    d = get_order_details(order_id)
    if "error" in d:
        return d
    return {"order_id": order_id, "delay_min": d["delay_min"],
            "compensation_inr": compensation_for_delay(d["delay_min"]), "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Build the order's features (Part A functions), score it with models/model_v2.pkl.

    Returns order_id, risk_probability, threshold, is_high_risk (probability >= RISK_THRESHOLD), or error.
    """
    row, err = _lookup(order_id)
    if err:
        return err
    from src.predict import RISK_THRESHOLD, predict_one
    p = predict_one(row.drop(labels=["refund_requested"]).to_dict(), version="v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "threshold": RISK_THRESHOLD,
            "is_high_risk": bool(p >= RISK_THRESHOLD), "model_version": "v2"}


def search_policy(query):
    """Top-3 policy sections for a query (Part D retrieval): list of chunk_id, text, score."""
    from src.rag import retrieve
    hits = retrieve(query, k=3)
    return {"query": query, "results": [{"chunk_id": h["chunk_id"], "text": h["text"],
                                         "score": round(h["score"], 4)} for h in hits]}
