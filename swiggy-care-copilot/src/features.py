"""Part A: feature engineering on the cleaned orders.

Usage:  python -m src.features   (writes data/processed/orders_features.csv)
"""
import os
import numpy as np
import pandas as pd

FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")

MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_EDGES = [0.0, 2.0, 4.0, 7.0, 10.0, 15.0]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-7km", "7-10km", "10-15km"]

# fixed category lists so a single order produces the same one-hot columns as the full table
NOMINAL_LEVELS = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    """Return a new feature DataFrame built from cleaned orders (no scaling here)."""
    df = df.copy()
    if not np.issubdtype(df["order_date"].dtype, np.datetime64):
        df["order_date"] = pd.to_datetime(df["order_date"])
    out = pd.DataFrame(index=df.index)
    out["order_id"] = df["order_id"]
    out["customer_id"] = df["customer_id"]
    # date-time
    out["order_month"] = df["order_date"].dt.month
    out["order_dayofweek"] = df["order_date"].dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    # numeric originals used by the model
    for c in ["order_hour", "items_count", "order_value_inr", "delivery_distance_km",
              "promised_eta_min", "actual_delivery_min", "restaurant_rating", "customer_age",
              "customer_tenure_days", "orders_last_90d", "avg_order_value_inr"]:
        out[c] = df[c]
    if "is_high_value_order" in df:
        out["is_high_value_order"] = df["is_high_value_order"].astype(int)
    # derived
    out["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / df["promised_eta_min"]
    out["value_per_item"] = df["order_value_inr"] / df["items_count"]
    # binned
    out["distance_band"] = pd.cut(df["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, include_lowest=True).astype(str)
    out["distance_band_code"] = out["distance_band"].map({l: i for i, l in enumerate(DISTANCE_LABELS)})
    # ordinal
    out["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_ORDER).astype(int)
    # one-hot (explicit levels)
    for col, levels in NOMINAL_LEVELS.items():
        for lv in levels:
            out[f"{col}_{lv}"] = (df[col] == lv).astype(int)
    if "refund_requested" in df:
        out["refund_requested"] = df["refund_requested"]
    assert out["distance_band"].isin(DISTANCE_LABELS).all(), "distance outside bands"
    return out


if __name__ == "__main__":
    from src.data import CLEAN_ORDERS
    clean = pd.read_csv(CLEAN_ORDERS, parse_dates=["order_date"])
    feats = build_features(clean)
    feats.to_csv(FEATURES_PATH, index=False)
    print(feats.shape)
    print(feats["distance_band"].value_counts().sort_index())
    print("missing", int(feats.isna().sum().sum()))
