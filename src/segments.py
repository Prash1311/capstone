"""Part B: customer segmentation with K-Means.

Usage:  python -m src.segments
Writes data/processed/orders_model.csv, data/processed/customer_segments.csv,
models/segmenter.pkl and docs/_segments.md (tables pasted into the modelling report).
"""
import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")
MODEL_TABLE = os.path.join("data", "processed", "orders_model.csv")
SEGMENT_MAP = os.path.join("data", "processed", "customer_segments.csv")
SEGMENTER = os.path.join("models", "segmenter.pkl")
FINAL_K = 3


def customer_table(feats):
    """One row per customer with the three behaviour columns."""
    return feats.groupby("customer_id")[SEG_COLS].first().reset_index()


def name_segments(profile):
    """Give each cluster a business name from its profile (mean values)."""
    names = {}
    for seg, r in profile.iterrows():
        if r["avg_order_value_inr"] > 600:
            names[seg] = "Premium big-basket regulars"
        elif r["customer_tenure_days"] < 200:
            names[seg] = "New low-frequency customers"
        else:
            names[seg] = "Loyal frequent everyday orderers"
    return names


def main():
    feats = pd.read_csv(FEATURES_PATH)
    cust = customer_table(feats)
    print("customers", len(cust))
    scaler = StandardScaler().fit(cust[SEG_COLS])
    X = scaler.transform(cust[SEG_COLS])
    rows = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": round(km.inertia_, 2),
                     "silhouette": round(silhouette_score(X, km.labels_), 4)})
    ktab = pd.DataFrame(rows)
    print(ktab)
    km = KMeans(n_clusters=FINAL_K, random_state=42, n_init=10).fit(X)
    cust["segment"] = km.labels_
    cust[["customer_id", "segment"]].to_csv(SEGMENT_MAP, index=False)
    model_table = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    assert model_table["segment"].notna().all() and len(model_table) == len(feats)
    model_table.to_csv(MODEL_TABLE, index=False)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": SEG_COLS}, SEGMENTER)

    prof = cust.groupby("segment")[SEG_COLS].mean().round(1)
    prof.insert(0, "customers", cust.groupby("segment").size())
    prof["orders"] = model_table.groupby("segment").size()
    prof["refund_rate_pct"] = (model_table.groupby("segment")["refund_requested"].mean() * 100).round(2)
    names = name_segments(prof)
    prof.insert(0, "name", [names[s] for s in prof.index])
    print(prof)
    with open(os.path.join("docs", "_segments.md"), "w") as f:
        f.write(ktab.to_markdown(index=False) + "\n\n" + prof.to_markdown() + "\n")
    return ktab, prof


def assign_segment(customer_id, row=None):
    """Segment of a customer: lookup in customer_segments.csv, else predict from the three columns."""
    seg = pd.read_csv(SEGMENT_MAP)
    hit = seg.loc[seg.customer_id == customer_id, "segment"]
    if len(hit):
        return int(hit.iloc[0])
    m = joblib.load(SEGMENTER)
    X = m["scaler"].transform(pd.DataFrame([{c: row[c] for c in m["columns"]}]))
    return int(m["kmeans"].predict(X)[0])


if __name__ == "__main__":
    main()
