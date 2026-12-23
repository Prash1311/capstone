"""Part A: reading, auditing and cleaning the raw order data.

Usage:  python -m src.data   (writes docs/data_audit.md tables and data/processed/orders_clean.csv)
"""
import os
import pandas as pd

RAW_ORDERS = os.path.join("data", "raw", "orders.csv")
RAW_TICKETS = os.path.join("data", "raw", "tickets.csv")
CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
DATE_FORMAT = "%d-%m-%Y"


def read_orders(path=RAW_ORDERS):
    """Read the orders CSV into a DataFrame (order_date stays text here)."""
    return pd.read_csv(path)


def read_tickets(path=RAW_TICKETS):
    """Read the tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return a dict with shape, dtypes, missing counts, duplicate count and describe()."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(s):
    """Lower and upper fences of the 1.5 x IQR rule."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df):
    """Deduplicate, parse dates, impute missing values and flag high-value outliers.

    - exact duplicate rows removed (first occurrence kept)
    - order_date parsed with the explicit format DD-MM-YYYY
    - restaurant_rating and customer_age filled with their medians
    - is_high_value_order = order_value_inr outside the 1.5 x IQR fences (rows kept)
    """
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    for col in ["restaurant_rating", "customer_age"]:
        out[col] = out[col].fillna(out[col].median())
    lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)
    out = out.reset_index(drop=True)
    assert len(out) == out["order_id"].nunique()
    assert out.isna().sum().sum() == 0
    return out


def _md(df, index=True):
    return df.to_markdown(index=index)


if __name__ == "__main__":
    raw = read_orders()
    a = audit_orders(raw)
    print("shape", a["shape"], "duplicates", a["duplicates"])
    print(a["missing"][a["missing"] > 0])
    clean = clean_orders(raw)
    os.makedirs(os.path.dirname(CLEAN_ORDERS), exist_ok=True)
    clean.to_csv(CLEAN_ORDERS, index=False)
    lo, hi = iqr_fences(clean["order_value_inr"])
    med_r = raw.drop_duplicates()["restaurant_rating"].median()
    med_a = raw.drop_duplicates()["customer_age"].median()
    print("clean", clean.shape, "missing", int(clean.isna().sum().sum()),
          "high_value", int(clean.is_high_value_order.sum()), "fences", lo, hi,
          "median rating", med_r, "median age", med_a)
    # machine-generated tables for docs/data_audit.md
    with open(os.path.join("docs", "_audit_tables.md"), "w") as f:
        f.write(f"Shape: {a['shape'][0]} rows x {a['shape'][1]} columns\n\n")
        f.write(f"Fully duplicated rows: {a['duplicates']}\n\n")
        tbl = pd.DataFrame({"dtype": a["dtypes"], "missing": a["missing"]})
        f.write(_md(tbl) + "\n\n")
        f.write(_md(a["describe"].T.round(3)) + "\n\n")
        f.write(f"Clean: {clean.shape}, missing={int(clean.isna().sum().sum())}, "
                f"unique order_id={clean.order_id.nunique()}, high_value={int(clean.is_high_value_order.sum())}, "
                f"fences=({lo}, {hi}), median rating={med_r}, median age={med_a}\n")
