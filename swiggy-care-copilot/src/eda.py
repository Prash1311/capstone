"""Part A: EDA numbers for docs/eda_findings.md.  Usage: python -m src.eda"""
import pandas as pd
from src.data import read_orders, iqr_fences

COLS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def main():
    df = read_orders().drop_duplicates()
    lines = []
    five = pd.DataFrame({c: df[c].quantile([0, .25, .5, .75, 1]).values for c in COLS},
                        index=["min", "Q1", "median", "Q3", "max"]).T
    five["skew"] = [df[c].skew() for c in COLS]
    lines += ["## (a) Five-number summary (unique orders, missing ignored)\n", five.round(3).to_markdown(), ""]
    rows = []
    for c in COLS:
        s = df[c].dropna()
        lo, hi = iqr_fences(s)
        rows.append({"column": c, "lower_fence": lo, "upper_fence": hi,
                     "below": int((s < lo).sum()), "above": int((s > hi).sum()),
                     "outliers": int(((s < lo) | (s > hi)).sum())})
    lines += ["## (b) Outliers by 1.5 x IQR\n", pd.DataFrame(rows).round(3).to_markdown(index=False), ""]
    num = df.select_dtypes("number")
    corr = num.corr()["refund_requested"].drop("refund_requested")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    lines += ["## (c) Correlation with refund_requested (sorted by |r|)\n",
              corr.round(4).to_frame("pearson_r").to_markdown(), ""]
    lines.append("## (d) Refund rate (%) by group\n")
    for g in ["city_tier", "payment_mode", "weather"]:
        t = df.groupby(g)["refund_requested"].agg(orders="count", refunds="sum", rate="mean")
        t["rate_pct"] = (t.pop("rate") * 100).round(2)
        lines += [f"### {g}\n", t.to_markdown(), ""]
    lines.append(f"Overall refund rate: {df.refund_requested.mean()*100:.3f}% ({df.refund_requested.sum()} of {len(df)})")
    text = "\n".join(lines)
    print(text)
    return text


if __name__ == "__main__":
    with open("docs/_eda_tables.md", "w") as f:
        f.write(main())
