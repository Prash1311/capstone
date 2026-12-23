"""Part F: call the running API, time it, and time predict_one vs predict_batch.

Usage (server already running):  python -m src.api_log   (writes docs/_api_tables.md)
"""
import json
import time

import httpx
import numpy as np
import pandas as pd

from src.predict import predict_batch, predict_one

BASE = "http://127.0.0.1:8000"
OUT = []


def say(*p):
    t = " ".join(str(x) for x in p)
    print(t)
    OUT.append(t)


def order_payload(order_id):
    df = pd.read_csv("data/processed/orders_clean.csv")
    r = df[df.order_id == order_id].iloc[0].drop(["refund_requested", "is_high_value_order"]).to_dict()
    r["order_date"] = str(r["order_date"])[:10]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}


def call(client, path, payload, label):
    t0 = time.perf_counter()
    resp = client.post(BASE + path, json=payload)
    ms = (time.perf_counter() - t0) * 1000
    body = resp.json()
    say(f"#### {label}\n\n`POST {path}` - HTTP {resp.status_code} - **{ms:.1f} ms**\n")
    say("Request:\n```json\n" + json.dumps(payload, indent=2) + "\n```\nResponse:\n```json\n"
        + json.dumps(body, indent=2) + "\n```\n")
    return ms


def main():
    with httpx.Client(timeout=60) as c:
        h = c.get(BASE + "/health").json()
        say(f"`GET /health` -> `{json.dumps(h)}`\n")
        c.post(BASE + "/triage", json={"text": "warm up"})   # loads the embedding model once (not logged)
        say("(One untimed warm-up call to /triage was made first so that the one-off model loading is not "
            "counted in the timings below.)\n")
        say("### POST /predict-risk\n")
        call(c, "/predict-risk", order_payload("ORD000266"), "1. Valid order ORD000266 (104 minutes late)")
        call(c, "/predict-risk", order_payload("ORD000002"), "2. Valid order ORD000002 (8 minutes late)")
        bad = order_payload("ORD000047")
        bad["order_id"] = "ORD47"
        bad["payment_mode"] = "Bitcoin"
        del bad["restaurant_rating"]
        call(c, "/predict-risk", bad, "3. Invalid: malformed order_id, unknown payment_mode, missing restaurant_rating")
        say("### POST /triage\n")
        call(c, "/triage", {"text": "my order has not arrived and it is late"}, "1. Late delivery ticket")
        call(c, "/triage", {"text": "UPI money got debited twice but the app says payment pending"}, "2. Payment ticket")
        call(c, "/triage", {"text": "   "}, "3. Invalid: blank text")
        call(c, "/triage", {"message": "wrong field name"}, "4. Invalid: missing text field")
        say("### POST /ask\n")
        call(c, "/ask", {"message": "Hi, I am Aarav from Pune. My order ORD000266 was very late.", "session_id": "demo-1"},
             "1. Order compensation question (session demo-1)")
        call(c, "/ask", {"message": "Also what is the refund timeline for UPI?", "session_id": "demo-1"},
             "2. Policy question in the same session")
        call(c, "/ask", {"message": "Remind me which order I complained about and what is my name?", "session_id": "demo-1"},
             "3. Memory question in the same session")
        call(c, "/ask", {"message": "Where is ORD00026?", "session_id": "demo-2"},
             "4. Valid request, malformed order ID refused politely by the agent")
        call(c, "/ask", {"message": "hello"}, "5. Invalid: missing session_id")

    # ---------------- batch vs real-time
    df = pd.read_csv("data/processed/orders_clean.csv")
    recs = [r.drop(labels=["refund_requested"]).to_dict() for _, r in df.head(100).iterrows()]
    predict_one(recs[0])                                   # warm cache
    t0 = time.perf_counter()
    singles = [predict_one(r) for r in recs]
    t_one = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = predict_batch("data/processed/orders_clean.csv", "data/processed/risk_scores.csv")
    t_batch = time.perf_counter() - t0
    diff = np.max(np.abs(np.array(singles[:20]) - batch["risk_probability"].to_numpy()[:20]))
    reread = pd.read_csv("data/processed/risk_scores.csv")
    diff_csv = np.max(np.abs(reread["risk_probability"].to_numpy()[:20] - np.array(singles[:20])))
    tab = pd.DataFrame([
        {"mode": "real-time predict_one", "orders": 100, "total time (s)": round(t_one, 3),
         "average per call (ms)": round(t_one / 100 * 1000, 3), "per order (ms)": round(t_one / 100 * 1000, 3)},
        {"mode": "batch predict_batch", "orders": len(batch), "total time (s)": round(t_batch, 3),
         "average per call (ms)": round(t_batch * 1000, 1), "per order (ms)": round(t_batch / len(batch) * 1000, 4)}])
    say("### Batch versus real-time timing\n")
    say(tab.to_markdown(index=False))
    say(f"\nAgreement on the first 20 orders: max |predict_one - predict_batch (in memory)| = {diff:.3e} "
        f"(within 1e-9: {diff < 1e-9}); against the re-read CSV: {diff_csv:.3e} (within 1e-6: {diff_csv < 1e-6}).")
    say(f"Orders flagged at RISK_THRESHOLD by the batch run: {int(batch.is_risky.sum())} of {len(batch)}.")
    with open("docs/_api_tables.md", "w") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
