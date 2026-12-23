# API log (Part F)

## Starting the server

From the repository root, after `pip install -r requirements.txt` and the reproduction steps in README.md:

```
uvicorn app:app --host 127.0.0.1 --port 8000
```

The calls below were made against that running server by `python -m src.api_log` (an `httpx` client on the same machine: 2-core CPU, no GPU). Each response time is the wall-clock time of the HTTP round trip in milliseconds. Requests and responses are pasted unchanged. Invalid payloads are rejected with HTTP 422 and a list of field errors by the custom validation handler in `app.py`; the server never crashes.

`GET /health` -> `{"status": "ok", "model_version": "v2", "risk_threshold": 0.2, "ticket_classifier": "mlp"}`

(One untimed warm-up call to /triage was made first so that the one-off model loading is not counted in the timings below.)

### POST /predict-risk

#### 1. Valid order ORD000266 (104 minutes late)

`POST /predict-risk` - HTTP 200 - **78.2 ms**

Request:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338
}
```
Response:
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.883358,
  "risk_threshold": 0.2,
  "is_high_risk": true,
  "model_version": "v2"
}
```

#### 2. Valid order ORD000002 (8 minutes late)

`POST /predict-risk` - HTTP 200 - **68.2 ms**

Request:
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811
}
```
Response:
```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.057685,
  "risk_threshold": 0.2,
  "is_high_risk": false,
  "model_version": "v2"
}
```

#### 3. Invalid: malformed order_id, unknown payment_mode, missing restaurant_rating

`POST /predict-risk` - HTTP 422 - **1.5 ms**

Request:
```json
{
  "order_id": "ORD47",
  "customer_id": "C0536",
  "order_date": "2026-04-27",
  "order_hour": 20,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Silver",
  "payment_mode": "Bitcoin",
  "weather": "Clear",
  "items_count": 5,
  "order_value_inr": 751,
  "delivery_distance_km": 4.8,
  "promised_eta_min": 41,
  "actual_delivery_min": 99,
  "customer_age": 27.0,
  "customer_tenure_days": 431,
  "orders_last_90d": 7,
  "avg_order_value_inr": 746
}
```
Response:
```json
{
  "detail": "invalid request",
  "errors": [
    {
      "field": "order_id",
      "error": "String should match pattern '^ORD\\d{6}$'"
    },
    {
      "field": "payment_mode",
      "error": "Input should be 'UPI', 'Card', 'Cash on Delivery' or 'Wallet'"
    },
    {
      "field": "restaurant_rating",
      "error": "Field required"
    }
  ]
}
```

### POST /triage

#### 1. Late delivery ticket

`POST /triage` - HTTP 200 - **12.3 ms**

Request:
```json
{
  "text": "my order has not arrived and it is late"
}
```
Response:
```json
{
  "category": "late_delivery",
  "confidence": 0.9853
}
```

#### 2. Payment ticket

`POST /triage` - HTTP 200 - **10.2 ms**

Request:
```json
{
  "text": "UPI money got debited twice but the app says payment pending"
}
```
Response:
```json
{
  "category": "payment_failure",
  "confidence": 0.9723
}
```

#### 3. Invalid: blank text

`POST /triage` - HTTP 422 - **1.1 ms**

Request:
```json
{
  "text": "   "
}
```
Response:
```json
{
  "detail": "ticket text must not be blank"
}
```

#### 4. Invalid: missing text field

`POST /triage` - HTTP 422 - **0.7 ms**

Request:
```json
{
  "message": "wrong field name"
}
```
Response:
```json
{
  "detail": "invalid request",
  "errors": [
    {
      "field": "text",
      "error": "Field required"
    }
  ]
}
```

### POST /ask

#### 1. Order compensation question (session demo-1)

`POST /ask` - HTTP 200 - **79.9 ms**

Request:
```json
{
  "message": "Hi, I am Aarav from Pune. My order ORD000266 was very late.",
  "session_id": "demo-1"
}
```
Response:
```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01, a delay of 60 minutes or more earns a wallet credit of INR 100. Credits are added automatically within 24 hours. [P01]",
  "tools": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "R3: order ID ORD000266 is well-formed; look the order up first.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order found; apply policy P01 to its delay.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Valid order: score its refund risk for proactive handling (internal, not shown to the customer).",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8834,
        "threshold": 0.2,
        "is_high_risk": true,
        "model_version": "v2"
      }
    },
    {
      "thought": "Compose the answer from the first context chunk via the mock LLM.",
      "action": "mock_llm",
      "action_input": "prompt with 2 context chunks",
      "observation": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01, a delay of 60 minutes or more earns a wallet credit of INR 100. Credits are added automatically within 24 hours. [P01]"
    }
  ]
}
```

#### 2. Policy question in the same session

`POST /ask` - HTTP 200 - **34.8 ms**

Request:
```json
{
  "message": "Also what is the refund timeline for UPI?",
  "session_id": "demo-1"
}
```
Response:
```json
{
  "session_id": "demo-1",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "tools": [
    "search_policy"
  ],
  "trace": [
    {
      "thought": "R8: policy question (category refund_status); retrieve the handbook. Top-1 P02 score 0.5513 >= MIN_SCORE 0.21.",
      "action": "search_policy",
      "action_input": "Also what is the refund timeline for UPI?",
      "observation": {
        "query": "Also what is the refund timeline for UPI?",
        "results": [
          {
            "chunk_id": "P02",
            "text": "P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "score": 0.5513
          },
          {
            "chunk_id": "P12",
            "text": "P12 - Escalation: A ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection.",
            "score": 0.3544
          },
          {
            "chunk_id": "P05",
            "text": "P05 - Failed Payments with Amount Deducted: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.3368
          }
        ]
      }
    },
    {
      "thought": "Compose the answer from the first context chunk via the mock LLM.",
      "action": "mock_llm",
      "action_input": "prompt with 5 context chunks",
      "observation": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
    }
  ]
}
```

#### 3. Memory question in the same session

`POST /ask` - HTTP 200 - **24.9 ms**

Request:
```json
{
  "message": "Remind me which order I complained about and what is my name?",
  "session_id": "demo-1"
}
```
Response:
```json
{
  "session_id": "demo-1",
  "answer": "Here is what I have noted: you complained about order ORD000266, your name is Aarav, you are from Pune. [MEMORY]",
  "tools": [],
  "trace": [
    {
      "thought": "R5: the customer asks about their own details; answer from key facts, no tool.",
      "action": "memory.key_facts",
      "action_input": null,
      "observation": {
        "name": "Aarav",
        "city": "Pune",
        "last_order_id": "ORD000266"
      }
    },
    {
      "thought": "Compose the answer from the first context chunk via the mock LLM.",
      "action": "mock_llm",
      "action_input": "prompt with 4 context chunks",
      "observation": "Here is what I have noted: you complained about order ORD000266, your name is Aarav, you are from Pune. [MEMORY]"
    }
  ]
}
```

#### 4. Valid request, malformed order ID refused politely by the agent

`POST /ask` - HTTP 200 - **15.9 ms**

Request:
```json
{
  "message": "Where is ORD00026?",
  "session_id": "demo-2"
}
```
Response:
```json
{
  "session_id": "demo-2",
  "answer": "Sorry, ORD00026 does not look like a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Could you please check and send it again?",
  "tools": [],
  "trace": [
    {
      "thought": "R2: ORD00026 is not ORD followed by exactly six digits; refuse without calling any tool.",
      "action": "none",
      "action_input": "ORD00026",
      "observation": "validation failed: malformed order ID"
    }
  ]
}
```

#### 5. Invalid: missing session_id

`POST /ask` - HTTP 422 - **1.0 ms**

Request:
```json
{
  "message": "hello"
}
```
Response:
```json
{
  "detail": "invalid request",
  "errors": [
    {
      "field": "session_id",
      "error": "Field required"
    }
  ]
}
```

### Batch versus real-time timing

| mode                  |   orders |   total time (s) |   average per call (ms) |   per order (ms) |
|:----------------------|---------:|-----------------:|------------------------:|-----------------:|
| real-time predict_one |      100 |            5.123 |                  51.234 |          51.234  |
| batch predict_batch   |     4000 |            0.073 |                  73.1   |           0.0183 |

Agreement on the first 20 orders: max |predict_one - predict_batch (in memory)| = 2.776e-17 (within 1e-9: True); against the re-read CSV: 1.110e-16 (within 1e-6: True).
Orders flagged at RISK_THRESHOLD by the batch run: 482 of 4000.


## Which mode for which care use case

Batch scoring costs about 0.018 ms per order (the 4,000-order file in about 0.07 s) against about 51 ms per order one at a time, because the batch call builds features and runs the forest once over a whole table, while each real-time call repeats the pandas set-up for one row.
- **Batch (`predict_batch`)**: the nightly or hourly list of delivered orders to check proactively (482 of 4,000 orders are flagged at the 0.2 threshold), feeding a care queue and the monitoring dashboard of refund risk by city tier; nobody is waiting, so throughput matters most.
- **Real-time (`predict_one`, `/predict-risk`, `/ask`)**: a live chat message or an order that has just been delivered late, where the agent needs the risk of that one order within a single reply (well under 100 ms here), and ticket routing via `/triage` as each message arrives.
