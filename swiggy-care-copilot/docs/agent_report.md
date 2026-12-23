# Agent report (Part E)

Everything below the overview is the printed output of `python -m src.agent_eval` (code in `src/agent.py`, `src/tools.py`, `src/memory.py`), pasted unchanged.

## Overview

`run_agent(message, session)` runs four stages per turn and returns `{answer, trace, tools, ...}`; every trace entry has the keys `thought`, `action`, `action_input`, `observation`.

1. **Perceive** - raw text, the first `ORD...` token found by the regular expression `\bORD\d+\b` (deliberately loose so malformed IDs are caught), and the ticket category from `classify_ticket` (Part C MLP).
2. **Reason** - validation first (empty message, malformed order ID), then the rule table below. The category only decides the policy-question path; any well-formed order ID triggers `get_order_details` and `check_delay_compensation` regardless of the category, and a remembered order ID does the same when the message is about lateness or compensation (`late`, `delay`, `compensation`, `credit`, `wait`, `what do I get`).
3. **Act** - call the chosen tools.
4. **Observe** - tool results become Context chunks for `build_prompt` (a compensation result becomes a `[P01]` chunk stating the delay and amount); the key facts and the recalled turns are always added as `[MEMORY]` chunks and the buffer view goes into the "Conversation so far" section. For memory questions the `[MEMORY]` chunk is placed first, so `mock_llm` answers from it.

**Memory** (`src/memory.py`): buffer = list of `{role, text}` for every turn; key facts = dictionary (name from "I am"/"My name is", city from "from", last order ID), always read with `.get()` and a default; vector memory = each user turn embedded with all-MiniLM-L6-v2 and stored with its turn number, `recall(query, k=2)` by cosine similarity. Context-window guard: `MAX_CONTEXT_TOKENS = 150` (tokens = whitespace-separated words); `history_for_prompt()` returns only the most recent buffer messages that fit, while the stored buffer, key facts and vector memory keep everything.

### Rule table (from `RULES` in src/agent.py)

| rule   | condition                                                                                                | tools / action                                                                                                |
|:-------|:---------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------|
| R1     | empty or whitespace-only message                                                                         | refuse politely, no tool                                                                                      |
| R2     | message contains an order ID that is not ORD + exactly six digits                                        | refuse politely, no tool                                                                                      |
| R3     | well-formed order ID in the message (any category)                                                       | get_order_details; if not found -> refuse, no other tool; else check_delay_compensation + predict_refund_risk |
| R4     | no order ID in the message, a remembered order ID exists, and the message is about lateness/compensation | same tools as R3 on the remembered order                                                                      |
| R5     | question about the customer's own facts (name, which order)                                              | no tool; answer from key facts [MEMORY]                                                                       |
| R6     | question about what was asked earlier                                                                    | no tool; answer from vector-memory recall [MEMORY]                                                            |
| R7     | greeting / introduction with no question                                                                 | no tool; acknowledge using key facts [MEMORY]                                                                 |
| R8     | any other message (a policy question or complaint), or R3 with a non-delay category and a '?'            | search_policy; answer from top policy if top-1 score >= MIN_SCORE, else refuse                                |

### Scripted 12-turn session (one Memory, MAX_CONTEXT_TOKENS = 150)

|   turn | user                                                          | answer                                                                                                                                                                                                                                                           | tools called                                                     |   buffer view tokens | buffer turns kept / stored   | older turns dropped   | recalled turns (turn: score)   | answer source                           |
|-------:|:--------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------|---------------------:|:-----------------------------|:----------------------|:-------------------------------|:----------------------------------------|
|      1 | Hi, I am Aarav from Pune.                                     | Hello Aarav from Pune, thanks for reaching out to Swiggy care. How can I help you with your order today? [MEMORY]                                                                                                                                                | none                                                             |                   29 | 2/2                          | no                    | none                           | key facts (greeting)                    |
|      2 | My order ORD000266 was very late.                             | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01, a delay of 60 minutes or more earns a wallet credit of INR 100. Credits are added automatically within 24 hours. [P01]                        | get_order_details, check_delay_compensation, predict_refund_risk |                   79 | 4/4                          | no                    | 1: 0.1524                      | tools                                   |
|      3 | Will I get any compensation for it?                           | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01, a delay of 60 minutes or more earns a wallet credit of INR 100. Credits are added automatically within 24 hours. [P01]                        | get_order_details, check_delay_compensation, predict_refund_risk |                  130 | 6/6                          | no                    | 2: 0.1132; 1: 0.0451           | remembered order ID (key facts) + tools |
|      4 | Also what is the refund timeline for UPI?                     | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy                                                    |                  149 | 5/8                          | yes (3)               | 2: 0.2707; 3: 0.2178           | policy retrieval                        |
|      5 | Can I use two promo codes next time?                          | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]                                                                                 | search_policy                                                    |                  143 | 6/10                         | yes (4)               | 2: 0.2399; 3: 0.1533           | policy retrieval                        |
|      6 | How do I change my registered mobile number?                  | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]                    | search_policy                                                    |                  136 | 6/12                         | yes (6)               | 5: 0.2203; 2: 0.1347           | policy retrieval                        |
|      7 | Do Gold members get free delivery?                            | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                                               | search_policy                                                    |                  121 | 6/14                         | yes (8)               | 2: 0.1921; 3: 0.1879           | policy retrieval                        |
|      8 | The app freezes on the cart page.                             | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                                    | search_policy                                                    |                  127 | 6/16                         | yes (10)              | 2: 0.1882; 7: 0.1296           | policy retrieval                        |
|      9 | What is the cancellation fee after the restaurant accepts?    | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]                   | search_policy                                                    |                  137 | 6/18                         | yes (12)              | 4: 0.3241; 7: 0.3065           | policy retrieval                        |
|     10 | Is Cash on Delivery allowed for a 2500 rupee order?           | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                              | search_policy                                                    |                  140 | 6/20                         | yes (14)              | 7: 0.4200; 9: 0.2303           | policy retrieval                        |
|     11 | Remind me which order I complained about and what is my name? | Here is what I have noted: you complained about order ORD000266, your name is Aarav, you are from Pune. [MEMORY]                                                                                                                                                 | none                                                             |                  131 | 6/22                         | yes (16)              | 2: 0.4922; 3: 0.1880           | key facts                               |
|     12 | What did I ask earlier about changing my number?              | Earlier, in turn 6, you asked: "How do I change my registered mobile number?" (recalled with similarity 0.5552). [MEMORY]                                                                                                                                        | none                                                             |                  107 | 6/24                         | yes (18)              | 6: 0.5552; 11: 0.3059          | vector-memory recall                    |

Key facts at the end: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
Vector memory entries: 12; buffer messages stored: 24

### Scenario evaluation (fresh session each)

|   # | message                                         | tools called                                                     | delay_min   | compensation INR   | answer                                                                                                                                                                                                                                                           | matches expected   |
|----:|:------------------------------------------------|:-----------------------------------------------------------------|:------------|:-------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------|
|   1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104         | 100                | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01, a delay of 60 minutes or more earns a wallet credit of INR 100. Credits are added automatically within 24 hours. [P01]                        | True               |
|   2 | Order ORD000047 arrived late                    | get_order_details, check_delay_compensation, predict_refund_risk | 58          | 50                 | Order ORD000047 was promised in 41 minutes and delivered in 99 minutes, a delay of 58 minutes. Under policy P01, a delay of 30 minutes or more (but under 60) earns a wallet credit of INR 50. Credits are added automatically within 24 hours. [P01]            | True               |
|   3 | ORD000009 reached after a long wait             | get_order_details, check_delay_compensation, predict_refund_risk | 30          | 50                 | Order ORD000009 was promised in 37 minutes and delivered in 67 minutes, a delay of 30 minutes. Under policy P01, a delay of 30 minutes or more (but under 60) earns a wallet credit of INR 50. Credits are added automatically within 24 hours. [P01]            | True               |
|   4 | ORD000001 was a bit late                        | get_order_details, check_delay_compensation, predict_refund_risk | 29          | 0                  | Order ORD000001 was promised in 31 minutes and delivered in 60 minutes, a delay of 29 minutes. Under policy P01, credit starts only at a delay of 30 minutes, so no compensation applies (INR 0). [P01]                                                          | True               |
|   5 | ORD000002 was fine, just checking the status    | get_order_details, check_delay_compensation, predict_refund_risk | 8           | 0                  | Order ORD000002 was promised in 29 minutes and delivered in 37 minutes, a delay of 8 minutes. Under policy P01, credit starts only at a delay of 30 minutes, so no compensation applies (INR 0). [P01]                                                           | True               |
|   6 | ORD999999 never reached me                      | get_order_details                                                | -           | -                  | Sorry, I could not find order ORD999999 in our records. Please check the order ID in your order history and share it again, and I will look into it right away.                                                                                                  | True               |
|   7 | Where is ORD00026?                              | none                                                             | -           | -                  | Sorry, ORD00026 does not look like a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Could you please check and send it again?                                                                                                  | True               |
|   8 | How long does a card refund take?               | search_policy                                                    | -           | -                  | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True               |

Scenarios matching expected: 8/8

### Invalid-input cases with full traces

Message: 'Where is ORD00026?'  ->  tools called: none
Answer: Sorry, ORD00026 does not look like a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Could you please check and send it again?
Trace:
```json
[
  {
    "thought": "R2: ORD00026 is not ORD followed by exactly six digits; refuse without calling any tool.",
    "action": "none",
    "action_input": "ORD00026",
    "observation": "validation failed: malformed order ID"
  }
]
```

Message: '   '  ->  tools called: none
Answer: Sorry, I did not receive any message. Could you please type your question or order ID?
Trace:
```json
[
  {
    "thought": "R1: the message is empty, so there is nothing to act on; refuse politely.",
    "action": "none",
    "action_input": null,
    "observation": "validation failed: empty message"
  }
]
```

Message: 'ORD999999 never reached me'  ->  tools called: ['get_order_details']
Answer: Sorry, I could not find order ORD999999 in our records. Please check the order ID in your order history and share it again, and I will look into it right away.
Trace:
```json
[
  {
    "thought": "R3: order ID ORD999999 is well-formed; look the order up first.",
    "action": "get_order_details",
    "action_input": "ORD999999",
    "observation": {
      "error": "order ORD999999 not found"
    }
  }
]
```

### Example full trace (scenario 1)

```json
[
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
```


## Memory components behind the key turns

- **Turn 3** ("Will I get any compensation for it?") has no order ID. The **key facts** dictionary supplied the remembered `last_order_id = ORD000266`; rule R4 then called the tools and the answer states a delay of **104 minutes** and **INR 100** under P01.
- **Turn 11** is answered from the **key facts** dictionary ("order ORD000266", "Aarav"). By this turn the buffer view keeps only the last 6 of 22 stored messages (16 older messages dropped), so turns 1 and 2, where the name and order were said, are no longer in the buffer view.
- **Turn 12** is answered by **vector-memory recall**: the top recalled turn is **turn 6** ("How do I change my registered mobile number?") with cosine similarity **0.5552**; the second is turn 11 (0.3059).
- The buffer view never exceeds 150 approximated tokens (maximum 149 at turn 4); older turns are dropped from turn 4 onward.

## Single agent or several

I built one agent because the job is a short, linear pipeline over one customer message: route, look up at most one order, apply one policy, answer. All four tools are cheap, deterministic Python functions that share the same memory, and a single explicit rule table keeps every decision visible in one trace, which is easy to test (8/8 scenarios) and to audit. Splitting would add hand-offs, more state to keep consistent and more places to fail without improving any answer here.

I would split it when the work grows into separate specialities with their own data, permissions or latency: for example a **Triage agent** (classifies the message, extracts and validates the order ID, hands over `{category, order_id, customer key facts}`), an **Order and compensation agent** (owns the order database and P01/P03/P05 rules, returns `{delay, amount, policy_id, risk score}`), a **Policy agent** (owns retrieval over the handbook and returns cited chunks), and a **Response agent** that writes the final reply from the hand-over and applies the human-review rule for high-risk orders. Splitting would also make sense once real refunds are issued, so that the agent with payment permissions is isolated from the one that reads free text.
