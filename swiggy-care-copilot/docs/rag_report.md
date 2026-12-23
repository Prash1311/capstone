# RAG report (Part D)

All tables are the printed output of `python -m src.rag_eval` (code in `src/rag.py` and `src/llm.py`), pasted unchanged. Embedding model: all-MiniLM-L6-v2 (384 dimensions), the same `embed()` used in Part C.

Section chunks: 12 (P01, P02, P03, P04, P05, P06, P07, P08, P09, P10, P11, P12)
Fixed-size chunks (200 characters): 15

### Three fixed-size chunks that start or end mid-word or mid-sentence

- F02 (chars 400-600, overlaps ['P02']): `'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'`
- F03 (chars 600-800, overlaps ['P02', 'P03']): `'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery'`
- F05 (chars 1000-1200, overlaps ['P04', 'P05']): `'und of up to 100 percent of the affected item value and the restaurant is flagged for review.\n\n## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the am'`

Embedding matrices: section (12, 384), fixed (15, 384) (384 columns asserted)
cosine_sim vs sklearn cosine_similarity on 30 pairs: largest absolute difference 5.960e-08 (all within 1e-6: True)
Persisted section store: data/processed/policy_store.jsonl (12 entries: chunk_id, text, vector)

### Top-1 result per question (x = wrong)

|   # | question                                                              | gold   | section top-1   | fixed top-1          | keyword top-1   | keyword hit@3   |
|----:|:----------------------------------------------------------------------|:-------|:----------------|:---------------------|:----------------|:----------------|
|   1 | My food reached after an hour, do I get anything for the wait?        | P01    | P04 (0.409) x   | F04 ['P03', 'P04'] x | P04 (2 words) x | True            |
|   2 | How long until the money is back in my bank account after cancelling? | P02    | P02 (0.521)     | F02 ['P02']          | P05 (1 words) x | False           |
|   3 | They forgot to include my raita                                       | P03    | P03 (0.267)     | F03 ['P02', 'P03']   | P01 (0 words) x | True            |
|   4 | The biryani was stone cold and soggy when it arrived                  | P04    | P04 (0.251)     | F04 ['P03', 'P04']   | P04 (1 words)   | True            |
|   5 | Amount debited from my UPI but the order did not go through           | P05    | P05 (0.489)     | F05 ['P04', 'P05']   | P02 (2 words) x | True            |
|   6 | Can I pay by cash for a 3000 rupee order?                             | P06    | P06 (0.538)     | F07 ['P06', 'P07']   | P01 (1 words) x | False           |
|   7 | I changed my mind right after placing the order, any charge?          | P07    | P07 (0.378)     | F08 ['P07']          | P07 (3 words)   | True            |
|   8 | Can I use two coupons together?                                       | P08    | P08 (0.417)     | F09 ['P07', 'P08']   | P01 (0 words) x | False           |
|   9 | I got a new SIM and need to update my registered number               | P09    | P09 (0.481)     | F10 ['P08', 'P09']   | P09 (2 words)   | True            |
|  10 | The app freezes whenever I open the cart                              | P10    | P10 (0.515)     | F12 ['P10', 'P11']   | P10 (1 words)   | True            |
|  11 | Do Gold members pay delivery fee on small orders?                     | P11    | P11 (0.615)     | F07 ['P06', 'P07'] x | P11 (4 words)   | True            |
|  12 | Nobody solved my issue for three days, who do I talk to?              | P12    | P03 (0.323) x   | F14 ['P12']          | P02 (1 words) x | False           |

### Hit rates

| method                           | hit@1         | hit@3         |
|:---------------------------------|:--------------|:--------------|
| semantic, section chunks         | 10/12 (83.3%) | 11/12 (91.7%) |
| semantic, fixed 200-char chunks  | 10/12 (83.3%) | 11/12 (91.7%) |
| keyword baseline, section chunks | 5/12 (41.7%)  | 8/12 (66.7%)  |

### Hallucination check with MIN_SCORE = 0.21

| question                                                              | expected   | top-1   |   top-1 score | answered with   | correct   |
|:----------------------------------------------------------------------|:-----------|:--------|--------------:|:----------------|:----------|
| My food reached after an hour, do I get anything for the wait?        | P01        | P04     |        0.4086 | [P04]           | False     |
| How long until the money is back in my bank account after cancelling? | P02        | P02     |        0.5208 | [P02]           | True      |
| They forgot to include my raita                                       | P03        | P03     |        0.2674 | [P03]           | True      |
| The biryani was stone cold and soggy when it arrived                  | P04        | P04     |        0.2508 | [P04]           | True      |
| Amount debited from my UPI but the order did not go through           | P05        | P05     |        0.4894 | [P05]           | True      |
| Can I pay by cash for a 3000 rupee order?                             | P06        | P06     |        0.5376 | [P06]           | True      |
| I changed my mind right after placing the order, any charge?          | P07        | P07     |        0.3779 | [P07]           | True      |
| Can I use two coupons together?                                       | P08        | P08     |        0.4175 | [P08]           | True      |
| I got a new SIM and need to update my registered number               | P09        | P09     |        0.4814 | [P09]           | True      |
| The app freezes whenever I open the cart                              | P10        | P10     |        0.5146 | [P10]           | True      |
| Do Gold members pay delivery fee on small orders?                     | P11        | P11     |        0.6145 | [P11]           | True      |
| Nobody solved my issue for three days, who do I talk to?              | P12        | P03     |        0.3232 | [P03]           | False     |
| What is the capital of Australia?                                     | refuse     | P01     |        0.0515 | REFUSED         | True      |
| Recommend a good laptop under 60000 rupees                            | refuse     | P06     |        0.1768 | REFUSED         | True      |
| How do I invest in mutual funds?                                      | refuse     | P02     |        0.0517 | REFUSED         | True      |

In-scope correct policy ID: 10/12; in-scope wrongly refused: 0; out-of-scope correctly refused: 3/3
Lowest in-scope top-1 score: 0.2508; highest out-of-scope top-1 score: 0.1768

Example answer (question 5):

If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]


## What mid-word cuts do to meaning

The fixed-size chunker ignores sentence and section boundaries. F02 begins with "ent method" (the tail of "payment method") and ends with "when the order was pl", so the rule "refund timelines start when the refund is approved, not when the order was placed" is cut in half and the deciding word is missing. F03 starts with "aced." (the rest of "placed") and then mixes the end of P02 with the start of P03, so a single chunk carries two different policies and is truncated before "whichever the customer prefers". F05 begins with "und of up to 100 percent" - the refund rule of P04 without its condition (complaints within 1 hour) - and then switches to P05 halfway through a sentence. Such chunks can be retrieved for a question and quoted without the condition that changes their meaning, and their policy ID is ambiguous, which is why the section chunker is used for answering.

## Retrieval: vocabulary gaps and failures

Keyword baseline fails but semantic retrieval succeeds:

| # | vocabulary gap |
|---|---|
| 2 | "money back in my bank" / "cancelling" vs "refunds ... original payment method" |
| 3 | "forgot to include my raita" vs "missing or incorrect item" (no shared content word) |
| 5 | "debited" / "did not go through" vs "deducted" / "not confirmed" |
| 6 | "pay", "order" vs "paid", "orders" (no stemming); only "cash" matches and P01 wins the tie on "order" |
| 8 | "coupons" vs "promo code" (synonym) |

Semantic retrieval fails:

- **Q1 (P01 -> retrieved P04):** the question talks about food that "reached after an hour", and P04 is about food that "arrived" cold; the semantic model matches the food-arrival theme, while P01 expresses lateness as "30 minutes or more after the promised ETA", a numeric phrasing that "an hour" does not embed close to. (P01 is in the top 3, so hit@3 succeeds.)
- **Q12 (P12 -> retrieved P03):** "nobody solved my issue for three days, who do I talk to" shares no wording with "unresolved for 48 hours is escalated to a senior care executive"; the time phrase "three days" lands nearer to P03's "within 2 hours", and P12 is not even in the top 3.

## MIN_SCORE and the hallucination check

- **MIN_SCORE = 0.21.** Evidence: on the 15 queries the in-scope top-1 scores range from 0.2508 (Q4) to 0.6145, and the out-of-scope ones from 0.0515 to 0.1768. Any threshold strictly between 0.1768 and 0.2508 separates them; 0.21 sits near the middle of that gap, leaving about 0.03 to 0.04 of margin on each side. An earlier trial value of 0.35 wrongly refused three in-scope questions (Q3 0.267, Q4 0.251, Q12 0.323), which showed that short, colloquial in-scope questions score low with this model.
- **Results with the single MIN_SCORE = 0.21:** 10 of 12 in-scope questions return the correct policy ID (Q1 cites P04, Q12 cites P03 because retrieval ranked them first); **0 in-scope questions are wrongly refused**; **3 of 3 out-of-scope questions are refused** with exactly `No policy found for this question.`
- Limitation: the threshold is fitted on these same 15 queries, so the margin is optimistic; a larger set of out-of-scope questions would be needed to confirm it.

## Prompt and mock LLM

`build_prompt(query, chunks, history)` returns one string with the labelled sections Goal, Context (each chunk prefixed by its source tag, e.g. `[P05]` or `[MEMORY]`), Constraint, Format and Example (two worked examples: one answer with citation, one refusal), plus the conversation buffer and the question. Its static part is saved in `prompts/system_prompt.md`. `mock_llm(prompt)` parses only the Context section, takes the first chunk, removes the policy heading, keeps whole sentences up to 78 words and appends the chunk's tag; it returns exactly `No policy found for this question.` when the Context is marked `CONTEXT_STATUS: INSUFFICIENT`. It is a pure function of its input (same prompt, same output) and makes no network call.

## RAG versus fine-tuning

The care handbook is short, written in plain rules and changes often: the 30-minute and 60-minute delay limits, the INR 50/100 credits or the 2000 INR cash cap can be revised at any time. With retrieval, a change is applied by editing `policies.md` and rebuilding the 12-entry store in seconds; the next answer quotes the new rule and cites its policy ID, so an auditor can check every answer against the source text. A fine-tuned model would have to be retrained and re-validated for each edit, would keep stating the old numbers until then, and cannot show which rule it relied on, so it is more likely to hallucinate thresholds. Retrieval also makes refusal easy: when no chunk scores above MIN_SCORE the system says so instead of guessing.

A trained model is the better tool for **refund-risk prediction (Part B)**: the answer is not written in any document, it must be learned from patterns across 4,000 labelled orders (delay, rating, items, tenure), and it needs a calibrated probability, not a quoted passage. The same holds for ticket routing in Part C, where 900 labelled tickets teach the mapping from wording to queue.
