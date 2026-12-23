# Swiggy Care Copilot

## Overview

The Swiggy Care Copilot is one Python repository that helps a food-delivery care team act before customers complain. It

- cleans and audits a synthetic order table and engineers features (Part A),
- segments customers and predicts which orders will end in a refund request (Part B),
- routes free-text care tickets to one of six queues (Part C),
- answers care-policy questions only from the policy handbook, with the policy ID cited, and refuses when no policy applies (Part D),
- combines all of these in a tool-using agent with conversation memory (Part E),
- serves the model, the ticket router and the agent through a FastAPI service and documents the system in a model card (Part F).

**All data is synthetic**, produced by `src/generate_data.py` with a fixed seed. It imitates the structure of a food-delivery care operation; it is not Swiggy's data and contains no real customer information. Money is in INR everywhere. Everything runs locally and for free: no API key, paid service or cloud account is used, and the "LLM" is a deterministic mock (`src/llm.py`).

Reports (all numbers come from the code in `src/`):

| Part | Report |
|---|---|
| A | `docs/data_audit.md`, `docs/eda_findings.md` |
| B | `docs/modelling_report.md`, `models/model_registry.md` |
| C | `docs/text_report.md` |
| D | `docs/rag_report.md`, `prompts/system_prompt.md` |
| E | `docs/agent_report.md` |
| F | `docs/api_log.md`, this README |

## Setup

Python 3.13 (tested with 3.13.18) on a CPU-only machine.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a smaller CPU-only PyTorch install, install `torch==2.15.0` from the PyTorch CPU wheel index first and then the rest of `requirements.txt`. The sentence-embedding model `all-MiniLM-L6-v2` (free, about 90 MB) is downloaded automatically by `sentence-transformers` on first use and cached locally. NLTK is used only for its `PorterStemmer`, which needs no data download.

## How to reproduce

Run from the repository root, in this order. Each step reads only files written by earlier steps.

```
python src/generate_data.py        # 1. data/raw/orders.csv, tickets.csv, policies.md (seed 2604)
python -m src.data                 # 2. audit + clean -> data/processed/orders_clean.csv
python -m src.eda                  # 3. EDA numbers for docs/eda_findings.md
python -m src.features             # 4. data/processed/orders_features.csv
python -m src.segments             # 5. K-Means -> orders_model.csv, customer_segments.csv, models/segmenter.pkl
python -m src.train                # 6. models/model_v1.pkl, model_v2.pkl, all Part B tables
python -m src.text_train           # 7. models/ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, Part C tables
python -m src.llm                  # 8. prompts/system_prompt.md
python -m src.rag_eval             # 9. data/processed/policy_store.jsonl, Part D tables
python -m src.agent_eval           # 10. 12-turn session, 8 scenarios, invalid-input traces
python -m src.predict              # 11. batch scores -> data/processed/risk_scores.csv
uvicorn app:app --host 127.0.0.1 --port 8000     # 12. start the API (separate terminal)
python -m src.api_log              # 13. real requests + timings for docs/api_log.md (server running)
```

Steps 2, 3, 5, 6, 7, 9, 10 and 13 print the tables that are pasted into the reports.

## Repository layout

```
<repo>/
├── README.md
├── requirements.txt
├── app.py                          # Part F: FastAPI service
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md (generator output, never edited)
│   └── processed/                  # orders_clean, orders_features, orders_model, customer_segments,
│                                   # policy_store.jsonl, risk_scores
├── notebooks/                      # optional exploration (not graded)
├── src/
│   ├── generate_data.py            # given generator, unchanged
│   ├── data.py                     # Part A: read_orders, read_tickets, audit_orders, clean_orders
│   ├── eda.py                      # Part A: EDA numbers
│   ├── features.py                 # Part A: build_features
│   ├── segments.py                 # Part B: K-Means segments
│   ├── train.py                    # Part B: models, CV, tuning, threshold, fairness, versioning
│   ├── predict.py                  # Parts B/F: load_model, predict_one, predict_batch, RISK_THRESHOLD
│   ├── text.py                     # Part C: clean_text, preprocess, tfidf_manual, classify_ticket
│   ├── text_train.py               # Part C: BoW/TF-IDF, both classifiers, error analysis
│   ├── rag.py                      # Part D: chunkers, cosine_sim, store, retrieve, keyword baseline
│   ├── llm.py                      # Part D: build_prompt, mock_llm, answer, MIN_SCORE
│   ├── rag_eval.py                 # Part D: retrieval evaluation and hallucination check
│   ├── tools.py                    # Part E: four agent tools
│   ├── memory.py                   # Part E: Memory (buffer, key facts, vector recall, context guard)
│   ├── agent.py                    # Part E: run_agent and rule table
│   ├── agent_eval.py               # Part E: scripted session and scenarios
│   └── api_log.py                  # Part F: API calls and batch vs real-time timing
├── models/                         # model_v1.pkl, model_v2.pkl, segmenter.pkl, ticket_tfidf_v1.pkl,
│                                   # ticket_mlp_v1.pt, model_registry.md, train_summary.json
├── prompts/
│   └── system_prompt.md            # Part D: static part of the prompt
└── docs/
    ├── data_audit.md  eda_findings.md  modelling_report.md  text_report.md
    └── rag_report.md  agent_report.md  api_log.md
```

## Versions used

| component | version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.5.3 |
| pandas | 3.0.5 |
| scikit-learn | 1.9.1 |
| XGBoost | 3.4.1 |
| PyTorch | 2.15.0 (CPU) |
| sentence-transformers | 6.3.0 (model all-MiniLM-L6-v2) |
| FastAPI / pydantic / uvicorn | 0.168.1 / 2.13.5 / 0.54.0 |

The brief's reference run used NumPy 2.5.5 and pandas 3.1.1. With the versions above the generator gives exactly the reference counts: orders.csv 4,080 rows x 21 columns, 80 exact duplicates, 4,000 unique orders, 1,048 customers, restaurant_rating 169 / customer_age 195 missing in the raw file (165 / 189 after deduplication), 427 refunds (10.675%), tickets.csv 900 rows (150 per category), policies.md with P01 to P12. The Part E reference orders also match (ORD000266 promised 30 / actual 134 minutes, and so on).

## Results summary

| Part | Metric | Value | Source |
|---|---|---|---|
| B | Champion | Tuned random forest (GridSearchCV, CV average precision 0.4079) | docs/modelling_report.md |
| B | Champion test ROC AUC | 0.7893 | docs/modelling_report.md |
| B | Champion test precision / recall / F1 at threshold 0.5 | 1.0000 / 0.1882 / 0.3168 | docs/modelling_report.md |
| B | Champion test precision / recall / F1 at RISK_THRESHOLD 0.2 | 0.3918 / 0.4471 / 0.4176 (cost INR 6,525) | docs/modelling_report.md |
| B | Always-no-refund accuracy (baseline) | 0.8938 | docs/modelling_report.md |
| C | TF-IDF + logistic regression macro-F1 | 0.9554 | docs/text_report.md |
| C | MiniLM embeddings + PyTorch MLP macro-F1 (used for routing) | 0.9778 | docs/text_report.md |
| D | Semantic retrieval, section chunks: hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) | docs/rag_report.md |
| D | Semantic retrieval, fixed 200-char chunks: hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) | docs/rag_report.md |
| D | Keyword baseline: hit@1 / hit@3 | 5/12 (41.7%) / 8/12 (66.7%) | docs/rag_report.md |
| D | Hallucination check (MIN_SCORE 0.21) | 10/12 correct policy, 0 wrongly refused, 3/3 out-of-scope refused | docs/rag_report.md |
| E | Scenario evaluation | 8/8 match expected | docs/agent_report.md |

## Model card

**Model.** Refund-risk classifier `models/model_v2.pkl`: random forest (300 trees, max_depth 4, max_features 0.5, min_samples_leaf 20) tuned with 5-fold stratified GridSearchCV on average precision; decision threshold `RISK_THRESHOLD = 0.2` chosen by a cost model (false positive INR 15, false negative INR 120). Previous version `model_v1.pkl` (logistic regression) is kept for comparison and rollback.

**Intended use.** Rank delivered orders by the probability that the customer will request a refund, so care staff can act proactively (apology, automatic P01 credit check, call-back). It is a prioritisation aid for internal care teams. It must not be used to deny refunds, reject complaints, judge customers, or set individual prices, and it is not meant for any data other than this synthetic order table.

**Data.** Entirely **synthetic**: 4,000 unique orders (after removing 80 duplicates) from 1,048 customers in 10 Indian cities, January to June 2026, created by `src/generate_data.py` (seed 2604). Target `refund_requested`, positive rate 10.675%. Missing ratings and ages were filled with medians; high-value orders were flagged, not removed. Train/test split 80/20 stratified (`random_state=42`).

**Metrics (test set, 800 orders, 85 refunds).** ROC AUC 0.7893; at threshold 0.2: precision 0.3918, recall 0.4471, F1 0.4176, cost INR 6,525 (vs INR 8,280 at 0.5). 5-fold CV average precision 0.4079. Most of the signal comes from the delivery delay and the restaurant rating (permutation importance).

**Fairness findings (Part B).** On the test set, Tier-2 orders (166, 18 refunds) are flagged more often than Metro orders (634, 67 refunds): 16.87% vs 10.88% (demographic-parity gap 5.99 points), with recall 0.500 vs 0.433 (gap 0.067) and precision 0.321 vs 0.420 (gap 0.099). The parity gap mirrors a real difference in refund rates (13.1% vs 10.05%, caused by longer Tier-2 delays). Gaps are indicative only because Tier-2 has 18 positive test orders. Mitigation if needed: group-specific thresholds set on cross-validated predictions, or reweighting Tier-2 orders in training.

**Known limitations.** Synthetic data with simple, known generating rules, so real performance will differ. Recall is modest (about 45% of refunds caught at the chosen threshold). The threshold and the routing classifier were chosen on the test set (stated in the reports), and cleaning/segmentation statistics were computed on all rows, so test numbers are slightly optimistic. `actual_delivery_min` is only known after delivery, so the model scores delivered orders, not orders in flight. Policy retrieval misses two of twelve paraphrased questions, and the mock LLM only restates the first retrieved chunk.

**Human-oversight rule.** The model and the agent never reject a refund or a complaint on their own. Every order flagged as high risk (probability >= 0.2) is reviewed by a care executive before any action that affects the customer's money, as policy P12 requires ("reviewed by a human before any automatic rejection"); compensation above the automatic P01 credits, account locks, and any change to a customer's cash-on-delivery eligibility also need a person's approval.

## Monitoring and retraining

| signal | how it is measured | trigger for retraining / review |
|---|---|---|
| Refund rate | weekly share of orders with refund_requested = 1 (baseline 10.675%) | the weekly rate moves outside 8.5%-13.0% for two consecutive weeks |
| Delivery delay distribution | weekly median and 90th percentile of delay_min; population stability index (PSI) of delay_min vs the training data | PSI > 0.2, or the median delay shifts by more than 5 minutes |
| Ticket category mix | weekly share of each of the six predicted ticket categories (baseline about 16.7% each) | any category's share changes by more than 10 percentage points, or the routing confidence median drops below 0.8 |
| Model quality on labelled orders | monthly ROC AUC and recall at RISK_THRESHOLD on orders whose refund outcome is known | ROC AUC below 0.74 (one CV standard deviation below 0.79) or recall below 0.35 |
| Fairness | monthly flag-rate and recall gaps between Metro and Tier-2 | recall gap above 0.15 with at least 50 positives per group |
| Policy handbook | hash of `data/raw/policies.md` | any change -> rebuild the policy store and re-run the hallucination check before release |

## Versioning

- **Under Git:** all code (`src/`, `app.py`), `requirements.txt`, prompts, reports in `docs/`, the model registry, and small text artefacts. Git tracks line-based text well and is where reviewers read changes.
- **Under a data-and-model version control system such as DVC:** `data/raw/`, `data/processed/`, the policy store and the binary models (`*.pkl`, `*.pt`). These are large or binary, change as a whole, and need to be linked to the exact code version that produced them; DVC stores them outside Git and keeps a small pointer file with a content hash in Git. In this coursework repository they are committed directly to Git because they are small (about 3 MB in total) and the brief requires everything in one repository.
- **Why code alone is not enough:** a trained model is a function of the code *and* the exact rows it saw, the random seeds and library versions. If the data is regenerated with different library versions, edited, or re-cleaned, the same code produces different splits, medians, segments and therefore a different model. To reproduce `model_v2.pkl` you need the data version (hash of `orders_model.csv`), the code commit and the pinned environment together, which is what pairing Git with DVC provides.

## Responsible AI checklist

| # | item | status | evidence |
|---|---|---|---|
| 1 | Data representativeness | not met | The data is synthetic and covers only 10 cities and six months; `docs/eda_findings.md` and the model card describe it, but it cannot represent real customers. Real data would be needed. |
| 2 | Missing data and outliers handled | met | `docs/data_audit.md` (median imputation with reasons, 410 high-value orders flagged, not deleted, 80 duplicates removed) |
| 3 | Bias evaluated on all groups | not met | Only city_tier (Metro vs Tier-2) was evaluated (`docs/modelling_report.md`, fairness section); other groups such as city, membership level, payment mode and age bands were not evaluated, and Tier-2 has only 18 positive test orders. |
| 4 | Stability under cross-validation | met | 5-fold stratified CV mean and standard deviation for all models, `docs/modelling_report.md` (CV std 0.019 to 0.027) |
| 5 | Explainability | met | L1/L2 coefficients, impurity and permutation importance (`docs/modelling_report.md`); every agent answer cites its policy ID and has a Thought/Action/Observation trace (`docs/agent_report.md`) |
| 6 | Privacy | met | Synthetic data only, no real names or contacts; the API stores session memory in process only and the repository contains no secrets (README Overview, `app.py`) |
| 7 | Human oversight for high-risk decisions | met | Human-oversight rule in the Model card above; refund-risk flags never trigger automatic rejection (policy P12) |
| 8 | Continuous monitoring | met | Monitoring and retraining section above with six signals and concrete triggers |
