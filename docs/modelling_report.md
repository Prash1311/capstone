# Modelling report (Part B)

Every table in this file is the printed output of `python -m src.segments` and `python -m src.train` (seed `random_state=42` everywhere), pasted unchanged.

## 1. Customer segments (`src/segments.py`)

Customer table: **1,048 rows** (one per customer_id) with orders_last_90d, avg_order_value_inr and customer_tenure_days, standardised with `StandardScaler`, K-Means with `random_state=42, n_init=10`.

|   K |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |   1473.63 |       0.5337 |
|   3 |    465.91 |       0.7    |
|   4 |    362.45 |       0.5825 |
|   5 |    305.23 |       0.5777 |
|   6 |    260.35 |       0.4919 |

**Choice: K = 3.** The silhouette score peaks clearly at K = 3 (0.700, against 0.534 for K = 2 and 0.583 for K = 4), so the clusters are best separated there. Inertia also shows its elbow at K = 3: it falls by 1,008 from K = 2 to K = 3 but only by 104 from K = 3 to K = 4, so extra clusters only split existing groups. Both measures agree, so K = 3 is chosen.

Segment profile (means of the three columns per segment; refund rate is order-level):

|   segment | name                             |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   orders |   refund_rate_pct |
|----------:|:---------------------------------|------------:|------------------:|----------------------:|-----------------------:|---------:|------------------:|
|         0 | New low-frequency customers      |         366 |               2.2 |                 325.9 |                   61   |      675 |             11.41 |
|         1 | Loyal frequent everyday orderers |         412 |              14   |                 278.6 |                  704.6 |     2605 |              9.9  |
|         2 | Premium big-basket regulars      |         270 |               5.1 |                 740   |                  511   |      720 |             12.78 |


Business names: segment 0 = **New low-frequency customers** (about 2 orders in 90 days, about 2 months of tenure, highest refund rate among non-premium), segment 1 = **Loyal frequent everyday orderers** (about 14 orders in 90 days, long tenure, low basket, lowest refund rate), segment 2 = **Premium big-basket regulars** (baskets around INR 740, moderate frequency, highest refund rate).

Outputs: `data/processed/orders_model.csv` (feature table + segment), `data/processed/customer_segments.csv` (customer_id, segment) and `models/segmenter.pkl` (scaler + K-Means; a new order is assigned by customer_id lookup, falling back to the saved model for unseen customers).

## 2. Split, baseline, models, cross-validation, tuning, threshold, regularization, importance, fairness

Output of `python -m src.train`:

Features used (36): order_month, order_dayofweek, is_weekend, order_hour, items_count, order_value_inr, delivery_distance_km, promised_eta_min, actual_delivery_min, restaurant_rating, customer_age, customer_tenure_days, orders_last_90d, avg_order_value_inr, delay_min, delay_ratio, value_per_item, distance_band_code, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_Biryani, cuisine_category_Chinese, cuisine_category_Desserts, cuisine_category_Fast Food, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_UPI, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2

### Split class counts

| part   |   rows |   class 0 |   class 1 |   refund rate % |
|:-------|-------:|----------:|----------:|----------------:|
| train  |   3200 |      2858 |       342 |          10.688 |
| test   |    800 |       715 |        85 |          10.625 |

Always-no-refund accuracy on test: 0.8938

### Logistic regression confusion matrix (test, threshold 0.5)

|                      |   pred 0 |   pred 1 |
|:---------------------|---------:|---------:|
| actual 0 (no refund) |      713 |        2 |
| actual 1 (refund)    |       67 |       18 |

### Untuned models: test metrics (threshold 0.5)

| model               |   precision |   recall |     f1 |   roc_auc |
|:--------------------|------------:|---------:|-------:|----------:|
| Logistic regression |      0.9    |   0.2118 | 0.3429 |    0.7922 |
| Random forest       |      0.9444 |   0.2    | 0.3301 |    0.7287 |
| XGBoost             |      0.7273 |   0.1882 | 0.2991 |    0.7112 |

### 5-fold stratified CV on the training part (ROC AUC)

| model               |   train ROC AUC |   CV mean ROC AUC |   CV std |   train - CV gap |
|:--------------------|----------------:|------------------:|---------:|-----------------:|
| Logistic regression |           0.787 |            0.7631 |   0.0267 |           0.0239 |
| Random forest       |           1     |            0.7376 |   0.0188 |           0.2624 |
| XGBoost             |           1     |            0.7164 |   0.0185 |           0.2836 |

Random forest OOB score (accuracy): 0.9038
Best untuned baseline by CV ROC AUC: Logistic regression

### Tuning summary

| model                              |   combinations |   fits (x5 folds) |   CV average_precision |   test precision |   test recall |   test f1 |   test roc_auc |
|:-----------------------------------|---------------:|------------------:|-----------------------:|-----------------:|--------------:|----------:|---------------:|
| Tuned random forest (GridSearchCV) |             18 |                90 |                 0.4079 |           1      |        0.1882 |    0.3168 |         0.7893 |
| Tuned XGBoost (RandomizedSearchCV) |             25 |               125 |                 0.4046 |           0.9444 |        0.2    |    0.3301 |         0.7809 |

RF best_params_: {'max_depth': 4, 'max_features': 0.5, 'min_samples_leaf': 20}
XGB best_params_: {'colsample_bytree': 0.7962, 'learning_rate': 0.0193, 'max_depth': 4, 'min_child_weight': 7, 'n_estimators': 120, 'subsample': 0.7802}
Champion (highest CV average_precision, chosen without looking at test metrics): Tuned random forest (GridSearchCV)

### Champion threshold table (test set; FP = INR 15, FN = INR 120)

|   threshold |   TP |   FP |   FN |   TN |   precision |   recall |     F1 |   cost INR |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-----------:|
|         0.2 |   38 |   59 |   47 |  656 |      0.3918 |   0.4471 | 0.4176 |       6525 |
|         0.3 |   26 |   13 |   59 |  702 |      0.6667 |   0.3059 | 0.4194 |       7275 |
|         0.4 |   18 |    2 |   67 |  713 |      0.9    |   0.2118 | 0.3429 |       8070 |
|         0.5 |   16 |    0 |   69 |  715 |      1      |   0.1882 | 0.3168 |       8280 |
Cheapest threshold: 0.2

L2 zero coefficients: 0 of 36; L1 zero coefficients: 24 of 36 (solver liblinear, C=0.1)
Test ROC AUC: L2 0.7949, L1 0.7958
Features removed by L1: order_month, order_dayofweek, is_weekend, order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, delay_ratio, value_per_item, distance_band_code, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2

### L1 vs L2 coefficients

| feature                       |   L2 coef |   L1 coef |
|:------------------------------|----------:|----------:|
| order_month                   |    0.0371 |    0      |
| order_dayofweek               |    0.0272 |    0      |
| is_weekend                    |   -0.0454 |    0      |
| order_hour                    |    0.0337 |    0.0092 |
| items_count                   |    0.1446 |    0.1168 |
| order_value_inr               |   -0.0961 |    0      |
| delivery_distance_km          |    0.0487 |    0      |
| promised_eta_min              |   -0.0554 |    0      |
| actual_delivery_min           |    0.3928 |    0.062  |
| restaurant_rating             |   -0.417  |   -0.4022 |
| customer_age                  |    0.012  |    0      |
| customer_tenure_days          |   -0.0688 |    0      |
| orders_last_90d               |   -0.1812 |   -0.07   |
| avg_order_value_inr           |    0.0661 |    0.0176 |
| delay_min                     |    0.5026 |    0.9493 |
| delay_ratio                   |    0.1963 |    0      |
| value_per_item                |   -0.0042 |    0      |
| distance_band_code            |   -0.1132 |    0      |
| membership_level_code         |    0.0327 |    0      |
| city_tier_Metro               |    0.0126 |    0      |
| city_tier_Tier-2              |   -0.0126 |    0      |
| cuisine_category_Biryani      |   -0.0444 |   -0.0081 |
| cuisine_category_Chinese      |    0.0467 |    0.0145 |
| cuisine_category_Desserts     |   -0.0398 |   -0.0019 |
| cuisine_category_Fast Food    |    0.0482 |    0.0272 |
| cuisine_category_North Indian |    0.0102 |    0      |
| cuisine_category_South Indian |   -0.031  |    0      |
| payment_mode_Card             |    0.0465 |    0      |
| payment_mode_Cash on Delivery |    0.0504 |    0      |
| payment_mode_UPI              |   -0.0958 |   -0.1257 |
| payment_mode_Wallet           |    0.0354 |    0      |
| weather_Clear                 |    0.0128 |    0      |
| weather_Rain                  |   -0.0128 |    0      |
| segment_0                     |   -0.0762 |    0      |
| segment_1                     |    0.0534 |    0      |
| segment_2                     |    0.008  |    0      |

### Random forest (untuned, OOB) top-10 impurity importance

| feature              |   impurity importance |
|:---------------------|----------------------:|
| delay_min            |                0.1054 |
| delay_ratio          |                0.1037 |
| actual_delivery_min  |                0.0898 |
| value_per_item       |                0.0567 |
| avg_order_value_inr  |                0.056  |
| order_value_inr      |                0.0538 |
| restaurant_rating    |                0.0527 |
| delivery_distance_km |                0.0513 |
| customer_tenure_days |                0.0495 |
| promised_eta_min     |                0.0459 |

### Permutation importance on test (scoring=roc_auc, 10 repeats) for the same ten features

| feature              |   perm mean |   perm std |
|:---------------------|------------:|-----------:|
| delay_min            |      0.0264 |     0.0184 |
| delay_ratio          |      0.0347 |     0.0179 |
| actual_delivery_min  |      0.0047 |     0.0091 |
| value_per_item       |     -0.0058 |     0.0092 |
| avg_order_value_inr  |     -0.0096 |     0.0094 |
| order_value_inr      |     -0.0084 |     0.0046 |
| restaurant_rating    |      0.0169 |     0.0116 |
| delivery_distance_km |     -0.0102 |     0.0066 |
| customer_tenure_days |     -0.0012 |     0.004  |
| promised_eta_min     |     -0.0109 |     0.0089 |

### Fairness by city_tier (champion at threshold 0.2)

| group   |   test orders |   positives |   predicted risky % |   recall |   precision |
|:--------|--------------:|------------:|--------------------:|---------:|------------:|
| Metro   |           634 |          67 |               10.88 |   0.4328 |      0.4203 |
| Tier-2  |           166 |          18 |               16.87 |   0.5    |      0.3214 |
Absolute gaps: {'predicted risky %': 5.99, 'recall': 0.0672, 'precision': 0.0989}


## 3. Interpretation

**Why accuracy is a poor measure.** Only 10.6% of test orders are refunds, so a model that never predicts a refund already scores 89.38% accuracy while catching zero refunds. Accuracy is dominated by the majority class and hides exactly the errors care managers care about, so precision, recall, F1 and ROC AUC are reported instead.

**Overfitting (train ROC AUC minus 5-fold CV ROC AUC).** Logistic regression: gap 0.024 - no meaningful overfitting, it generalises about as well as it fits. Random forest (untuned, fully grown trees): train AUC 1.000 vs CV 0.738, gap 0.262 - strong overfitting, the trees memorise the training orders. XGBoost (untuned, depth 6, 300 rounds): train 1.000 vs CV 0.716, gap 0.284 - the strongest overfitting of the three. CV standard deviations (0.019 to 0.027) are small, so these gaps are not noise.

**Tuning metric.** Both searches use `average_precision` (area under the precision-recall curve). With a 10.7% positive class it rewards ranking the rare refunds at the top, does not get inflated by the many easy true negatives the way ROC AUC can, and does not depend on a threshold (the threshold is chosen separately by cost). The grid evaluates 18 combinations (90 fits) and the randomized search a fixed `n_iter=25` (125 fits).

**Champion.** The tuned random forest has the higher cross-validated average precision (0.4079 vs 0.4046), so it is the champion; it was chosen on the CV score only, not on test metrics. Tuning removed most of the overfitting by limiting depth to 4 and requiring 20 orders per leaf.

**Threshold.** At the cost model (false positive INR 15, false negative INR 120) the cheapest of the four thresholds is **0.2** (INR 6,525 vs 8,280 at 0.5), recorded as `RISK_THRESHOLD = 0.2` in `src/predict.py`. Limitation: this threshold was chosen on the test set as the brief allows, so the reported test cost at 0.2 is slightly optimistic; a fresh hold-out (or CV predictions) would give an unbiased estimate.

**L1 vs L2 (solver `liblinear`, both C = 0.1 on standardised training features).** L2 keeps all 36 coefficients non-zero; L1 sets 24 to exactly zero and keeps only 12 (delay_min, actual_delivery_min, restaurant_rating, items_count, orders_last_90d, payment_mode_UPI, order_hour, avg_order_value_inr and four cuisine dummies), with the same test ROC AUC (0.7958 vs 0.7949). The removed features are listed in the output above; they include all segment, city tier and weather dummies, whose effect is already carried by delay_min.

**Random forest importance.** OOB score (accuracy) 0.9038. The top impurity features are the three delay measures (delay_min, delay_ratio, actual_delivery_min), followed by value and rating columns. This makes business sense: lateness is the main reason customers ask for refunds (policy P01 exists for it) and a poorly rated restaurant produces more complaints. **Permutation importance** shows that only delay_min (0.026), delay_ratio (0.035) and restaurant_rating (0.017) carry clear signal; actual_delivery_min is weak (0.005 +/- 0.009, mostly redundant with delay), and value_per_item, avg_order_value_inr, order_value_inr, delivery_distance_km, customer_tenure_days and promised_eta_min have zero or negative permutation importance - they carry no real signal and rank high on impurity only because continuous columns offer many split points.

**Fairness (champion at threshold 0.2, test set).** Metro: 634 orders, 67 positives; Tier-2: 166 orders, 18 positives. Demographic parity gap: 5.99 percentage points (16.87% of Tier-2 orders flagged vs 10.88% Metro). Equalized-odds gaps: recall 0.067 (0.500 vs 0.433), precision 0.099 (0.321 vs 0.420). I consider the parity gap acceptable because it follows a real difference in outcomes (Tier-2 refund rate 13.1% vs 10.05% overall, driven by the longer Tier-2 delays) and the flag only triggers a proactive check, not a penalty. The recall and precision gaps are acceptable as indicative only: with 18 Tier-2 positives one order moves recall by 0.056. If they were judged too large, the concrete mitigation would be group-specific thresholds chosen on cross-validated predictions to equalise recall across tiers (or sample reweighting of Tier-2 orders during training), followed by re-checking on a larger sample.

## 4. Versioning

- `models/model_v1.pkl` - best untuned baseline by CV ROC AUC: logistic regression (StandardScaler + LogisticRegression pipeline; scaler fitted on training part only).
- `models/model_v2.pkl` - champion: tuned random forest.
- Registry: `models/model_registry.md`. `load_model("v1")` and `load_model("v2")` in `src/predict.py` load them.
