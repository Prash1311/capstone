# Data audit (Part A)

Produced by `python -m src.data` (function `audit_orders` in `src/data.py`) on the committed raw file `data/raw/orders.csv`.
Environment: Python 3.13.18, NumPy 2.5.3, pandas 3.0.5. All counts below match the reference table in the brief.

## Raw shape and duplicates

- Raw shape: **4,080 rows x 21 columns**
- Fully duplicated rows: **80** (so 4,000 unique orders, 1,048 distinct customers)

## Data type and missing values per column (raw file)

|                      | dtype   |   missing |
|:---------------------|:--------|----------:|
| order_id             | str     |         0 |
| customer_id          | str     |         0 |
| order_date           | str     |         0 |
| order_hour           | int64   |         0 |
| city                 | str     |         0 |
| city_tier            | str     |         0 |
| cuisine_category     | str     |         0 |
| membership_level     | str     |         0 |
| payment_mode         | str     |         0 |
| weather              | str     |         0 |
| items_count          | int64   |         0 |
| order_value_inr      | int64   |         0 |
| delivery_distance_km | float64 |         0 |
| promised_eta_min     | int64   |         0 |
| actual_delivery_min  | int64   |         0 |
| restaurant_rating    | float64 |       169 |
| customer_age         | float64 |       195 |
| customer_tenure_days | int64   |         0 |
| orders_last_90d      | int64   |         0 |
| avg_order_value_inr  | int64   |         0 |
| refund_requested     | int64   |         0 |

Missing in raw: restaurant_rating 169, customer_age 195. After removing the 80 duplicates: restaurant_rating 165, customer_age 189.

## describe() of numeric columns (raw file)

|                      |   count |    mean |     std |   min |    25% |   50% |   75% |   max |
|:---------------------|--------:|--------:|--------:|------:|-------:|------:|------:|------:|
| order_hour           |    4080 |  17.283 |   3.78  |  10   |  14    |  18   |  20   |    23 |
| items_count          |    4080 |   3.589 |   1.584 |   1   |   2    |   3   |   5   |     9 |
| order_value_inr      |    4080 | 397.344 | 370.4   |  95   | 244.75 | 312   | 430   |  8874 |
| delivery_distance_km |    4080 |   4.132 |   2.369 |   0.4 |   2.4  |   3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |  36.512 |   9.917 |  15   |  29    |  35   |  42   |    80 |
| actual_delivery_min  |    4080 |  50.958 |  18.84  |  13   |  39    |  49   |  59   |   290 |
| restaurant_rating    |    3911 |   4.084 |   0.492 |   2.5 |   3.7  |   4.1 |   4.4 |     5 |
| customer_age         |    3885 |  40.798 |  13.889 |  18   |  28    |  41   |  53   |    65 |
| customer_tenure_days |    4080 | 557.574 | 293.422 |   3   | 417.75 | 588   | 755   |  1309 |
| orders_last_90d      |    4080 |  10.913 |   5.775 |   1   |   5    |  13   |  15   |    22 |
| avg_order_value_inr  |    4080 | 370.72  | 184.174 | 156   | 262    | 298.5 | 355   |   963 |
| refund_requested     |    4080 |   0.107 |   0.309 |   0   |   0    |   0   |   0   |     1 |

## Cleaning choices (`clean_orders` in `src/data.py`)

1. **Duplicates.** `drop_duplicates(keep="first")` removes the 80 exact copies. Result: 4,000 rows, 4,000 unique `order_id`.
2. **Dates.** `order_date` is text in DD-MM-YYYY form; it is parsed with the explicit format `%d-%m-%Y`, so a date such as 03-04-2026 can never be misread as 4 March.
3. **restaurant_rating (165 missing after dedup) -> median = 4.1.** Ratings are bounded (2.5 to 5.0), on a coarse 0.1 grid and slightly left-skewed (skew -0.14); the median is a value that really occurs on that grid, is robust to the low tail, and only 4.1% of rows are filled so the distribution barely moves.
4. **customer_age (189 missing after dedup) -> median = 41.0.** Age is roughly uniform between 18 and 65; mean and median almost coincide (40.8 vs 41), and the median is an integer age and is not pulled by any extreme value, so it is the safer central value for 4.7% missing cells.
5. **High-value orders flagged, not deleted.** `is_high_value_order` is True when `order_value_inr` is outside the 1.5 x IQR fences (Q1 = 245, Q3 = 429, IQR = 184, lower fence = -31, upper fence = 705). It flags **410** orders. Deleting them would be wrong here: they are real orders (most are the normal large baskets of the high-value customer group, only 8 are the injected 4,500-9,000 INR values), they carry their own refund outcomes, and removing about 10% of the data would bias the model against exactly the expensive orders where a refund costs most. Tree models are insensitive to the extreme values and the logistic regression sees them only after standard scaling, so a flag is enough.

Cleaned output `data/processed/orders_clean.csv`: **4,000 rows, 22 columns, 0 missing values, 4,000 unique order_id, 410 high-value flags.**

## Feature choices (`build_features` in `src/features.py`)

- **distance_band** edges (km): `[0, 2, 4, 7, 10, 15]` with labels `0-2km, 2-4km, 4-7km, 7-10km, 10-15km` and `include_lowest=True`. Distances in the data run from 0.4 to 14.0 km, so every row lands in a band (0-2km 758, 2-4km 1,471, 4-7km 1,313, 7-10km 362, 10-15km 96; 0 missing).
- **membership_level_code** uses the explicit mapping `Basic=0, Silver=1, Gold=2`. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, placing Gold between Basic and Silver. Any model that treats the code as a number would then learn that Silver is "more" than Gold, which contradicts the real order of the tiers (they are defined by orders in the last 90 days: Gold >= 12 > Silver >= 4 > Basic).
- **One-hot** columns for city_tier, cuisine_category, payment_mode and weather use fixed level lists, so a single order scored by the API produces exactly the same columns as the full table.
- **No scaling in build_features.** Scaling needs a mean and standard deviation; if they were computed here, on all 4,000 rows, the test orders would leak their statistics into the training features. Scaling is therefore done inside the modelling pipeline in Part B and fitted on the training split only, which keeps the test set an honest stand-in for unseen orders.
- **Known simplification.** The cleaning statistics (median rating, median age, the IQR fences for `is_high_value_order`) in Part A and the customer segmentation scaler and K-Means in Part B are computed on all rows by design. This is a small, deliberate leak of global statistics into the test rows; it is accepted for simplicity and named here.

Output `data/processed/orders_features.csv`: 4,000 rows x 38 columns, 0 missing values.
