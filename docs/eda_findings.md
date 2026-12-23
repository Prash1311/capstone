# EDA findings (Part A)

Computed by `python -m src.eda` on the 4,000 unique orders of `data/raw/orders.csv` (80 duplicate rows dropped; missing ratings ignored, not imputed).

## (a) Five-number summary (unique orders, missing ignored)

|                      |   min |    Q1 |   median |    Q3 |   max |   skew |
|:---------------------|------:|------:|---------:|------:|------:|-------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 | 12.594 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |  1.065 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |  2.599 |
| restaurant_rating    |   2.5 |   3.7 |      4.1 |   4.4 |     5 | -0.137 |

## (b) Outliers by 1.5 x IQR

| column               |   lower_fence |   upper_fence |   below |   above |   outliers |
|:---------------------|--------------:|--------------:|--------:|--------:|-----------:|
| order_value_inr      |        -31    |        705    |       0 |     410 |        410 |
| delivery_distance_km |         -2.1  |          9.9  |       0 |     105 |        105 |
| actual_delivery_min  |          9    |         89    |       0 |     105 |        105 |
| restaurant_rating    |          2.65 |          5.45 |      12 |       0 |         12 |

## (c) Correlation with refund_requested (sorted by |r|)

|                      |   pearson_r |
|:---------------------|------------:|
| actual_delivery_min  |      0.3323 |
| restaurant_rating    |     -0.1226 |
| order_hour           |      0.0784 |
| items_count          |      0.0503 |
| avg_order_value_inr  |      0.0366 |
| orders_last_90d      |     -0.0364 |
| customer_tenure_days |     -0.0175 |
| delivery_distance_km |      0.0161 |
| promised_eta_min     |      0.0143 |
| customer_age         |     -0.0074 |
| order_value_inr      |      0.0032 |

## (d) Refund rate (%) by group

### city_tier

| city_tier   |   orders |   refunds |   rate_pct |
|:------------|---------:|----------:|-----------:|
| Metro       |     3183 |       320 |      10.05 |
| Tier-2      |      817 |       107 |      13.1  |

### payment_mode

| payment_mode     |   orders |   refunds |   rate_pct |
|:-----------------|---------:|----------:|-----------:|
| Card             |      743 |        80 |      10.77 |
| Cash on Delivery |      694 |        84 |      12.1  |
| UPI              |     2157 |       217 |      10.06 |
| Wallet           |      406 |        46 |      11.33 |

### weather

| weather   |   orders |   refunds |   rate_pct |
|:----------|---------:|----------:|-----------:|
| Clear     |     3230 |       314 |       9.72 |
| Rain      |      770 |       113 |      14.68 |

Overall refund rate: 10.675% (427 of 4000)

## Short findings

- **(a) Most skewed column: order_value_inr** (skewness 12.59, versus 2.60 for actual_delivery_min, 1.07 for distance and -0.14 for rating). Its median is 311 INR but the maximum is 8,874 INR: a long right tail of large baskets from high-value customers plus the 8 injected extreme orders stretches the mean far above the median.
- **(b)** The IQR rule flags 410 order values (all above 705 INR), 105 distances (above 9.9 km), 105 delivery times (above 89 min) and 12 ratings (below 2.65). For order value the rule flags far more than the 8 injected outliers because the high-value customer group forms a genuine second mode.
- **(c)** actual_delivery_min has by far the strongest link with refunds (r = 0.332); restaurant_rating is next and negative (r = -0.123): better restaurants get fewer refund requests. Order value itself is nearly uncorrelated (r = 0.003).
- **(d)** Refund rates are higher in Tier-2 cities (13.10% vs 10.05% in Metro), in rain (14.68% vs 9.72% clear) and for Cash on Delivery / Wallet payments (12.10% / 11.33%) than for UPI (10.06%), consistent with longer delays in Tier-2 and in rain.
