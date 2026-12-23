# Text report (Part C)

All tables are the printed output of `python -m src.text_train` (functions in `src/text.py`), pasted unchanged.

**Pipeline.** `clean_text(s)` lowercases, removes web addresses (`https?://\S+|www.\S+`), mentions (`@\w+`), order references (`(order\s*)?#?\s*ord\d+`, removed before hashtags so `order #ORD000123` goes as a whole), hashtags (`#\w+`), then punctuation and digits, and splits on whitespace. `preprocess(s)` additionally removes scikit-learn's English stop words and applies **Porter stemming** (NLTK `PorterStemmer`, which needs no data download).

Tickets: 900

### Five tickets before and after cleaning

| ticket_id   | ticket_text                                                                           | clean_text                                                                        | preprocess                                         |
|:------------|:--------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:---------------------------------------------------|
| T0545       | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint              |
| T0161       | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                   | got paneer instead of chicken wrong item delivered this is urgent                 | got paneer instead chicken wrong item deliv urgent |
| T0439       | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                     | card was charged and the app says payment pending this is urgent                  | card charg app say payment pend urgent             |
| T0261       | incomplete order delivered, the raita is absent https://help.example.com/t/6474       | incomplete order delivered the raita is absent                                    | incomplet order deliv raita absent                 |
| T0033       | order delayed by almost an hour, nobody is updating me, thanks                        | order delayed by almost an hour nobody is updating me thanks                      | order delay hour updat thank                       |

### Three tickets with web addresses, mentions, hashtags or order references

| ticket_id   | ticket_text                                                                                                        | clean_text                                                                                      |
|:------------|:-------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|
| T0261       | incomplete order delivered, the raita is absent https://help.example.com/t/6474                                    | incomplete order delivered the raita is absent                                                  |
| T0471       | cancelled my order last week and the money has not returned, please help https://help.example.com/t/5162           | cancelled my order last week and the money has not returned please help                         |
| T0542       | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help |

clean_text check on all 900 tickets: 0 outputs still contain a URL, mention, hashtag, order reference, punctuation or digit
Bag of Words: shape (900, 170), vocabulary 170, zero cells 96.13%
TF-IDF: shape (900, 170), vocabulary 170, zero cells 96.13%

### tfidf_manual worked example

Ticket index 0 (T0545): "I was promised a refund but nothing has come back to my account, very disappointed!!!"
Preprocessed tokens (5): ['promis', 'refund', 'come', 'account', 'disappoint']
tf('refund') = 1 / 5 = 0.200000
idf('refund') = ln(900 / 129) = ln(6.976744) = 1.942582
tf-idf = 0.200000 x 1.942582 = 0.388516
tfidf_manual(corpus, 0, 'refund') = 0.388516

Top-5 terms of that ticket under tfidf_manual:

| term       |   tfidf_manual |
|:-----------|---------------:|
| come       |       0.716704 |
| promis     |       0.562682 |
| account    |       0.522548 |
| disappoint |       0.507943 |
| refund     |       0.388516 |

### Tickets per category

| category              |   tickets |
|:----------------------|----------:|
| late_delivery         |       150 |
| wrong_or_missing_item |       150 |
| payment_failure       |       150 |
| refund_status         |       150 |
| food_quality          |       150 |
| app_or_account        |       150 |

Split: train 720, test 180 (test per class: {'app_or_account': 30, 'late_delivery': 30, 'payment_failure': 30, 'refund_status': 30, 'food_quality': 30, 'wrong_or_missing_item': 30})

### Classifier 1 (TF-IDF + logistic regression) per-class metrics (test)

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| late_delivery         |      0.9355 |   0.9667 |     0.9508 |        30 |
| wrong_or_missing_item |      0.9667 |   0.9667 |     0.9667 |        30 |
| payment_failure       |      0.9375 |   1      |     0.9677 |        30 |
| refund_status         |      0.9643 |   0.9    |     0.931  |        30 |
| food_quality          |      1      |   0.9667 |     0.9831 |        30 |
| app_or_account        |      0.9333 |   0.9333 |     0.9333 |        30 |

Classifier 1 macro-F1: 0.9554

### Classifier 1 confusion matrix (rows = true, columns = predicted)

|                            |   pred late_delivery |   pred wrong_or_missing_item |   pred payment_failure |   pred refund_status |   pred food_quality |   pred app_or_account |
|:---------------------------|---------------------:|-----------------------------:|-----------------------:|---------------------:|--------------------:|----------------------:|
| true late_delivery         |                   29 |                            0 |                      0 |                    0 |                   0 |                     1 |
| true wrong_or_missing_item |                    1 |                           29 |                      0 |                    0 |                   0 |                     0 |
| true payment_failure       |                    0 |                            0 |                     30 |                    0 |                   0 |                     0 |
| true refund_status         |                    0 |                            1 |                      1 |                   27 |                   0 |                     1 |
| true food_quality          |                    0 |                            0 |                      0 |                    1 |                  29 |                     0 |
| true app_or_account        |                    1 |                            0 |                      1 |                    0 |                   0 |                    28 |
Row sums: [30, 30, 30, 30, 30, 30]

Embedding matrices: train (720, 384), test (180, 384) (384 columns asserted)

### Classifier 2 training loss every 10 epochs (Adam lr=0.001, weight_decay=0.0001, dropout 0.3, full batch)

|   epoch |   train loss |   test loss (monitor only) |   train acc |   test acc |
|--------:|-------------:|---------------------------:|------------:|-----------:|
|      10 |       1.6846 |                     1.669  |      0.7208 |     0.7222 |
|      20 |       1.5118 |                     1.4898 |      0.9083 |     0.8889 |
|      30 |       1.2876 |                     1.263  |      0.9278 |     0.9389 |
|      40 |       1.0431 |                     1.0096 |      0.9319 |     0.9389 |
|      50 |       0.7956 |                     0.7651 |      0.9375 |     0.9444 |
|      60 |       0.5899 |                     0.5622 |      0.9375 |     0.9389 |
|      70 |       0.4416 |                     0.4143 |      0.9431 |     0.9389 |
|      80 |       0.344  |                     0.3145 |      0.9472 |     0.9389 |
|      90 |       0.2751 |                     0.2485 |      0.9528 |     0.9444 |
|     100 |       0.2255 |                     0.204  |      0.9569 |     0.9556 |
|     110 |       0.2037 |                     0.1731 |      0.9583 |     0.9611 |
|     120 |       0.1745 |                     0.1509 |      0.9639 |     0.9667 |
|     130 |       0.1511 |                     0.1344 |      0.9708 |     0.9722 |
|     140 |       0.1422 |                     0.1219 |      0.9736 |     0.9722 |
|     150 |       0.1217 |                     0.112  |      0.9778 |     0.9722 |
|     160 |       0.1056 |                     0.1038 |      0.9792 |     0.9778 |
|     170 |       0.1027 |                     0.0972 |      0.9806 |     0.9778 |
|     180 |       0.0978 |                     0.0916 |      0.9847 |     0.9778 |
|     190 |       0.0835 |                     0.0869 |      0.9875 |     0.9778 |
|     200 |       0.0789 |                     0.0829 |      0.9903 |     0.9778 |

### Classifier 2 (MiniLM embeddings + PyTorch MLP) per-class metrics (test)

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| late_delivery         |      1      |   0.9667 |     0.9831 |        30 |
| wrong_or_missing_item |      0.9677 |   1      |     0.9836 |        30 |
| payment_failure       |      1      |   1      |     1      |        30 |
| refund_status         |      0.9655 |   0.9333 |     0.9492 |        30 |
| food_quality          |      1      |   0.9667 |     0.9831 |        30 |
| app_or_account        |      0.9375 |   1      |     0.9677 |        30 |

Classifier 2 macro-F1: 0.9778

### Classifier 2 confusion matrix

|                            |   pred late_delivery |   pred wrong_or_missing_item |   pred payment_failure |   pred refund_status |   pred food_quality |   pred app_or_account |
|:---------------------------|---------------------:|-----------------------------:|-----------------------:|---------------------:|--------------------:|----------------------:|
| true late_delivery         |                   29 |                            0 |                      0 |                    0 |                   0 |                     1 |
| true wrong_or_missing_item |                    0 |                           30 |                      0 |                    0 |                   0 |                     0 |
| true payment_failure       |                    0 |                            0 |                     30 |                    0 |                   0 |                     0 |
| true refund_status         |                    0 |                            1 |                      0 |                   28 |                   0 |                     1 |
| true food_quality          |                    0 |                            0 |                      0 |                    1 |                  29 |                     0 |
| true app_or_account        |                    0 |                            0 |                      0 |                    0 |                   0 |                    30 |
Row sums: [30, 30, 30, 30, 30, 30]

### Comparison

|                       |   TF-IDF + LR F1 |   MiniLM + MLP F1 |
|:----------------------|-----------------:|------------------:|
| late_delivery         |           0.9508 |            0.9831 |
| wrong_or_missing_item |           0.9667 |            0.9836 |
| payment_failure       |           0.9677 |            1      |
| refund_status         |           0.931  |            0.9492 |
| food_quality          |           0.9831 |            0.9831 |
| app_or_account        |           0.9333 |            0.9677 |
| macro-F1              |           0.9554 |            0.9778 |

### All test tickets misclassified by at least one classifier

| ticket_id   | ticket_text                                                                                                                                                  | category              | pred_tfidf            | pred_mlp              |
|:------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:----------------------|
| T0596       | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status         | wrong_or_missing_item | wrong_or_missing_item |
| T0547       | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status         | payment_failure       | refund_status         |
| T0514       | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status         | app_or_account        | app_or_account        |
| T0177       | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice   | wrong_or_missing_item | late_delivery         | wrong_or_missing_item |
| T0646       | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality          | refund_status         | refund_status         |
| T0091       | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery         | app_or_account        | app_or_account        |
| T0836       | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck                                        | app_or_account        | late_delivery         | app_or_account        |
| T0756       | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761                       | app_or_account        | payment_failure       | app_or_account        |


## Stemming versus lemmatization

Three words from this corpus where the two techniques differ (NLTK WordNet lemmatizer with its default noun part of speech vs Porter stemmer):

| word in tickets | Porter stem (chosen) | WordNet lemma |
|---|---|---|
| delayed | delay | delayed |
| debited | debit | debited |
| deducted | deduct | deducted |

(Also charged -> charg vs charged, freezing -> freez vs freezing.) **I chose stemming.** Routing depends on recognising the topic word whatever its form: stemming maps "delay", "delayed" and "delays" to one feature (and "debited"/"deducted" to their verbs) without needing a part-of-speech tagger, while the lemmatizer leaves past-tense verbs unchanged unless it is told they are verbs. The odd-looking stems (charg, deliveri) do not matter because nobody reads them; the classifier only needs consistent features, and stemming also runs with no downloaded dictionary.

## tfidf_manual note

The function uses tf = count / total terms and idf = ln(N / df) with no smoothing, exactly as specified; this is why its scores differ from scikit-learn's `TfidfVectorizer` (which smooths idf and L2-normalises rows). The step-by-step arithmetic above and the function's return value agree to six decimal places (0.388516). In this ticket "refund" scores lowest of the five terms because it appears in 129 of 900 tickets, while "come" is rarer.

## Overfitting of classifier 2

Training loss falls smoothly from 1.68 to 0.079 over 200 epochs and the monitored test loss falls with it to 0.083, never turning upward, so the network is not memorising the training tickets. Final train accuracy 0.990 versus test accuracy 0.978 is a gap of about one percentage point, which dropout (p = 0.3, to stop co-adaptation of the 128 hidden units on only 720 examples) and Adam weight decay (1e-4, to keep weights small) keep under control. The test loss column is recorded for monitoring only; nothing was tuned on it.

## Error analysis

Classifier 2 (the better one, macro-F1 0.9778) made 4 test errors; the remaining rows are classifier 1's (macro-F1 0.9554) errors.

| # | ticket | true | predicted | classifier | likely cause |
|---|---|---|---|---|---|
| 1 | T0596 "Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side..." | refund_status | wrong_or_missing_item | both | Second distracting complaint: the appended clause has strong item words (packed, wrong item, side), while the first clause never says "refund". |
| 2 | T0514 "cancelled my order last week and the money has not returned, also the app crashes every time I open the cart..." | refund_status | app_or_account | both | Second distracting complaint: "app crashes ... cart" is a very typical app phrase and outweighs the refund clause, which again lacks the word refund. |
| 3 | T0646 "The food was cold and tasted stale..., also i was promised a refund but nothing has come back to my account" | food_quality | refund_status | both | Second complaint about a refund is long and explicit; label follows the first clause but the text is genuinely ambiguous (two real issues). |
| 4 | T0091 "the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank" | late_delivery | app_or_account | both | Vocabulary overlap: "tracker is stuck" sounds like an app fault, and the added "screen goes blank" clause is pure app vocabulary. |
| 5 | T0547 "refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced" | refund_status | payment_failure | TF-IDF + LR | Vocabulary overlap: bank, transaction, declined and balance are payment-failure words; the embedding model kept the refund meaning. |
| 6 | T0177 "MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER..." | wrong_or_missing_item | late_delivery | TF-IDF + LR | Second distracting complaint with more late-delivery tokens (deliveri, partner, forev, tracker, stuck) than item tokens. |
| 7 | T0836 "kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck" | app_or_account | late_delivery | TF-IDF + LR | Second complaint plus shared word "stuck", which appears in both app and late-delivery templates. |
| 8 | T0756 "unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone" | app_or_account | payment_failure | TF-IDF + LR | Second complaint (payment) and the word "delivery" in an app ticket; bag-of-words cannot tell which clause is the main one. |

## Routing choice

**Chosen for routing in Parts E and F: classifier 2 (all-MiniLM-L6-v2 embeddings + PyTorch MLP)**, set by `ROUTING_CLASSIFIER = "mlp"` in `src/text.py`. It has the higher macro-F1 (0.9778 vs 0.9554) and handles paraphrases and two-complaint tickets better because sentence embeddings capture meaning rather than word counts; the same embedding model is already loaded for policy retrieval in Part D, so it costs nothing extra at serving time. This choice was made on the test set, as the brief allows, so its test score is slightly optimistic. `classify_ticket("my order has not arrived and it is late")` returns `('late_delivery', 0.9853)`.
