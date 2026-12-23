"""Part C: build BoW/TF-IDF, run tfidf_manual, train and compare both ticket classifiers.

Usage:  python -m src.text_train
Prints every table and writes docs/_text_tables.md (pasted into docs/text_report.md).
"""
import os
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data import read_tickets
from src.text import (CATEGORIES, MLP_MODEL, TFIDF_MODEL, clean_text, embed, light_clean, make_mlp,
                      preprocess, preprocess_join, tfidf_manual)

RS = 42
LR_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 200
OUT = []


def say(*p):
    t = " ".join(str(x) for x in p)
    print(t)
    OUT.append(t)


def per_class(y_true, y_pred):
    rep = classification_report(y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0)
    df = pd.DataFrame({c: rep[c] for c in CATEGORIES}).T[["precision", "recall", "f1-score", "support"]]
    df["support"] = df["support"].astype(int)
    return df.round(4)


def cm(y_true, y_pred):
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CATEGORIES),
                        index=[f"true {c}" for c in CATEGORIES], columns=[f"pred {c}" for c in CATEGORIES])


def main():
    tk = read_tickets()
    say(f"Tickets: {len(tk)}")

    # ---- cleaning examples
    ex = tk.head(5).copy()
    ex["clean_text"] = ex.ticket_text.map(lambda s: " ".join(clean_text(s)))
    ex["preprocess"] = ex.ticket_text.map(lambda s: " ".join(preprocess(s)))
    say("\n### Five tickets before and after cleaning\n")
    say(ex[["ticket_id", "ticket_text", "clean_text", "preprocess"]].to_markdown(index=False))
    # tickets with urls/mentions/hashtags/order refs as extra proof
    pat = tk.ticket_text.str.contains(r"https?://|@|#", regex=True)
    ex2 = tk[pat].head(3).copy()
    ex2["clean_text"] = ex2.ticket_text.map(lambda s: " ".join(clean_text(s)))
    say("\n### Three tickets with web addresses, mentions, hashtags or order references\n")
    say(ex2[["ticket_id", "ticket_text", "clean_text"]].to_markdown(index=False))
    bad = tk.ticket_text.map(lambda s: " ".join(clean_text(s))).str.contains(r"http|www|@|#|ord\d|[^a-z ]", regex=True)
    say(f"\nclean_text check on all {len(tk)} tickets: {int(bad.sum())} outputs still contain a URL, mention, "
        f"hashtag, order reference, punctuation or digit")

    # ---- BoW / TF-IDF
    docs = preprocess_join(tk.ticket_text)
    bow = CountVectorizer(token_pattern=r"(?u)\b\w+\b").fit(docs)
    tfv = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit(docs)
    B, T = bow.transform(docs), tfv.transform(docs)
    for name, M in [("Bag of Words", B), ("TF-IDF", T)]:
        zero = 100 * (1 - M.nnz / (M.shape[0] * M.shape[1]))
        say(f"{name}: shape {M.shape}, vocabulary {M.shape[1]}, zero cells {zero:.2f}%")

    # ---- manual tf-idf
    corpus = [preprocess(t) for t in tk.ticket_text]
    idx = next(i for i, d in enumerate(corpus) if "refund" in d)
    doc = corpus[idx]
    n_docs, df_ref = len(corpus), sum(1 for d in corpus if "refund" in d)
    tf = doc.count("refund") / len(doc)
    say(f"\n### tfidf_manual worked example\n")
    say(f"Ticket index {idx} ({tk.ticket_id[idx]}): \"{tk.ticket_text[idx]}\"")
    say(f"Preprocessed tokens ({len(doc)}): {doc}")
    say(f"tf('refund') = {doc.count('refund')} / {len(doc)} = {tf:.6f}")
    say(f"idf('refund') = ln({n_docs} / {df_ref}) = ln({n_docs/df_ref:.6f}) = {np.log(n_docs/df_ref):.6f}")
    say(f"tf-idf = {tf:.6f} x {np.log(n_docs/df_ref):.6f} = {tf*np.log(n_docs/df_ref):.6f}")
    say(f"tfidf_manual(corpus, {idx}, 'refund') = {tfidf_manual(corpus, idx, 'refund'):.6f}")
    top = sorted({t: tfidf_manual(corpus, idx, t) for t in set(doc)}.items(), key=lambda kv: -kv[1])[:5]
    say("\nTop-5 terms of that ticket under tfidf_manual:\n")
    say(pd.DataFrame(top, columns=["term", "tfidf_manual"]).round(6).to_markdown(index=False))

    # ---- class balance
    say("\n### Tickets per category\n")
    say(tk.category.value_counts().reindex(CATEGORIES).to_frame("tickets").to_markdown())

    # ---- split
    tr, te = train_test_split(tk, test_size=0.2, random_state=RS, stratify=tk.category)
    say(f"\nSplit: train {len(tr)}, test {len(te)} (test per class: {te.category.value_counts().to_dict()})")

    # ---- classifier 1
    pipe = Pipeline([("prep", FunctionTransformer(preprocess_join)),
                     ("tfidf", TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), sublinear_tf=True)),
                     ("clf", LogisticRegression(max_iter=2000, C=10, random_state=RS))])
    pipe.fit(tr.ticket_text.tolist(), tr.category)
    p1 = pipe.predict(te.ticket_text.tolist())
    f1_1 = f1_score(te.category, p1, average="macro")
    say("\n### Classifier 1 (TF-IDF + logistic regression) per-class metrics (test)\n")
    say(per_class(te.category, p1).to_markdown())
    say(f"\nClassifier 1 macro-F1: {f1_1:.4f}")
    c1 = cm(te.category, p1)
    say("\n### Classifier 1 confusion matrix (rows = true, columns = predicted)\n")
    say(c1.to_markdown())
    say(f"Row sums: {c1.sum(axis=1).tolist()}")
    joblib.dump(pipe, TFIDF_MODEL)

    # ---- classifier 2
    torch.manual_seed(RS); np.random.seed(RS); random.seed(RS)
    Etr = embed(tr.ticket_text.map(light_clean))
    Ete = embed(te.ticket_text.map(light_clean))
    assert Etr.shape[1] == 384 and Ete.shape[1] == 384
    say(f"\nEmbedding matrices: train {Etr.shape}, test {Ete.shape} (384 columns asserted)")
    lab = {c: i for i, c in enumerate(CATEGORIES)}
    Xtr, ytr = torch.tensor(Etr, dtype=torch.float32), torch.tensor(tr.category.map(lab).values)
    Xte, yte = torch.tensor(Ete, dtype=torch.float32), torch.tensor(te.category.map(lab).values)
    net = make_mlp()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), lr=LR_RATE, weight_decay=WEIGHT_DECAY)
    rows = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        opt.zero_grad()                 # 1 clear gradients
        logits = net(Xtr)               # 2 forward pass
        loss = loss_fn(logits, ytr)     # 3 loss on raw logits + integer labels
        loss.backward()                 # 4 backward pass
        opt.step()                      # 5 parameter update
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                te_loss = loss_fn(net(Xte), yte).item()
                tr_acc = (net(Xtr).argmax(1) == ytr).float().mean().item()
                te_acc = (net(Xte).argmax(1) == yte).float().mean().item()
            rows.append({"epoch": epoch, "train loss": round(loss.item(), 4), "test loss (monitor only)": round(te_loss, 4),
                         "train acc": round(tr_acc, 4), "test acc": round(te_acc, 4)})
    say(f"\n### Classifier 2 training loss every 10 epochs (Adam lr={LR_RATE}, weight_decay={WEIGHT_DECAY}, dropout 0.3, full batch)\n")
    say(pd.DataFrame(rows).to_markdown(index=False))
    net.eval()
    with torch.no_grad():
        p2 = [CATEGORIES[i] for i in net(Xte).argmax(1).tolist()]
    f1_2 = f1_score(te.category, p2, average="macro")
    say("\n### Classifier 2 (MiniLM embeddings + PyTorch MLP) per-class metrics (test)\n")
    say(per_class(te.category, p2).to_markdown())
    say(f"\nClassifier 2 macro-F1: {f1_2:.4f}")
    c2 = cm(te.category, p2)
    say("\n### Classifier 2 confusion matrix\n")
    say(c2.to_markdown())
    say(f"Row sums: {c2.sum(axis=1).tolist()}")
    torch.save(net.state_dict(), MLP_MODEL)

    # ---- comparison
    f1a = f1_score(te.category, p1, average=None, labels=CATEGORIES)
    f1b = f1_score(te.category, p2, average=None, labels=CATEGORIES)
    comp = pd.DataFrame({"TF-IDF + LR F1": f1a, "MiniLM + MLP F1": f1b}, index=CATEGORIES).round(4)
    comp.loc["macro-F1"] = [round(f1_1, 4), round(f1_2, 4)]
    say("\n### Comparison\n")
    say(comp.to_markdown())

    # ---- errors
    te = te.assign(pred_tfidf=p1, pred_mlp=p2)
    err = te[(te.pred_tfidf != te.category) | (te.pred_mlp != te.category)]
    say("\n### All test tickets misclassified by at least one classifier\n")
    say(err[["ticket_id", "ticket_text", "category", "pred_tfidf", "pred_mlp"]].to_markdown(index=False))
    with open(os.path.join("docs", "_text_tables.md"), "w") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
