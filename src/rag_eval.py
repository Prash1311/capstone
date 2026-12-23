"""Part D: evaluation of chunkers, cosine check, retrieval hit@k and the hallucination check.

Usage:  python -m src.rag_eval   (prints all tables, writes docs/_rag_tables.md)
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.llm import MIN_SCORE, NO_POLICY, answer
from src.rag import (STORE_PATH, build_store, cosine_sim, fixed_chunks, keyword_retrieve, load_store,
                     retrieve, section_chunks)
from src.text import embed

QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]
OUT = []


def say(*p):
    t = " ".join(str(x) for x in p)
    print(t)
    OUT.append(t)


def to_store(chunks):
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape[1] == 384
    return {"ids": [c["id"] for c in chunks], "texts": [c["text"] for c in chunks], "vectors": vecs}, vecs


def main():
    sec, fix = section_chunks(), fixed_chunks()
    say(f"Section chunks: {len(sec)} ({', '.join(c['id'] for c in sec)})")
    say(f"Fixed-size chunks (200 characters): {len(fix)}")
    cut = [c for c in fix if c["text"][:1].isalnum() and c["start"] > 0 and fix[int(c['id'][1:]) - 1]["text"][-1:].isalnum()]
    say("\n### Three fixed-size chunks that start or end mid-word or mid-sentence\n")
    for c in cut[:3]:
        say(f"- {c['id']} (chars {c['start']}-{c['end']}, overlaps {c['policies']}): `{c['text']!r}`")

    # embeddings and cosine check
    sec_store, sec_vecs = to_store(sec)
    fix_store, fix_vecs = to_store(fix)
    say(f"\nEmbedding matrices: section {sec_vecs.shape}, fixed {fix_vecs.shape} (384 columns asserted)")
    allv = np.vstack([sec_vecs, fix_vecs])
    rng = np.random.default_rng(42)
    pairs = rng.choice(len(allv), size=(30, 2))
    diffs = [abs(cosine_sim(allv[i], allv[j]) - cosine_similarity(allv[i:i + 1], allv[j:j + 1])[0, 0]) for i, j in pairs]
    say(f"cosine_sim vs sklearn cosine_similarity on {len(pairs)} pairs: largest absolute difference {max(diffs):.3e} "
        f"(all within 1e-6: {max(diffs) < 1e-6})")
    assert max(diffs) < 1e-6

    build_store(sec)
    store = load_store(STORE_PATH)
    say(f"Persisted section store: {STORE_PATH} ({len(store['ids'])} entries: chunk_id, text, vector)")

    # retrieval evaluation
    rows, hits = [], {"section": [0, 0], "fixed": [0, 0], "keyword": [0, 0]}
    for n, (q, gold) in enumerate(QUESTIONS, 1):
        rs = retrieve(q, 3, store)
        rf = retrieve(q, 3, fix_store)
        rk = keyword_retrieve(q, sec, 3)
        fpol = {c["id"]: c["policies"] for c in fix}
        s_ok = [r["chunk_id"] == gold for r in rs]
        f_ok = [gold in fpol[r["chunk_id"]] for r in rf]
        k_ok = [r["chunk_id"] == gold for r in rk]
        for key, ok in [("section", s_ok), ("fixed", f_ok), ("keyword", k_ok)]:
            hits[key][0] += ok[0]
            hits[key][1] += any(ok)
        rows.append({"#": n, "question": q, "gold": gold,
                     "section top-1": f"{rs[0]['chunk_id']} ({rs[0]['score']:.3f}){'' if s_ok[0] else ' x'}",
                     "fixed top-1": f"{rf[0]['chunk_id']} {fpol[rf[0]['chunk_id']]}{'' if f_ok[0] else ' x'}",
                     "keyword top-1": f"{rk[0]['chunk_id']} ({rk[0]['score']} words){'' if k_ok[0] else ' x'}",
                     "keyword hit@3": any(k_ok)})
    say("\n### Top-1 result per question (x = wrong)\n")
    say(pd.DataFrame(rows).to_markdown(index=False))
    summ = pd.DataFrame([{"method": m, "hit@1": f"{h[0]}/12 ({h[0]/12*100:.1f}%)",
                          "hit@3": f"{h[1]}/12 ({h[1]/12*100:.1f}%)"} for m, h in
                         [("semantic, section chunks", hits["section"]), ("semantic, fixed 200-char chunks", hits["fixed"]),
                          ("keyword baseline, section chunks", hits["keyword"])]])
    say("\n### Hit rates\n")
    say(summ.to_markdown(index=False))

    # hallucination check
    hr = []
    for q, gold in QUESTIONS + [(q, None) for q in OUT_OF_SCOPE]:
        d = answer(q, return_details=True)
        ok = (d["answer"] == NO_POLICY) if gold is None else d["answer"].endswith(f"[{gold}]")
        hr.append({"question": q, "expected": gold or "refuse", "top-1": d["top1"],
                   "top-1 score": round(d["top1_score"], 4), "answered with": d["answer"][-5:] if d["answer"] != NO_POLICY else "REFUSED",
                   "correct": ok})
    hdf = pd.DataFrame(hr)
    say(f"\n### Hallucination check with MIN_SCORE = {MIN_SCORE}\n")
    say(hdf.to_markdown(index=False))
    ins, oos = hdf.iloc[:12], hdf.iloc[12:]
    say(f"\nIn-scope correct policy ID: {int(ins.correct.sum())}/12; in-scope wrongly refused: "
        f"{int((ins['answered with'] == 'REFUSED').sum())}; out-of-scope correctly refused: {int(oos.correct.sum())}/3")
    say(f"Lowest in-scope top-1 score: {ins['top-1 score'].min():.4f}; highest out-of-scope top-1 score: {oos['top-1 score'].max():.4f}")
    say("\nExample answer (question 5):\n\n" + answer(QUESTIONS[4][0]))
    with open("docs/_rag_tables.md", "w") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
