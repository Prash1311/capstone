"""Part D: chunking, embeddings, cosine similarity, a plain-file vector store and retrieval.

Usage:  python -m src.rag   (builds data/processed/policy_store.jsonl and runs the retrieval evaluation)
"""
import json
import os
import re
from functools import lru_cache

import numpy as np

from src.text import STOP_WORDS, embed

POLICIES = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.jsonl")
FIXED_SIZE = 200
SECTION_RE = re.compile(r"^## (P\d{2}) - (.+)$", re.M)


def read_handbook(path=POLICIES):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunks(text=None):
    """One chunk per policy section. Returns a list of dicts: id, title, text, start, end (char offsets)."""
    text = text if text is not None else read_handbook()
    heads = list(SECTION_RE.finditer(text))
    chunks = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[m.end():end].strip()
        chunks.append({"id": m.group(1), "title": m.group(2).strip(),
                       "text": f"{m.group(1)} - {m.group(2).strip()}: {body}", "start": m.start(), "end": end})
    return chunks


def fixed_chunks(text=None, size=FIXED_SIZE):
    """Cut the whole handbook into consecutive chunks of `size` characters (no overlap)."""
    text = text if text is not None else read_handbook()
    sections = section_chunks(text)
    out = []
    for n, s in enumerate(range(0, len(text), size)):
        e = min(s + size, len(text))
        overlaps = [c["id"] for c in sections if s < c["end"] and e > c["start"]]
        out.append({"id": f"F{n:02d}", "text": text[s:e], "start": s, "end": e, "policies": overlaps})
    return out


def cosine_sim(a, b):
    """Cosine similarity of two 1-D vectors: dot(a, b) / (|a| * |b|)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.sqrt(np.dot(a, a)), np.sqrt(np.dot(b, b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def build_store(chunks, path=STORE_PATH):
    """Embed chunks and persist one JSON line per chunk: chunk_id, text, vector."""
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape[1] == 384
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vecs):
            f.write(json.dumps({"chunk_id": c["id"], "text": c["text"], "vector": [float(x) for x in v]}) + "\n")
    return path


def load_store(path=STORE_PATH):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {"ids": [r["chunk_id"] for r in rows], "texts": [r["text"] for r in rows],
            "vectors": np.array([r["vector"] for r in rows])}


@lru_cache(maxsize=1)
def default_store():
    if not os.path.exists(STORE_PATH):
        build_store(section_chunks())
    return load_store()


def retrieve(query, k=3, store=None):
    """Top-k chunks by cosine similarity to the embedded query, highest first.

    Returns a list of dicts: chunk_id, text, score.
    """
    store = store if store is not None else default_store()
    q = embed([query])[0]
    scores = [cosine_sim(q, v) for v in store["vectors"]]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [{"chunk_id": store["ids"][i], "text": store["texts"][i], "score": scores[i]} for i in order]


def keyword_tokens(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP_WORDS}


def keyword_retrieve(query, chunks, k=3):
    """Baseline: score = number of distinct query words (lowercased, stop words removed) in the chunk."""
    q = keyword_tokens(query)
    scores = [len(q & keyword_tokens(c["text"])) for c in chunks]
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])[:k]   # stable: ties keep handbook order
    return [{"chunk_id": chunks[i]["id"], "score": scores[i]} for i in order]
