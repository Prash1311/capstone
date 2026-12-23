"""Part D: prompt builder, deterministic mock LLM and grounded answer().

No network service is ever called: mock_llm only parses the prompt it is given.
"""
import os
import re

from src.rag import retrieve

MIN_SCORE = 0.21            # minimum top-1 cosine score; chosen from evidence in docs/rag_report.md
NO_POLICY = "No policy found for this question."
INSUFFICIENT_MARK = "CONTEXT_STATUS: INSUFFICIENT"
MAX_WORDS = 80
PROMPT_PATH = os.path.join("prompts", "system_prompt.md")

GOAL = ("You are the Swiggy Care Copilot. Answer the customer's care question using only the care "
        "policy handbook excerpts, tool results and memory given in the Context section.")
CONSTRAINT = ("- Answer only from the Context. Do not invent rules, amounts or timelines.\n"
              "- Cite the source tag of the chunk you used: the policy ID in square brackets, e.g. [P05], "
              "or [MEMORY] for remembered facts.\n"
              "- If the Context does not contain the answer, or is marked " + INSUFFICIENT_MARK +
              ", reply exactly: " + NO_POLICY + "\n"
              f"- Keep the answer under {MAX_WORDS} words.")
FORMAT = ("One short paragraph of plain text, under 80 words, ending with the source tag in square "
          "brackets:\n<answer text> [<SOURCE_TAG>]\nor, when no policy applies, exactly:\n" + NO_POLICY)
EXAMPLE = """Example 1 (answer with citation)
Context:
[P06] P06 - Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online.
Question: Can I pay cash for a 2500 INR order?
Answer: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06]

Example 2 (refusal, no policy applies)
Context:
CONTEXT_STATUS: INSUFFICIENT
Question: What is the best phone to buy this year?
Answer: No policy found for this question."""


def static_prompt():
    """The static part of the prompt (saved as prompts/system_prompt.md)."""
    return (f"### Goal\n{GOAL}\n\n### Constraint\n{CONSTRAINT}\n\n### Format\n{FORMAT}\n\n"
            f"### Example\n{EXAMPLE}\n")


def format_chunk(chunk):
    """'[TAG] text' line for a context chunk; chunk needs 'tag' (or 'chunk_id') and 'text'."""
    tag = chunk.get("tag") or chunk.get("chunk_id")
    text = " ".join(str(chunk["text"]).split())
    return f"[{tag}] {text}"


def build_prompt(query, chunks, history=None, sufficient=True):
    """One prompt string with Goal, Context, Constraint, Format and Example sections.

    chunks: list of dicts with 'tag'/'chunk_id' and 'text' (first chunk is the one the answer must use).
    history: optional list of strings (buffer view of the conversation).
    """
    if sufficient and chunks:
        context = "\n".join(format_chunk(c) for c in chunks)
    else:
        context = INSUFFICIENT_MARK
    hist = "\n".join(history) if history else "(none)"
    return (f"### Goal\n{GOAL}\n\n"
            f"### Context\n{context}\n\n"
            f"### Constraint\n{CONSTRAINT}\n\n"
            f"### Format\n{FORMAT}\n\n"
            f"### Example\n{EXAMPLE}\n\n"
            f"### Conversation so far\n{hist}\n\n"
            f"### Question\n{query}\n")


def _context_section(prompt):
    m = re.search(r"### Context\n(.*?)\n### ", prompt, re.S)
    return m.group(1).strip() if m else ""


def mock_llm(prompt):
    """Deterministic stand-in for an LLM: answer from the first Context chunk only, ending with its tag."""
    ctx = _context_section(prompt)
    if not ctx or INSUFFICIENT_MARK in ctx:
        return NO_POLICY
    first = ctx.splitlines()[0]
    m = re.match(r"\[([^\]]+)\]\s*(.*)", first)
    if not m:
        return NO_POLICY
    tag, text = m.group(1), m.group(2)
    text = re.sub(r"^P\d{2} - [^:]+:\s*", "", text)          # drop the section heading of a policy chunk
    sentences = re.split(r"(?<=[.!?])\s+", text)
    words, out = 0, []
    for s in sentences:
        n = len(s.split())
        if out and words + n > MAX_WORDS - 2:
            break
        out.append(s)
        words += n
    body = " ".join(out)
    body = " ".join(body.split()[:MAX_WORDS - 2])
    return f"{body} [{tag}]"


def answer(query, k=3, return_details=False):
    """Retrieve, check sufficiency with MIN_SCORE, build the prompt and call mock_llm."""
    hits = retrieve(query, k=k)
    sufficient = bool(hits) and hits[0]["score"] >= MIN_SCORE
    prompt = build_prompt(query, hits, sufficient=sufficient)
    out = mock_llm(prompt)
    if return_details:
        return {"answer": out, "top1": hits[0]["chunk_id"], "top1_score": hits[0]["score"],
                "sufficient": sufficient, "prompt": prompt}
    return out


if __name__ == "__main__":
    os.makedirs("prompts", exist_ok=True)
    with open(PROMPT_PATH, "w", encoding="utf-8") as f:
        f.write("# System prompt (static part)\n\n" + static_prompt())
    print(answer("Can I use two coupons together?"))
