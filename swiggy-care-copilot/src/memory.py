"""Part E: conversation memory = buffer + key facts + vector memory, with a context-window guard."""
import re

from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150        # tokens approximated as whitespace-separated words
NAME_RE = re.compile(r"\b(?:I am|I'm|My name is)\s+([A-Z][a-zA-Z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)")
ORDER_RE = re.compile(r"\bORD\d{6}\b")


def n_tokens(text):
    return len(str(text).split())


class Memory:
    """Conversation buffer, key-facts dictionary and vector memory for one session."""

    def __init__(self):
        self.buffer = []          # [{"role": "user"|"AI", "text": str}]
        self.key_facts = {}       # name, city, last_order_id
        self.vectors = []         # [{"turn": int, "text": str, "vector": np.ndarray}]
        self.turn = 0             # number of user turns so far

    # -------------------------------------------------- key facts
    def update_facts(self, text):
        m = NAME_RE.search(text)
        if m:
            self.key_facts["name"] = m.group(1)
        m = CITY_RE.search(text)
        if m:
            self.key_facts["city"] = m.group(1)
        ids = ORDER_RE.findall(text)
        if ids:
            self.key_facts["last_order_id"] = ids[-1]

    def fact(self, key, default=None):
        return self.key_facts.get(key, default)

    def facts_text(self):
        name = self.key_facts.get("name", "unknown")
        city = self.key_facts.get("city", "unknown")
        order = self.key_facts.get("last_order_id", "none")
        return f"Customer name: {name}. City: {city}. Last order ID mentioned: {order}."

    # -------------------------------------------------- turns
    def add_user(self, text):
        self.turn += 1
        self.buffer.append({"role": "user", "text": text})
        self.update_facts(text)
        self.vectors.append({"turn": self.turn, "text": text, "vector": embed([text])[0]})
        return self.turn

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    # -------------------------------------------------- vector memory
    def recall(self, query, k=2, exclude_turn=None):
        """k most similar past user turns: list of {turn, text, score}, highest first."""
        if not self.vectors:
            return []
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": round(cosine_sim(q, v["vector"]), 4)}
                  for v in self.vectors if v["turn"] != exclude_turn]
        return sorted(scored, key=lambda r: -r["score"])[:k]

    # -------------------------------------------------- context-window guard
    def history_for_prompt(self, max_tokens=MAX_CONTEXT_TOKENS):
        """Most recent buffer turns ('role: text') whose total word count fits within max_tokens."""
        view, used = [], 0
        for msg in reversed(self.buffer):
            line = f"{msg['role']}: {msg['text']}"
            n = n_tokens(line)
            if used + n > max_tokens:
                break
            view.append(line)
            used += n
        return list(reversed(view))

    def buffer_stats(self):
        view = self.history_for_prompt()
        return {"buffer_turns": len(self.buffer), "view_turns": len(view),
                "view_tokens": sum(n_tokens(v) for v in view), "dropped": len(self.buffer) - len(view)}
