"""Part E: scripted 12-turn session, eight scenarios and the three invalid-input cases.

Usage:  python -m src.agent_eval   (prints everything, writes docs/_agent_tables.md)
"""
import json

import pandas as pd

from src.agent import RULES, run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory

SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", {"delay": 104, "inr": 100, "policy": "P01"}),
    ("Order ORD000047 arrived late", {"delay": 58, "inr": 50, "policy": "P01"}),
    ("ORD000009 reached after a long wait", {"delay": 30, "inr": 50, "policy": "P01"}),
    ("ORD000001 was a bit late", {"delay": 29, "inr": 0}),
    ("ORD000002 was fine, just checking the status", {"delay": 8, "inr": 0}),
    ("ORD999999 never reached me", {"tools": ["get_order_details"], "refuse": True}),
    ("Where is ORD00026?", {"tools": [], "refuse": True}),
    ("How long does a card refund take?", {"tools": ["search_policy"], "policy": "P02"}),
]
OUT = []


def say(*p):
    t = " ".join(str(x) for x in p)
    print(t)
    OUT.append(t)


def source(r):
    a = r["answer"]
    if a.endswith("[MEMORY]"):
        act = r["trace"][0]["action"]
        return "key facts" if act == "memory.key_facts" and "noted" in a else (
            "vector-memory recall" if act == "memory.recall" else "key facts (greeting)")
    if r["tools"][:1] == ["get_order_details"] and "[P01]" in a:
        return "remembered order ID (key facts) + tools" if "ORD" not in r["perceived"]["text"] else "tools"
    return "policy retrieval"


def main():
    say("### Rule table (from `RULES` in src/agent.py)\n")
    say(pd.DataFrame(RULES, columns=["rule", "condition", "tools / action"]).to_markdown(index=False))

    mem = Memory()
    rows = []
    for i, msg in enumerate(SESSION, 1):
        r = run_agent(msg, mem)
        b = r["buffer"]
        assert b["view_tokens"] <= MAX_CONTEXT_TOKENS
        rows.append({"turn": i, "user": msg, "answer": r["answer"], "tools called": ", ".join(r["tools"]) or "none",
                     "buffer view tokens": b["view_tokens"], "buffer turns kept / stored": f"{b['view_turns']}/{b['buffer_turns']}",
                     "older turns dropped": f"yes ({b['dropped']})" if b["dropped"] else "no",
                     "recalled turns (turn: score)": "; ".join(f"{x['turn']}: {x['score']:.4f}" for x in r.get("recalled", [])) or "none",
                     "answer source": source(r)})
    say(f"\n### Scripted 12-turn session (one Memory, MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS})\n")
    say(pd.DataFrame(rows).to_markdown(index=False))
    say(f"\nKey facts at the end: {json.dumps(mem.key_facts)}")
    say(f"Vector memory entries: {len(mem.vectors)}; buffer messages stored: {len(mem.buffer)}")

    srows = []
    for n, (msg, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        comp = next((t["observation"] for t in r["trace"] if t["action"] == "check_delay_compensation"), {})
        ok = True
        if "delay" in exp:
            ok &= comp.get("delay_min") == exp["delay"] and comp.get("compensation_inr") == exp["inr"]
        if "policy" in exp:
            ok &= r["answer"].endswith(f"[{exp['policy']}]")
        if "tools" in exp:
            ok &= r["tools"] == exp["tools"]
        if exp.get("refuse"):
            ok &= r["answer"].startswith("Sorry")
        srows.append({"#": n, "message": msg, "tools called": ", ".join(r["tools"]) or "none",
                      "delay_min": comp.get("delay_min", "-"), "compensation INR": comp.get("compensation_inr", "-"),
                      "answer": r["answer"], "matches expected": ok})
    say("\n### Scenario evaluation (fresh session each)\n")
    say(pd.DataFrame(srows).to_markdown(index=False))
    say(f"\nScenarios matching expected: {sum(r['matches expected'] for r in srows)}/8")

    say("\n### Invalid-input cases with full traces\n")
    for msg in ["Where is ORD00026?", "   ", "ORD999999 never reached me"]:
        r = run_agent(msg, Memory())
        say(f"Message: {msg!r}  ->  tools called: {r['tools'] or 'none'}")
        say(f"Answer: {r['answer']}")
        say("Trace:\n```json\n" + json.dumps(r["trace"], indent=2, default=str) + "\n```\n")

    r = run_agent("ORD000266 was delivered so late, what do I get?", Memory())
    say("### Example full trace (scenario 1)\n")
    say("```json\n" + json.dumps(r["trace"], indent=2, default=str) + "\n```")
    with open("docs/_agent_tables.md", "w") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
