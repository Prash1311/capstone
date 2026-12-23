"""Part E: the care agent loop (Perceive -> Reason -> Act -> Observe) with tools and memory."""
import re

from src.llm import MIN_SCORE, NO_POLICY, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (ORDER_ID_RE, check_delay_compensation, get_order_details, predict_refund_risk,
                       search_policy)

ORDER_MENTION_RE = re.compile(r"\bORD\d+\b", re.I)
COMPENSATION_RE = re.compile(r"\b(late|delay\w*|compensat\w*|credit|wait\w*|what do i get)\b", re.I)
FACT_QUESTION_RE = re.compile(r"\b(my name|which order|who am i|where am i from|my city)\b", re.I)
RECALL_QUESTION_RE = re.compile(r"\b(what did i (ask|say|mention)|earlier|before|previously)\b", re.I)
GREETING_RE = re.compile(r"^\s*(hi|hello|hey|namaste|good (morning|evening|afternoon))\b", re.I)
POLITE_EMPTY = "Sorry, I did not receive any message. Could you please type your question or order ID?"

# The rule table (documented in docs/agent_report.md) -----------------------------------------
RULES = [
    ("R1", "empty or whitespace-only message", "refuse politely, no tool"),
    ("R2", "message contains an order ID that is not ORD + exactly six digits", "refuse politely, no tool"),
    ("R3", "well-formed order ID in the message (any category)",
     "get_order_details; if not found -> refuse, no other tool; else check_delay_compensation + predict_refund_risk"),
    ("R4", "no order ID in the message, a remembered order ID exists, and the message is about lateness/compensation",
     "same tools as R3 on the remembered order"),
    ("R5", "question about the customer's own facts (name, which order)", "no tool; answer from key facts [MEMORY]"),
    ("R6", "question about what was asked earlier", "no tool; answer from vector-memory recall [MEMORY]"),
    ("R7", "greeting / introduction with no question", "no tool; acknowledge using key facts [MEMORY]"),
    ("R8", "any other message (a policy question or complaint), or R3 with a non-delay category and a '?'",
     "search_policy; answer from top policy if top-1 score >= MIN_SCORE, else refuse"),
]


def perceive(message):
    text = "" if message is None else str(message)
    m = ORDER_MENTION_RE.search(text)
    category, conf = (None, None)
    if text.strip():
        category, conf = classify_ticket(text)
    return {"text": text, "order_id": m.group(0).upper() if m else None,
            "category": category, "category_confidence": None if conf is None else round(conf, 4)}


def _entry(thought, action, action_input, observation):
    return {"thought": thought, "action": action, "action_input": action_input, "observation": observation}


def _compensation_chunk(details, comp):
    d, amt = comp["delay_min"], comp["compensation_inr"]
    if amt == 100:
        rule = "a delay of 60 minutes or more earns a wallet credit of INR 100"
    elif amt == 50:
        rule = "a delay of 30 minutes or more (but under 60) earns a wallet credit of INR 50"
    else:
        rule = "credit starts only at a delay of 30 minutes, so no compensation applies (INR 0)"
    text = (f"Order {details['order_id']} was promised in {details['promised_eta_min']} minutes and delivered in "
            f"{details['actual_delivery_min']} minutes, a delay of {d} minutes. Under policy P01, {rule}."
            + (" Credits are added automatically within 24 hours." if amt else ""))
    return {"tag": "P01", "text": text}


def run_agent(message, session=None):
    """Run one turn. `session` is a Memory (created if None). Returns {answer, trace, tools, ...}."""
    mem = session if session is not None else Memory()
    trace, tools = [], []

    # ---------------- Perceive
    inp = perceive(message)
    text, oid = inp["text"], inp["order_id"]

    def finish(answer, extra=None):
        if text.strip():
            mem.add_ai(answer)
        out = {"answer": answer, "trace": trace, "tools": tools, "perceived": inp,
               "buffer": mem.buffer_stats(), "key_facts": dict(mem.key_facts)}
        out.update(extra or {})
        return out

    # ---------------- Reason: validate before acting
    if not text.strip():
        trace.append(_entry("R1: the message is empty, so there is nothing to act on; refuse politely.",
                            "none", None, "validation failed: empty message"))
        return finish(POLITE_EMPTY)
    if oid and not ORDER_ID_RE.fullmatch(oid):
        trace.append(_entry(f"R2: {oid} is not ORD followed by exactly six digits; refuse without calling any tool.",
                            "none", oid, "validation failed: malformed order ID"))
        mem.add_user(text)
        return finish(f"Sorry, {oid} does not look like a valid order ID. Order IDs are ORD followed by six "
                      f"digits, for example ORD000266. Could you please check and send it again?")

    recalled = mem.recall(text, k=2)            # past turns only (current turn not yet stored)
    turn = mem.add_user(text)
    facts_chunk = {"tag": "MEMORY", "text": mem.facts_text()}
    recall_chunks = [{"tag": "MEMORY", "text": f"Turn {r['turn']} (similarity {r['score']:.4f}): {r['text']}"}
                     for r in recalled]

    use_order = oid
    if (not oid and mem.fact("last_order_id") and COMPENSATION_RE.search(text)
            and not FACT_QUESTION_RE.search(text) and not RECALL_QUESTION_RE.search(text)):
        use_order = mem.fact("last_order_id")
    chunks_first, chunks_rest = [], []

    if use_order:
        rule = "R3" if oid else "R4"
        why = (f"{rule}: order ID {use_order} is well-formed" if oid else
               f"R4: no order ID in the message but it is about lateness/compensation; using remembered {use_order}")
        # ---------------- Act
        details = get_order_details(use_order)
        tools.append("get_order_details")
        trace.append(_entry(f"{why}; look the order up first.", "get_order_details", use_order, details))
        if "error" in details:
            return finish(f"Sorry, I could not find order {use_order} in our records. Please check the order ID "
                          f"in your order history and share it again, and I will look into it right away.")
        comp = check_delay_compensation(use_order)
        tools.append("check_delay_compensation")
        trace.append(_entry("Order found; apply policy P01 to its delay.", "check_delay_compensation", use_order, comp))
        risk = predict_refund_risk(use_order)
        tools.append("predict_refund_risk")
        trace.append(_entry("Valid order: score its refund risk for proactive handling (internal, not shown "
                            "to the customer).", "predict_refund_risk", use_order, risk))
        chunks_first.append(_compensation_chunk(details, comp))
        if inp["category"] not in (None, "late_delivery") and "?" in text and not COMPENSATION_RE.search(text):
            res = search_policy(text)
            tools.append("search_policy")
            trace.append(_entry("The message also asks a non-delay question; retrieve the matching policy.",
                                "search_policy", text, res))
            chunks_rest += [{"tag": r["chunk_id"], "text": r["text"]} for r in res["results"]]
        sufficient = True
    elif FACT_QUESTION_RE.search(text):
        trace.append(_entry("R5: the customer asks about their own details; answer from key facts, no tool.",
                            "memory.key_facts", None, dict(mem.key_facts)))
        name, order = mem.fact("name"), mem.fact("last_order_id")
        parts = []
        if order:
            parts.append(f"you complained about order {order}")
        if name:
            parts.append(f"your name is {name}")
        if mem.fact("city"):
            parts.append(f"you are from {mem.fact('city')}")
        facts_answer = ("Here is what I have noted: " + ", ".join(parts) + ".") if parts else \
            "I do not have your name or an order ID noted yet."
        chunks_first.append({"tag": "MEMORY", "text": facts_answer})
        sufficient = True
    elif RECALL_QUESTION_RE.search(text) and recalled:
        best = recalled[0]
        trace.append(_entry("R6: the customer asks what they said earlier; use vector-memory recall, no tool.",
                            "memory.recall", text, recalled))
        chunks_first.append({"tag": "MEMORY", "text": f"Earlier, in turn {best['turn']}, you asked: "
                                                     f"\"{best['text']}\" (recalled with similarity {best['score']:.4f})."})
        sufficient = True
    elif GREETING_RE.search(text) and "?" not in text:
        trace.append(_entry("R7: greeting/introduction with no question; note key facts, no tool.",
                            "memory.key_facts", None, dict(mem.key_facts)))
        name = mem.fact("name")
        city = mem.fact("city")
        greet = f"Hello {name}" if name else "Hello"
        greet += f" from {city}" if city else ""
        chunks_first.append({"tag": "MEMORY", "text": f"{greet}, thanks for reaching out to Swiggy care. "
                                                     f"How can I help you with your order today?"})
        sufficient = True
    else:
        res = search_policy(text)
        tools.append("search_policy")
        top = res["results"][0]
        sufficient = top["score"] >= MIN_SCORE
        trace.append(_entry(f"R8: policy question (category {inp['category']}); retrieve the handbook. "
                            f"Top-1 {top['chunk_id']} score {top['score']:.4f} "
                            f"{'>=' if sufficient else '<'} MIN_SCORE {MIN_SCORE}.", "search_policy", text, res))
        chunks_first += [{"tag": r["chunk_id"], "text": r["text"]} for r in res["results"]]

    # ---------------- Observe: tool results + memory -> prompt -> mock LLM
    if chunks_first and chunks_first[0]["tag"] == "MEMORY":
        context = chunks_first + [facts_chunk] + recall_chunks + chunks_rest
    else:
        context = chunks_first + chunks_rest + [facts_chunk] + recall_chunks
    prompt = build_prompt(text, context, history=mem.history_for_prompt(), sufficient=sufficient)
    answer = mock_llm(prompt)
    trace.append(_entry("Compose the answer from the first context chunk via the mock LLM.", "mock_llm",
                        f"prompt with {len(context)} context chunks", answer))
    return finish(answer, {"turn": turn, "recalled": recalled, "prompt": prompt})
