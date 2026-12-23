"""Part F: FastAPI service for the Swiggy Care Copilot.

Start:  uvicorn app:app --host 127.0.0.1 --port 8000
"""
from datetime import date
from typing import Dict, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import ROUTING_CLASSIFIER, classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0.0")
SESSIONS: Dict[str, Memory] = {}


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """Reject invalid payloads with HTTP 422 and a compact list of field errors (no crash)."""
    errors = [{"field": ".".join(str(x) for x in e.get("loc", [])[1:]), "error": e.get("msg")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "invalid request", "errors": errors})


class Order(BaseModel):
    """A cleaned order (all fields predict_one needs; refund_requested is not needed)."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)


class Ticket(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class AskRequest(BaseModel):
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)


@app.get("/health")
def health():
    load_model(DEFAULT_VERSION)
    return {"status": "ok", "model_version": DEFAULT_VERSION, "risk_threshold": RISK_THRESHOLD,
            "ticket_classifier": ROUTING_CLASSIFIER}


@app.post("/predict-risk")
def predict_risk(order: Order):
    rec = order.model_dump()
    rec["order_date"] = order.order_date.isoformat()
    p = predict_one(rec)
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "is_high_risk": p >= RISK_THRESHOLD, "model_version": DEFAULT_VERSION}


@app.post("/triage")
def triage(ticket: Ticket):
    if not ticket.text.strip():
        raise HTTPException(status_code=422, detail="ticket text must not be blank")
    cat, conf = classify_ticket(ticket.text)
    return {"category": cat, "confidence": round(conf, 4)}


@app.post("/ask")
def ask(req: AskRequest):
    mem = SESSIONS.setdefault(req.session_id, Memory())
    out = run_agent(req.message, mem)
    return {"session_id": req.session_id, "answer": out["answer"], "tools": out["tools"], "trace": out["trace"]}
