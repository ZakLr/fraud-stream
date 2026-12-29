"""FastAPI service: POST /score, POST /labels, GET /health, GET /drift, GET /metrics."""

from __future__ import annotations

import os
import time

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, model_validator

from .config import FEATURE_VERSION, MAX_LATENESS
from .features import LabelMismatch, UnknownPayment
from .scorer import Conflict, Scorer


class PaymentIn(BaseModel):
    payment_id: str = Field(min_length=1, max_length=64)
    customer_id: str = Field(min_length=1, max_length=64)
    merchant_id: str = Field(min_length=1, max_length=64)
    amount_cents: int = Field(gt=0, le=10**9)
    event_ts: int = Field(ge=0)
    arrival_ts: int = Field(ge=0)

    @model_validator(mode="after")
    def _arrives_within_lateness(self) -> "PaymentIn":
        if not 0 <= self.arrival_ts - self.event_ts <= MAX_LATENESS:
            raise ValueError(f"arrival_ts must be 0 to {MAX_LATENESS} seconds after event_ts")
        return self


class LabelIn(BaseModel):
    payment_id: str = Field(min_length=1, max_length=64)
    customer_id: str = Field(min_length=1, max_length=64)
    event_ts: int = Field(ge=0)
    arrival_ts: int = Field(ge=0)
    is_fraud: bool


def create_app(store_path: str, model_path: str, shadow_path: str | None = None) -> FastAPI:
    scorer = Scorer(store_path, model_path, shadow_path)
    registry = CollectorRegistry()
    decisions = Counter("fraud_decisions_total", "Scored payments by decision", ["decision"], registry=registry)
    latency = Histogram("fraud_score_seconds", "POST /score handler latency in seconds", registry=registry)
    alerts = Gauge("fraud_drift_alerts_total", "Drift checks that raised an alert", registry=registry)
    psi_gauge = Gauge("fraud_psi", "PSI at the last drift check", ["feature"], registry=registry)
    app = FastAPI(title="fraud-stream")

    @app.post("/score")
    def score(p: PaymentIn) -> dict:
        start = time.perf_counter()
        try:
            resp = scorer.score(p.model_dump())
        except Conflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        latency.observe(time.perf_counter() - start)
        if not resp["duplicate"]:
            decisions.labels(resp["decision"]).inc()
        return resp

    @app.post("/labels")
    def label(lbl: LabelIn) -> dict:
        try:
            return scorer.label(lbl.model_dump())
        except UnknownPayment as exc:
            raise HTTPException(status_code=404, detail=f"unknown payment {exc}") from exc
        except LabelMismatch as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "feature_version": FEATURE_VERSION,
            "model_version": scorer.bundle.model_version,
            "shadow_model_version": scorer.shadow.model_version if scorer.shadow else None,
        }

    @app.get("/drift")
    def drift() -> dict:
        return scorer.drift

    @app.get("/metrics")
    def metrics() -> Response:
        alerts.set(scorer.alerts)
        for name, value in scorer.drift.get("feature_psi", {}).items():
            psi_gauge.labels(name).set(value)
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


def create_app_from_env() -> FastAPI:
    """Entry point for uvicorn: fraudstream.service:create_app_from_env --factory"""
    return create_app(
        os.environ.get("FRAUD_STORE", "data/store.sqlite"),
        os.environ.get("FRAUD_MODEL", "models/champion.pkl"),
        os.environ.get("FRAUD_SHADOW") or None,
    )
