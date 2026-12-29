"""FastAPI application for FairGhar."""

from contextlib import asynccontextmanager
import json
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.schemas import CheckPriceRequest, CheckPriceResponse
from src.predict import check_house_price, load_model_artifact
from src.train import INSIGHTS_PATH, METRICS_PATH, PIPELINE_PATH

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model artifact, metrics, and insights once at startup."""
    app.state.artifact = load_model_artifact(PIPELINE_PATH)
    app.state.metrics = (
        json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        if METRICS_PATH.exists()
        else {}
    )
    app.state.insights = (
        json.loads(INSIGHTS_PATH.read_text(encoding="utf-8"))
        if INSIGHTS_PATH.exists()
        else {}
    )
    yield


app = FastAPI(
    title="FairGhar API",
    description="Bengaluru house asking-price fairness checker",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return clear, readable validation error messages."""
    messages = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", []) if part != "body")
        msg = err.get("msg", "Invalid input")
        messages.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse(
        status_code=422,
        content={
            "detail": "; ".join(messages),
            "errors": exc.errors(),
        },
    )


def _get_artifact(request: Request) -> dict[str, Any]:
    artifact = getattr(request.app.state, "artifact", None)
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact is not loaded. Run training first.",
        )
    return artifact


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Health check endpoint."""
    artifact = getattr(request.app.state, "artifact", None)
    return {
        "status": "ok" if artifact is not None else "degraded",
        "model_loaded": artifact is not None,
        "model_name": artifact.get("model_name") if artifact else None,
    }


@app.get("/areas")
def get_areas(request: Request) -> dict[str, Any]:
    """Return the list of known frequent areas plus 'other'."""
    artifact = _get_artifact(request)
    areas = list(artifact.get("frequent_locations", []))
    return {
        "count": len(areas),
        "areas": areas,
        "other_label": "other",
    }


@app.get("/insights")
def get_insights(request: Request) -> dict[str, Any]:
    """Return dataset insights for charts."""
    insights = getattr(request.app.state, "insights", None)
    if not insights:
        raise HTTPException(status_code=404, detail="Insights not available.")
    return insights


@app.get("/metrics")
def get_metrics(request: Request) -> dict[str, Any]:
    """Return model comparison and evaluation metrics."""
    metrics = getattr(request.app.state, "metrics", None)
    if not metrics:
        raise HTTPException(status_code=404, detail="Metrics not available.")
    return metrics


@app.post("/check-price", response_model=CheckPriceResponse)
def check_price(payload: CheckPriceRequest, request: Request) -> dict[str, Any]:
    """Evaluate whether a seller's asking price is below, within, or above the calibrated range."""
    artifact = _get_artifact(request)
    if payload.sqft / payload.bhk < 150:
        raise HTTPException(
            status_code=400,
            detail="Square footage is unrealistically small for the selected BHK (must be at least 150 sq ft per BHK).",
        )
    return check_house_price(
        artifact=artifact,
        area=payload.area,
        sqft=payload.sqft,
        bhk=payload.bhk,
        bathrooms=payload.bathrooms,
        asking_price=payload.asking_price,
    )
