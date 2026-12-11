"""FastAPI server for Project 2: Silent Revolver Credit Default Early Warning."""

import os
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import DefaultPredictRequest, DefaultPredictResponse
from backend.service import DefaultEarlyWarningService

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app = FastAPI(
    title="Silent Revolver Detector — Credit Default Early Warning API",
    description=(
        "Project 2 (30,000 UCI/Kaggle Credit Card Clients) — Built by Gaurav Yadav (NIT Jalandhar). "
        "Solves Utilization Blindness by catching low-utilization silent revolvers under fixed analyst call budgets."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = DefaultEarlyWarningService()


@app.get("/api/health", tags=["System"])
def health():
    return {
        "status": "ok",
        "models_loaded": list(service.pipelines.keys()),
        "holdout_accounts": service.data["split_summary"]["test_accounts"],
    }


@app.get("/api/overview", tags=["Analytics"])
def get_overview():
    return service.get_overview()


@app.get("/api/alerts", tags=["Prioritization"])
def get_alerts(
    strategy: str = Query("gradient_boosting", description="gradient_boosting | expected_loss | logistic_regression"),
    budget: int = Query(100, description="Fixed call budget: 100, 250, or 500"),
    limit_rows: int = Query(30, ge=5, le=100, description="Number of top rows to preview in UI table"),
):
    try:
        return service.get_alerts(strategy=strategy, budget=budget, limit_rows=limit_rows)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/client/{client_id}", tags=["Traceability"])
def get_client(client_id: int):
    try:
        return service.get_client(client_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/predict", response_model=DefaultPredictResponse, tags=["Live ML Inference"])
def predict_live(payload: DefaultPredictRequest):
    return service.predict_live(payload)


if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))