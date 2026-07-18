"""
RadSight AI - FastAPI backend.

Endpoints:
  GET  /api/health          -> liveness check
  POST /api/analyze         -> upload a chest X-ray image, get predictions +
                                Grad-CAM heatmap + draft report
Serves the static frontend at /
"""

import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import model, report

app = FastAPI(
    title="RadSight AI - Prototype",
    description="AI-assisted chest X-ray analysis prototype. NOT for clinical use.",
    version="0.1.0-phase1",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg"}
MAX_FILE_SIZE_MB = 15

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": model._model is not None}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Please upload a PNG or JPEG chest X-ray.",
        )

    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File too large (max {MAX_FILE_SIZE_MB}MB).")

    start = time.time()
    try:
        predictions = model.predict(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not process image: {e}")

    top_pathology = next(iter(predictions))
    try:
        heatmap = model.gradcam_overlay(image_bytes, top_pathology)
    except Exception:
        heatmap = None  # Grad-CAM is best-effort; don't fail the whole request

    draft_report = report.generate_report(predictions)
    elapsed_ms = round((time.time() - start) * 1000)

    return {
        "predictions": predictions,
        "top_finding": top_pathology,
        "heatmap_image": heatmap,
        "heatmap_pathology": top_pathology,
        "report": draft_report,
        "inference_time_ms": elapsed_ms,
        "disclaimer": (
            "This is a research prototype, not a diagnostic device. "
            "It has not been cleared by any regulatory body (FDA/CE/etc.). "
            "All output must be reviewed by a licensed radiologist."
        ),
    }


# Serve frontend last so /api routes above take precedence
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
