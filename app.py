"""
app.py
-------
FastAPI REST API server for the Driver Distraction & Drowsiness Monitoring System.

Endpoints:
  POST /predict  — Upload an image and get a distraction/drowsiness prediction.
  GET  /health   — Check if the API is running and whether the model is loaded.
  GET  /classes  — List all 12 detection class names.

Usage:
  uvicorn app:app --reload
  Then open: http://127.0.0.1:8000/docs  (Swagger UI)

Requirements:
  best.pt must exist (run train.py first). The API starts gracefully even if
  the model is missing, but /predict will return an error until it's available.
"""

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────

import os
import io
import tempfile
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image  # Pillow — used to validate uploaded images

# ultralytics YOLO (imported inside functions to avoid crash if not installed)
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

MODEL_PATH = "best.pt"   # trained model weights (must exist after training)
DEVICE     = "cpu"        # inference device

# Full list of 12 class names (matches data.yaml order)
CLASS_NAMES = [
    "c0 - Safe Driving",
    "c1 - Texting",
    "c2 - Talking on the phone",
    "c3 - Operating the Radio",
    "c4 - Drinking",
    "c5 - Reaching Behind",
    "c6 - Hair and Makeup",
    "c7 - Talking to Passenger",
    "d0 - Eyes Closed",
    "d1 - Yawning",
    "d2 - Nodding Off",
    "d3 - Eyes Open",
]

# ─────────────────────────────────────────────
# MODEL LOADING (at startup)
# ─────────────────────────────────────────────

# We attempt to load the model when the module is first imported.
# If best.pt doesn't exist yet, we log a warning but don't crash.
model = None  # global model variable — None means not loaded

def load_model():
    """Attempt to load best.pt; set global `model` on success."""
    global model

    if not ULTRALYTICS_AVAILABLE:
        print("⚠️  WARNING: 'ultralytics' package not installed. Run: pip install ultralytics")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"⚠️  WARNING: '{MODEL_PATH}' not found.")
        print("   The API will start, but /predict will fail until the model is trained.")
        print("   Run: python train.py — then restart this server.")
        return

    try:
        model = YOLO(MODEL_PATH)
        print(f"✅ Model loaded successfully from: {os.path.abspath(MODEL_PATH)}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")

# Load model on import
load_model()


# ─────────────────────────────────────────────
# FASTAPI APP SETUP
# ─────────────────────────────────────────────

app = FastAPI(
    title       = "Driver Distraction & Drowsiness Monitoring API",
    description = (
        "Upload a driver image to detect distraction or drowsiness using YOLOv8. "
        "Detects 12 classes including texting, phone use, yawning, eyes closed, and more."
    ),
    version     = "1.0.0",
)

# ── CORS Middleware ──────────────────────────────────────────────────────────
# Allow requests from any origin (useful for frontend apps, Swagger UI, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],   # allow all origins
    allow_credentials = True,
    allow_methods     = ["*"],   # allow all HTTP methods
    allow_headers     = ["*"],   # allow all headers
)


# ─────────────────────────────────────────────
# ENDPOINT: GET /health
# ─────────────────────────────────────────────

@app.get(
    "/health",
    summary     = "Health Check",
    description = "Returns API status and whether the YOLO model is loaded.",
)
def health_check():
    """
    Returns:
        JSON with API status and model_loaded flag.
    """
    return {
        "status"       : "API is running",
        "model_loaded" : model is not None,
        "model_path"   : os.path.abspath(MODEL_PATH) if os.path.exists(MODEL_PATH) else "Not found",
    }


# ─────────────────────────────────────────────
# ENDPOINT: GET /classes
# ─────────────────────────────────────────────

@app.get(
    "/classes",
    summary     = "List All Classes",
    description = "Returns the full list of all 12 detectable class names.",
)
def get_classes():
    """
    Returns:
        JSON with class count and a list of all class names.
    """
    return {
        "num_classes" : len(CLASS_NAMES),
        "classes"     : [
            {"id": i, "name": name}
            for i, name in enumerate(CLASS_NAMES)
        ],
    }


# ─────────────────────────────────────────────
# ENDPOINT: POST /predict
# ─────────────────────────────────────────────

@app.post(
    "/predict",
    summary     = "Predict Driver Distraction",
    description = (
        "Upload a JPEG or PNG image of a driver. "
        "Returns the predicted distraction/drowsiness class and confidence."
    ),
)
async def predict(file: UploadFile = File(..., description="Image file (JPEG or PNG)")):
    """
    Args:
        file: Uploaded image file via multipart/form-data.

    Returns:
        JSON with filename, predicted_class, confidence, and status.
    """

    # ── Guard: model must be loaded ──────────────────────────────────
    if model is None:
        raise HTTPException(
            status_code = 503,
            detail      = (
                "Model not loaded. Please run 'python train.py' first to generate best.pt, "
                "then restart the API server."
            ),
        )

    # ── Validate file type ───────────────────────────────────────────
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg", "image/bmp"):
        raise HTTPException(
            status_code = 400,
            detail      = f"Unsupported file type: {file.content_type}. Please upload JPEG or PNG.",
        )

    # ── Read uploaded bytes ──────────────────────────────────────────
    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # ── Validate it's a real image using Pillow ──────────────────────
    try:
        pil_image = Image.open(io.BytesIO(image_bytes))
        pil_image.verify()  # check for corruption
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    # ── Save to a temporary file (YOLO needs a file path) ───────────
    suffix = ".jpg" if "jpeg" in (file.content_type or "") else ".png"
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp_file.write(image_bytes)
        tmp_file.flush()
        tmp_file.close()
        tmp_path = tmp_file.name

        # ── Run YOLO inference ───────────────────────────────────────
        results = model.predict(
            source  = tmp_path,
            conf    = 0.1,      # low threshold to always return a result
            device  = DEVICE,
            verbose = False,
        )

        result = results[0]  # single image

        # ── Extract best detection ───────────────────────────────────
        if result.boxes and len(result.boxes) > 0:
            confidences = result.boxes.conf.tolist()
            class_ids   = result.boxes.cls.tolist()

            best_idx    = confidences.index(max(confidences))
            best_cls_id = int(class_ids[best_idx])
            best_conf   = confidences[best_idx]

            if best_cls_id < len(CLASS_NAMES):
                predicted_class = CLASS_NAMES[best_cls_id]
            else:
                predicted_class = f"Class {best_cls_id}"

            confidence_str = f"{best_conf * 100:.2f}%"
        else:
            predicted_class = "No detection"
            confidence_str  = "0.00%"

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    finally:
        # Always clean up the temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # ── Return JSON response ─────────────────────────────────────────
    return {
        "filename"        : file.filename,
        "predicted_class" : predicted_class,
        "confidence"      : confidence_str,
        "status"          : "success",
    }


# ─────────────────────────────────────────────
# UVICORN ENTRY POINT (optional direct run)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    # Run with: python app.py  OR  uvicorn app:app --reload
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
