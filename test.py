"""
test.py
--------
Batch prediction script for the Driver Distraction & Drowsiness Monitoring System.

What this script does:
  1. Loads the trained best.pt model.
  2. Iterates over every image in datasets/test/images/.
  3. Runs YOLOv8 inference on each image.
  4. Saves the annotated output image to the outputs/ folder.
  5. Prints a result table: filename | predicted class | confidence %.

Run this after train.py has completed and best.pt exists.
"""

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────

import os
import sys
from ultralytics import YOLO  # YOLOv8 inference

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# Path to the trained model weights
MODEL_PATH   = "best.pt"

# Directory containing test images
TEST_IMG_DIR = os.path.join("datasets", "test", "images")

# Directory to save annotated output images
OUTPUT_DIR   = "outputs"

# Class names matching data.yaml (index 0–11)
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
# PREDICTION FUNCTION
# ─────────────────────────────────────────────

def run_batch_prediction():
    """Load model, predict on all test images, save annotated outputs."""

    print("=" * 65)
    print("  Driver Distraction — Batch Prediction (test.py)")
    print("=" * 65)

    # ── Guard: check that best.pt exists ────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"\n  ❌ ERROR: '{MODEL_PATH}' not found!")
        print("     Please run  python train.py  first to generate best.pt.")
        print("     Training must complete before predictions can be made.")
        sys.exit(1)

    # ── Guard: check that test images directory exists ───────────────
    if not os.path.isdir(TEST_IMG_DIR):
        print(f"\n  ❌ ERROR: Test images folder not found: '{TEST_IMG_DIR}'")
        print("     Please run  python generate_dataset.py  first.")
        sys.exit(1)

    # ── Create output directory if it doesn't exist ─────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n  Output folder : {os.path.abspath(OUTPUT_DIR)}")

    # ── Load trained YOLOv8 model ────────────────────────────────────
    print(f"  Loading model : {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("  Model loaded successfully.\n")

    # ── Gather all image files from the test directory ───────────────
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    image_files = sorted([
        f for f in os.listdir(TEST_IMG_DIR)
        if f.lower().endswith(valid_extensions)
    ])

    if not image_files:
        print(f"  ⚠️  No images found in '{TEST_IMG_DIR}'. Nothing to predict.")
        sys.exit(0)

    print(f"  Found {len(image_files)} test image(s). Running predictions...\n")
    print(f"  {'#':<4}  {'Filename':<35}  {'Predicted Class':<30}  {'Confidence':>10}")
    print("  " + "-" * 82)

    # ── Loop through each test image ─────────────────────────────────
    for idx, filename in enumerate(image_files, start=1):
        img_path = os.path.join(TEST_IMG_DIR, filename)

        # Run YOLOv8 inference
        # conf=0.1 → low threshold so we always get at least one detection
        # verbose=False → suppress per-image YOLO console spam
        results = model.predict(
            source  = img_path,
            conf    = 0.1,
            device  = "cpu",
            verbose = False,
        )

        result = results[0]  # single image → first (and only) result

        # ── Extract top prediction ───────────────────────────────────
        if result.boxes and len(result.boxes) > 0:
            # Get the detection with highest confidence
            confidences = result.boxes.conf.tolist()  # list of confidence scores
            class_ids   = result.boxes.cls.tolist()   # list of class indices

            # Find index of highest confidence detection
            best_idx    = confidences.index(max(confidences))
            best_cls_id = int(class_ids[best_idx])
            best_conf   = confidences[best_idx]

            # Map class id to name (use model's names or our fallback list)
            if best_cls_id < len(CLASS_NAMES):
                pred_class = CLASS_NAMES[best_cls_id]
            else:
                pred_class = f"Class {best_cls_id}"

            conf_str = f"{best_conf * 100:.2f}%"
        else:
            # No detections found for this image
            pred_class = "No detection"
            conf_str   = "0.00%"

        # ── Save annotated output image ──────────────────────────────
        out_filename = f"pred_{filename}"
        out_path     = os.path.join(OUTPUT_DIR, out_filename)

        # result.plot() returns a BGR numpy array with boxes/labels drawn
        annotated_img = result.plot()

        import cv2
        cv2.imwrite(out_path, annotated_img)

        # ── Print result row ─────────────────────────────────────────
        print(f"  {idx:<4}  {filename:<35}  {pred_class:<30}  {conf_str:>10}")

    # ── Summary ──────────────────────────────────────────────────────
    print("\n  " + "-" * 82)
    print(f"  ✅ Done! Annotated images saved to: {os.path.abspath(OUTPUT_DIR)}/")
    print("\n  Next step → run: uvicorn app:app --reload")
    print("=" * 65)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_batch_prediction()
