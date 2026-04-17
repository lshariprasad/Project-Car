"""
evaluate.py
------------
Model evaluation script for the Driver Distraction & Drowsiness Monitoring System.

What this script does:
  1. Loads the trained best.pt model.
  2. Runs YOLOv8 validation on the validation split defined in data.yaml.
  3. Extracts and prints a formatted accuracy report including mAP@50.

mAP@50 (Mean Average Precision at IoU 0.50) is the standard object-detection
metric. A higher value means better detection accuracy.
  - 0.90+ : Excellent
  - 0.70–0.89 : Good
  - 0.50–0.69 : Acceptable
  - <0.50 : Needs improvement (expected on synthetic/tiny datasets)

Run this after train.py has completed and best.pt exists.
"""

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────

import os
import sys
from ultralytics import YOLO  # YOLOv8 evaluation

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

MODEL_PATH = "best.pt"       # trained weights
DATA_YAML  = "data.yaml"     # dataset config with val split
DEVICE     = "cpu"           # run on CPU
MODEL_NAME = "YOLOv8 Nano"  # display name for report
DATASET_LABEL = "Driver Distraction & Drowsiness (Synthetic)"


# ─────────────────────────────────────────────
# EVALUATION FUNCTION
# ─────────────────────────────────────────────

def evaluate_model():
    """Load model, run validation, print formatted accuracy report."""

    print("=" * 60)
    print("  Driver Distraction — Model Evaluation (evaluate.py)")
    print("=" * 60)

    # ── Guard: check that best.pt exists ────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"\n  ❌ ERROR: '{MODEL_PATH}' not found!")
        print("     Please run  python train.py  first.")
        print("     Evaluation requires a trained model to exist.")
        sys.exit(1)

    # ── Load the trained model ───────────────────────────────────────
    print(f"\n  Loading model: {MODEL_PATH}")
    try:
        model = YOLO(MODEL_PATH)
        print("  Model loaded successfully.")
    except Exception as e:
        print(f"\n  ❌ Failed to load model: {e}")
        sys.exit(1)

    # ── Run validation ───────────────────────────────────────────────
    print(f"\n  Running validation on dataset: {DATA_YAML}")
    print("  Please wait...\n")

    try:
        results = model.val(
            data    = DATA_YAML,  # points to datasets/valid/images
            device  = DEVICE,     # CPU inference
            verbose = False,      # suppress per-class spam; we format our own
        )
    except Exception as e:
        print(f"\n  ❌ Validation failed: {e}")
        print("     Make sure generate_dataset.py was run and data.yaml paths are correct.")
        sys.exit(1)

    # ── Extract key metrics ──────────────────────────────────────────
    # results.box contains detection-specific metrics
    try:
        map50    = float(results.box.map50)     # mAP @ IoU 0.50
        map5095  = float(results.box.map)       # mAP @ IoU 0.50:0.95 (stricter)
        precision = float(results.box.mp)       # mean precision
        recall    = float(results.box.mr)       # mean recall
    except AttributeError as e:
        print(f"\n  ⚠️  Could not extract all metrics: {e}")
        print("     Partial results may be shown below.")
        map50 = map5095 = precision = recall = 0.0

    # ── Interpret mAP50 ──────────────────────────────────────────────
    if map50 >= 0.90:
        grade = "Excellent ⭐⭐⭐"
    elif map50 >= 0.70:
        grade = "Good ⭐⭐"
    elif map50 >= 0.50:
        grade = "Acceptable ⭐"
    else:
        grade = "Needs more data / epochs"

    # ── Print formatted accuracy report ─────────────────────────────
    print("\n" + "=" * 60)
    print("  📊  ACCURACY REPORT")
    print("=" * 60)
    print(f"  Model         : {MODEL_NAME}")
    print(f"  Weights file  : {os.path.abspath(MODEL_PATH)}")
    print(f"  Dataset       : {DATASET_LABEL}")
    print(f"  Config file   : {DATA_YAML}")
    print("-" * 60)
    print(f"  mAP @ IoU 0.50       : {map50 * 100:.2f}%")
    print(f"  mAP @ IoU 0.50:0.95  : {map5095 * 100:.2f}%")
    print(f"  Mean Precision       : {precision * 100:.2f}%")
    print(f"  Mean Recall          : {recall * 100:.2f}%")
    print("-" * 60)
    print(f"  Grade                : {grade}")
    print("=" * 60)
    print("\n  📝  Note: This model was trained on SYNTHETIC data.")
    print("      For production use, train on the real Roboflow dataset:")
    print("      https://universe.roboflow.com/areeba-fmpau/driver-distraction-detection-jsu2o")
    print("\n  Next step → run: python test.py")
    print("=" * 60)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    evaluate_model()
