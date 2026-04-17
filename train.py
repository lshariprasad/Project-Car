"""
train.py
---------
YOLOv8 training script for the Driver Distraction & Drowsiness Monitoring System.

What this script does:
  1. Loads the YOLOv8 nano model (yolov8n.pt) — smallest and fastest, great for CPU.
  2. Trains it on our synthetic dataset defined in data.yaml.
  3. After training, copies the best model weights (best.pt) to the project root.

Settings are tuned for CPU training (MacBook M1 / Windows / Linux):
  - Small image size (128px) for speed
  - Low batch size (4) to avoid memory issues
  - 10 epochs — enough for a demo, increase for real accuracy
"""

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────

import os
import shutil
from ultralytics import YOLO  # YOLOv8 library by Ultralytics

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# Path to the dataset configuration file
DATA_YAML   = "data.yaml"

# YOLOv8 nano — lightest model, best for CPU
MODEL_NAME  = "yolov8n.pt"

# Training hyperparameters
EPOCHS      = 10     # number of full passes through the dataset
IMG_SIZE    = 128    # input image resolution (128×128 px, fast on CPU)
BATCH_SIZE  = 4      # number of images per gradient update
DEVICE      = "cpu"  # force CPU — change to 0 for GPU if available

# Output directory for training runs (YOLO auto-creates sub-folders here)
PROJECT_DIR = "runs"
RUN_NAME    = "driver_distraction"

# Where to copy the best weights after training
BEST_PT_DEST = "best.pt"


# ─────────────────────────────────────────────
# TRAINING FUNCTION
# ─────────────────────────────────────────────

def train_model():
    """Load YOLOv8, train it, then copy best.pt to the project root."""

    print("=" * 60)
    print("  Driver Distraction — YOLOv8 Training")
    print("=" * 60)
    print(f"  Model      : {MODEL_NAME}")
    print(f"  Dataset    : {DATA_YAML}")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Image size : {IMG_SIZE}×{IMG_SIZE}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"  Device     : {DEVICE}")
    print("=" * 60)

    # ── Step 1: Load the pre-trained YOLOv8 nano model ──────────────
    # yolov8n.pt is downloaded automatically on first run (~6 MB).
    print("\n[1/3] Loading YOLOv8 nano model...")
    model = YOLO(MODEL_NAME)
    print("      Model loaded successfully.")

    # ── Step 2: Train ───────────────────────────────────────────────
    print(f"\n[2/3] Starting training for {EPOCHS} epochs on CPU...")
    print("      This may take a few minutes. Please wait...\n")

    results = model.train(
        data       = DATA_YAML,     # dataset config
        epochs     = EPOCHS,        # number of training epochs
        imgsz      = IMG_SIZE,      # resize all images to this square size
        batch      = BATCH_SIZE,    # batch size per step
        device     = DEVICE,        # 'cpu' or GPU index
        name       = RUN_NAME,      # subfolder name inside project/
        project    = PROJECT_DIR,   # parent folder for all runs
        exist_ok   = True,          # overwrite existing run folder
        verbose    = True,          # print per-epoch metrics
    )

    print("\n      Training finished.")

    # ── Step 3: Copy best.pt to the project root ────────────────────
    print("\n[3/3] Copying best.pt to project root...")

    # YOLO saves best.pt here after training
    best_src = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "best.pt")

    if os.path.exists(best_src):
        shutil.copy(best_src, BEST_PT_DEST)
        print(f"      ✅ Training complete. best.pt saved to: {os.path.abspath(BEST_PT_DEST)}")
    else:
        # Sometimes the folder name gets a suffix like driver_distraction2
        # Search for it dynamically
        runs_dir = os.path.join(PROJECT_DIR)
        found = False
        if os.path.exists(runs_dir):
            for folder in sorted(os.listdir(runs_dir)):
                candidate = os.path.join(runs_dir, folder, "weights", "best.pt")
                if os.path.exists(candidate):
                    shutil.copy(candidate, BEST_PT_DEST)
                    print(f"      ✅ Training complete. best.pt copied from: {candidate}")
                    found = True
                    break
        if not found:
            print("      ⚠️  Could not find best.pt automatically.")
            print(f"         Please copy it manually from: {best_src}")

    print("\n  Next step → run: python evaluate.py")
    print("=" * 60)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    train_model()
