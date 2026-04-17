"""
generate_dataset.py
--------------------
Synthetic dataset generator for Driver Distraction & Drowsiness Monitoring System.
Creates dummy images (solid color blocks with class name text) and YOLO-format
annotation files for all 12 classes. No internet connection required.

Classes:
  0: c0 - Safe Driving
  1: c1 - Texting
  2: c2 - Talking on the phone
  3: c3 - Operating the Radio
  4: c4 - Drinking
  5: c5 - Reaching Behind
  6: c6 - Hair and Makeup
  7: c7 - Talking to Passenger
  8: d0 - Eyes Closed
  9: d1 - Yawning
 10: d2 - Nodding Off
 11: d3 - Eyes Open
"""

import os
import cv2
import numpy as np

# ─────────────────────────────────────────────
# CLASS DEFINITIONS
# ─────────────────────────────────────────────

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

NUM_CLASSES = len(CLASS_NAMES)  # 12

# Image dimensions for synthetic images
IMG_WIDTH = 128
IMG_HEIGHT = 128

# Bounding box: centered, covering 60% of image (YOLO format: cx, cy, w, h normalized)
BBOX_CX = 0.5
BBOX_CY = 0.5
BBOX_W  = 0.6
BBOX_H  = 0.6

# Split sizes
NUM_TRAIN = 80   # training images
NUM_VAL   = 20   # validation images
NUM_TEST  = 20   # test images

# ─────────────────────────────────────────────
# HELPER: generate a distinct BGR color per class
# ─────────────────────────────────────────────

def class_color(class_id: int, num_classes: int = NUM_CLASSES):
    """Return a unique solid BGR color for a given class index."""
    # Evenly spread hues across the HSV color wheel
    hue = int((class_id / num_classes) * 179)  # OpenCV hue range: 0-179
    hsv_pixel = np.uint8([[[hue, 200, 200]]])   # full saturation & value
    bgr_pixel = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)
    b, g, r = int(bgr_pixel[0][0][0]), int(bgr_pixel[0][0][1]), int(bgr_pixel[0][0][2])
    return (b, g, r)


# ─────────────────────────────────────────────
# HELPER: create one synthetic image + label
# ─────────────────────────────────────────────

def create_sample(class_id: int, img_path: str, lbl_path: str):
    """
    Create a single dummy image filled with the class color,
    with the class name drawn as text, and write the YOLO label file.

    Args:
        class_id  : integer class index (0–11)
        img_path  : full path to save the .jpg image
        lbl_path  : full path to save the .txt YOLO label
    """
    color = class_color(class_id)

    # Create a solid-color image
    img = np.full((IMG_HEIGHT, IMG_WIDTH, 3), color, dtype=np.uint8)

    # Draw a white bounding-box rectangle so it looks annotated
    x1 = int((BBOX_CX - BBOX_W / 2) * IMG_WIDTH)
    y1 = int((BBOX_CY - BBOX_H / 2) * IMG_HEIGHT)
    x2 = int((BBOX_CX + BBOX_W / 2) * IMG_WIDTH)
    y2 = int((BBOX_CY + BBOX_H / 2) * IMG_HEIGHT)
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 2)

    # Draw class name text (split into two lines if long)
    label = CLASS_NAMES[class_id]
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.3
    thickness  = 1
    text_color = (255, 255, 255)

    # First line: short ID (e.g. "c1")
    short_id = label.split(" - ")[0]
    cv2.putText(img, short_id, (x1 + 3, y1 + 14),
                font, font_scale, text_color, thickness, cv2.LINE_AA)

    # Second line: description (e.g. "Texting")
    description = label.split(" - ")[1] if " - " in label else label
    cv2.putText(img, description, (x1 + 3, y1 + 28),
                font, font_scale, text_color, thickness, cv2.LINE_AA)

    # Save the image as JPEG
    cv2.imwrite(img_path, img)

    # Write YOLO-format label: <class_id> <cx> <cy> <w> <h>
    with open(lbl_path, "w") as f:
        f.write(f"{class_id} {BBOX_CX} {BBOX_CY} {BBOX_W} {BBOX_H}\n")


# ─────────────────────────────────────────────
# HELPER: generate images for one split
# ─────────────────────────────────────────────

def generate_split(split_name: str, num_images: int):
    """
    Generate `num_images` synthetic images for the given split
    (train / valid / test), cycling through all 12 classes.

    Args:
        split_name  : 'train', 'valid', or 'test'
        num_images  : how many images to produce
    """
    img_dir = os.path.join("datasets", split_name, "images")
    lbl_dir = os.path.join("datasets", split_name, "labels")

    # Create directories if they don't exist
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    print(f"\n[{split_name.upper()}] Generating {num_images} images → {img_dir}")

    for i in range(num_images):
        class_id = i % NUM_CLASSES  # cycle through classes 0–11

        # Filename: e.g. "train_0042_c3.jpg"
        short_label = CLASS_NAMES[class_id].split(" - ")[0]  # "c3"
        filename    = f"{split_name}_{i:04d}_{short_label}"
        img_path    = os.path.join(img_dir, filename + ".jpg")
        lbl_path    = os.path.join(lbl_dir, filename + ".txt")

        create_sample(class_id, img_path, lbl_path)
        print(f"  Saved [{i+1:3d}/{num_images}] {filename}.jpg  →  class {class_id}: {CLASS_NAMES[class_id]}")

    print(f"  ✔ {split_name} split complete.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Driver Distraction — Synthetic Dataset Generator")
    print("=" * 60)
    print(f"  Classes : {NUM_CLASSES}")
    print(f"  Train   : {NUM_TRAIN} images")
    print(f"  Val     : {NUM_VAL}   images")
    print(f"  Test    : {NUM_TEST}  images")
    print(f"  Img size: {IMG_WIDTH}×{IMG_HEIGHT} px")
    print("=" * 60)

    # Generate all three splits
    generate_split("train", NUM_TRAIN)
    generate_split("valid", NUM_VAL)
    generate_split("test",  NUM_TEST)

    print("\n" + "=" * 60)
    print("  ✅ Dataset generation complete!")
    print("  Folder structure created:")
    print("    datasets/train/images/  &  datasets/train/labels/")
    print("    datasets/valid/images/  &  datasets/valid/labels/")
    print("    datasets/test/images/   &  datasets/test/labels/")
    print("\n  Next step → run: python train.py")
    print("=" * 60)
