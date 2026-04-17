# 🚗 Driver Distraction & Drowsiness Monitoring System

> Real-time detection of driver distraction and drowsiness using YOLOv8 — deployed via FastAPI.


---

## 1. Problem Statement

Road accidents caused by distracted or drowsy drivers are among the leading causes of traffic fatalities worldwide. According to road-safety research, driver inattention is a contributing factor in nearly 25–30% of all vehicle crashes.

Common distraction behaviors include:
- Texting or using a phone while driving
- Eating, drinking, or grooming
- Talking to passengers or reaching behind
- Drowsiness symptoms: yawning, nodding off, or eyes closing

This project builds an automated **Driver Distraction & Drowsiness Monitoring System** using a lightweight deep-learning object detector (YOLOv8) that can run in real-time — even on CPU — to identify dangerous driver behavior before an accident occurs.

---

## 2. Dataset Description

The dataset contains **12 classes** covering both distraction and drowsiness scenarios:

| ID  | Class Name              | Description                                      |
|-----|-------------------------|--------------------------------------------------|
| c0  | Safe Driving            | Driver is attentive, both hands on wheel         |
| c1  | Texting                 | Driver is typing on a phone                      |
| c2  | Talking on the Phone    | Phone held to ear while driving                  |
| c3  | Operating the Radio     | Driver reaching to adjust radio controls         |
| c4  | Drinking                | Drinking from a cup/bottle while driving         |
| c5  | Reaching Behind         | Driver turned around, reaching to back seat      |
| c6  | Hair and Makeup         | Driver applying makeup or fixing hair            |
| c7  | Talking to Passenger    | Driver turned to look at / talk to passenger     |
| d0  | Eyes Closed             | Driver's eyes fully closed (acute drowsiness)    |
| d1  | Yawning                 | Driver yawning (early drowsiness sign)           |
| d2  | Nodding Off             | Driver's head drooping forward                   |
| d3  | Eyes Open               | Normal — driver's eyes are open and alert        |

**Source:** [Roboflow Universe — Driver Distraction Detection](https://universe.roboflow.com/areeba-fmpau/driver-distraction-detection-jsu2o/dataset/3)  
License: CC BY 4.0

> **For this demo**, a synthetic dataset generator (`generate_dataset.py`) creates offline training data so the system works 100% without internet or downloading.

---

## 3. Project Architecture

```
Input Image (camera frame / uploaded file)
        │
        ▼
┌─────────────────────┐
│   Image Preprocessing│  ← resize to 128×128, normalize
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  YOLOv8 Nano Model  │  ← CNN-based single-stage detector
│  (best.pt weights)  │     runs on CPU in real-time
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Bounding Box +     │  ← class ID, confidence score,
│  Class Prediction   │     box coordinates (x, y, w, h)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  FastAPI REST API   │  ← POST /predict → JSON response
│  (app.py)           │
└────────┬────────────┘
         │
         ▼
   JSON Output:
   {
     "predicted_class": "c1 - Texting",
     "confidence": "87.34%",
     "status": "success"
   }
```

---

## 4. Algorithms Used & Comparison Table

| Algorithm              | Type                  | Speed      | Accuracy | Real-time |
|------------------------|-----------------------|------------|----------|-----------|
| **YOLOv8 (OURS)**      | CNN-based detector    | Very Fast  | ⭐⭐⭐⭐⭐  | ✅ Yes    |
| Vision Transformer     | Attention-based       | Slow       | ⭐⭐⭐⭐   | ❌ No     |
| Swin Transformer       | Hierarchical attn.    | Slow       | ⭐⭐⭐⭐   | ❌ No     |
| MediaPipe              | Landmark detection    | Fast       | ⭐⭐⭐     | ✅ Yes    |
| OpenPose               | Pose estimation       | Slow       | ⭐⭐⭐     | ❌ No     |

---

## 5. Why YOLOv8 Wins

- **Speed:** YOLOv8 nano runs at 30+ FPS on CPU — essential for in-vehicle real-time alerts.
- **Accuracy:** State-of-the-art single-stage detection with multi-scale feature extraction.
- **All 12 Classes:** Unlike MediaPipe (face/hand landmarks only), YOLOv8 detects full-body distraction behaviors.
- **Ease of Deployment:** Single `.pt` file, one-line inference, REST API ready via FastAPI.
- **CPU Friendly:** The nano variant is specifically optimized for edge deployment without GPU.
- **No Manual Feature Engineering:** Transformers need pretraining on massive datasets; YOLOv8 fine-tunes efficiently on small custom datasets.

---

## 6. Installation Steps

### Prerequisites
- Python 3.9+ installed
- pip package manager

### Step-by-step setup

```bash
# 1. Clone or download this project
cd driver_distraction

# 2. (Optional but recommended) Create a virtual environment
python -m venv venv

# On Mac/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate

# 3. Install all dependencies
pip install -r requirements.txt
```

> **Note on PyTorch:** If `pip install -r requirements.txt` fails for torch/torchvision on your system, install PyTorch manually first from https://pytorch.org/get-started/locally/ (select CPU version).

---

## 7. How to Run

Run the steps **in order**:

### Step 1 — Generate Synthetic Dataset
```bash
python generate_dataset.py
```
Creates 120 dummy images (80 train, 20 val, 20 test) with YOLO annotations across all 12 classes. No internet required.

### Step 2 — Train the Model
```bash
python train.py
```
Trains YOLOv8 nano for 10 epochs on the synthetic dataset. Saves `best.pt` to the project root. Takes ~2–5 minutes on CPU.

### Step 3 — Evaluate Accuracy
```bash
python evaluate.py
```
Runs validation and prints an accuracy report with mAP@50, precision, and recall.

### Step 4 — Test on Images
```bash
python test.py
```
Runs prediction on all test images. Saves annotated output images to the `outputs/` folder.

### Step 5 — Start the API Server
```bash
uvicorn app:app --reload
```
Starts the FastAPI server on `http://127.0.0.1:8000`.

### Step 6 — Open Swagger UI
```
http://127.0.0.1:8000/docs
```
Interactive API documentation — test the `/predict` endpoint directly in your browser.

---

## 8. API Usage

### Using curl (command line)

```bash
# Health check
curl http://127.0.0.1:8000/health

# List all classes
curl http://127.0.0.1:8000/classes

# Predict from an image file
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@datasets/test/images/test_0001_c1.jpg"
```

### Expected JSON response from /predict

```json
{
  "filename": "test_0001_c1.jpg",
  "predicted_class": "c1 - Texting",
  "confidence": "87.34%",
  "status": "success"
}
```

### Using Swagger UI

1. Open `http://127.0.0.1:8000/docs` in your browser.
2. Click on **POST /predict** → **Try it out**.
3. Click **Choose File** and select any image from `datasets/test/images/`.
4. Click **Execute** to see the prediction result.

---

## 9. Accuracy Explanation

**mAP@50 (Mean Average Precision at IoU 0.50)** is the standard metric for object detection models.

- **IoU (Intersection over Union):** Measures how much the predicted bounding box overlaps with the ground truth box. IoU = 0.50 means at least 50% overlap counts as a correct detection.
- **Precision:** Of all detections the model made, what fraction were correct?
- **Recall:** Of all actual objects in the images, what fraction did the model detect?
- **mAP:** The average precision across all 12 classes, at IoU ≥ 0.50 threshold.

| mAP@50 Range | Interpretation            |
|-------------|---------------------------|
| 0.90–1.00   | Excellent — production ready |
| 0.70–0.89   | Good — real-world usable   |
| 0.50–0.69   | Acceptable — needs more data |
| < 0.50      | Needs improvement          |

> **Note:** With synthetic/dummy data, mAP will be low. For production accuracy, train on the full [Roboflow dataset](https://universe.roboflow.com/areeba-fmpau/driver-distraction-detection-jsu2o).

---

## 10. Expected Output

After each step, you should see:

| Step | Expected Output |
|------|----------------|
| `generate_dataset.py` | 120 `.jpg` images + `.txt` label files in `datasets/` |
| `train.py` | `best.pt` copied to project root; YOLO training logs |
| `evaluate.py` | Accuracy report with mAP@50, precision, recall |
| `test.py` | Annotated prediction images in `outputs/` folder; table with class + confidence per image |
| `uvicorn app:app --reload` | Server starts at `http://127.0.0.1:8000` |
| `/docs` (Swagger) | Interactive API with 3 endpoints: /predict, /health, /classes |

---

## 11. Final Conclusion

**YOLOv8 is the optimal algorithm for real-time driver distraction monitoring** at the edge (in-vehicle computing, dashcams, smartphones).

Key advantages over alternatives:
- **30+ FPS on CPU** — no GPU required in the vehicle
- **Single-stage detection** — no separate region proposal step
- **12 simultaneous classes** — one model covers all distraction & drowsiness scenarios
- **Portable deployment** — single `.pt` file, FastAPI REST API, integrates anywhere
- **Proven architecture** — YOLOv8 is actively maintained by Ultralytics with strong community support

For real-world deployment: train on the full labeled Roboflow dataset, increase epochs to 100+, and integrate the `/predict` endpoint with a dashcam video stream for continuous monitoring.

---

*Built with ❤️ using [YOLOv8](https://github.com/ultralytics/ultralytics) + [FastAPI](https://fastapi.tiangolo.com/)*
#   P r o j e c t - C a r 
 
 
