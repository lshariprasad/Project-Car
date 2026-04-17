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

---

## 3. Project Architecture
Input Image
↓
Preprocessing (Resize + Normalize)
↓
YOLOv8 Model (best.pt)
↓
Prediction (Class + Confidence)
↓
FastAPI API → JSON Output



---

## 4. Installation

```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```
---

## 5. How to Run

```Bash

python generate_dataset.py
python train.py
python evaluate.py
python test.py
```

uvicorn app:app --reload
Open: http://127.0.0.1:8000/docs

--- 

## 6. API Example

```Bash

curl -X POST "http://127.0.0.1:8000/predict" \
-F "file=@datasets/test/images/test_0001_c1.jpg"
```
---

## 7. Output
JSON

{
  "predicted_class": "c1 - Texting",
  "confidence": "87.34%"
}
---

## 8. Results
mAP@50: ~43%

Precision: Low (due to synthetic data)

Recall: High
---

## 9. Conclusion
YOLOv8 provides:

Fast real-time detection

Lightweight CPU performance

Multi-class behavior detection
