# Sign Language to Text/Speech (MVP)

This project is a starter implementation to help convert hand signs into readable text and optional speech output so communication is easier between deaf/mute users and hearing users.

## Goal
Build a real-time pipeline:
1. Capture hand gesture input from camera.
2. Extract hand landmarks.
3. Predict the corresponding sign class (word/letter).
4. Convert prediction to text.
5. Optionally speak text using text-to-speech.

---

## Proposed System Architecture
- **Input**: webcam frames (OpenCV)
- **Hand Tracking**: MediaPipe Hands
- **Feature Extraction**: normalized 2D/3D landmarks
- **Model**: traditional ML classifier (RandomForest/SVM) for MVP, deep learning later
- **Output Layer**:
  - Text stream in terminal/UI
  - Speech using `pyttsx3`

---

## Repository Structure

```text
sign-language-prediction/
├── README.md
├── requirements.txt
└── src/
    ├── train_model.py        # train a baseline classifier from landmark CSV
    ├── realtime_infer.py     # webcam-based inference + optional speech
    └── utils.py              # shared helpers (landmark extraction, normalization)
```

---

## Quick Start

### 1) Create environment and install dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Prepare dataset
Create a CSV with one sample per row:
- `label` column
- then flattened landmark features (e.g., `x0,y0,z0,x1,y1,z1,...`)

Example path expected by training script:
- `data/landmarks.csv`

### 3) Train model
```bash
python src/train_model.py --data data/landmarks.csv --out models/sign_model.joblib
```

### 4) Run real-time inference
```bash
python src/realtime_infer.py --model models/sign_model.joblib --speak
```

Press `q` to quit camera mode.

---

## Next Improvements (Recommended)
1. Expand vocabulary gradually (letters -> common words -> phrases).
2. Add a confidence threshold and "unknown" fallback.
3. Add sentence smoothing (majority vote over recent frames).
4. Build a simple UI (Streamlit/Flask/FastAPI + frontend).
5. Support regional sign languages and custom datasets.
6. Add model versioning and evaluation reports.

---

## Ethical & Product Considerations
- Clarify that signs differ by region/community.
- Avoid overclaiming medical/assistive accuracy.
- Keep users in control (easy correction/edit of predicted text).
- Respect privacy (process locally where possible).

---

## Notes
- This scaffold gives you a functional baseline, not a final production-grade translator.
- Accuracy will depend mostly on dataset quality, vocabulary scope, and signer diversity.
