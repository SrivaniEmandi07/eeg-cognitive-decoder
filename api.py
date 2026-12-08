import os
import sys
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from features import extract_bandpower_features

app = FastAPI(
    title="NeuroDecode EEG Inference API",
    description="REST API serving cross-subject motor imagery classification from 64-channel EEG epochs.",
    version="1.0.0",
)

MODEL_PATH = "models/best_eeg_model.joblib"
TASK_LABELS = {0: "Imagined Fists", 1: "Imagined Feet"}
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


class EEGEpochRequest(BaseModel):
    # Expects a 2D array shaped (64 channels, N time samples) at 160 Hz
    eeg_epoch: list[list[float]] = Field(
        ..., description="64-channel filtered EEG window shaped [64, samples]"
    )
    sfreq: float = Field(default=160.0, description="Sampling frequency in Hz")


class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict_cognitive_state(payload: EEGEpochRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact not found on server.")

    epoch_arr = np.asarray(payload.eeg_epoch, dtype=np.float64)
    if epoch_arr.ndim != 2 or epoch_arr.shape[0] != 64:
        raise HTTPException(
            status_code=400,
            detail=f"Expected input shape (64, samples), got {epoch_arr.shape}",
        )

    # Reshape single epoch to (1, 64, samples) for Welch PSD feature extraction
    features = extract_bandpower_features(epoch_arr[np.newaxis, :, :], sfreq=payload.sfreq)
    pred = int(model.predict(features)[0])
    probs = model.predict_proba(features)[0]

    return PredictionResponse(
        predicted_class=pred,
        predicted_label=TASK_LABELS[pred],
        confidence=round(float(probs[pred]), 4),
        probabilities={
            "Imagined Fists": round(float(probs[0]), 4),
            "Imagined Feet": round(float(probs[1]), 4),
        },
    )