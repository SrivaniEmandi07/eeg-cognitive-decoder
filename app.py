import os
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# Allow importing modules from src/
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from features import BANDS, extract_bandpower_features
from preprocess import load_and_filter_eeg

st.set_page_config(page_title="EEG Cognitive State Decoder", layout="wide")

CHANNEL_NAMES = [
    "FC5",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "FC6",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP5",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "CP6",
    "Fp1",
    "Fpz",
    "Fp2",
    "AF7",
    "AF3",
    "AFz",
    "AF4",
    "AF8",
    "F7",
    "F5",
    "F3",
    "F1",
    "Fz",
    "F2",
    "F4",
    "F6",
    "F8",
    "FT7",
    "FT8",
    "T7",
    "T8",
    "T9",
    "T10",
    "TP7",
    "TP8",
    "P7",
    "P5",
    "P3",
    "P1",
    "Pz",
    "P2",
    "P4",
    "P6",
    "P8",
    "PO7",
    "PO3",
    "POz",
    "PO4",
    "PO8",
    "O1",
    "Oz",
    "O2",
    "Iz",
]
TASK_LABELS = {
    0: "Task 1 (Imagined Fists)",
    1: "Task 2 (Imagined Feet)",
}


@st.cache_resource
def load_model(path: str = "models/best_eeg_model.joblib"):
  return joblib.load(path)


@st.cache_data
def get_subject_data(subject_id: int):
  X, y, sfreq = load_and_filter_eeg(subject_id=subject_id)
  X_feat = extract_bandpower_features(X, sfreq=sfreq)
  return X, y, X_feat, sfreq


st.title("EEG Cognitive State Decoder")
st.markdown(
    "Real-time spectral feature extraction and cross-subject cognitive task "
    "classification (**61.33% LOSO accuracy** across 10 unseen subjects)."
)

if not os.path.exists("models/best_eeg_model.joblib"):
  st.error("Model file not found. Run `python src/train.py` first.")
  st.stop()

model = load_model()

# --- Sidebar Controls ---
st.sidebar.header("Signal & Trial Controls")
subject_id = st.sidebar.selectbox("Select Subject ID", list(range(1, 11)), index=0)
X, y, X_feat, sfreq = get_subject_data(subject_id)

epoch_idx = st.sidebar.slider("Select 2-Second Epoch", 0, len(y) - 1, 0)
channel_name = st.sidebar.selectbox(
    "Inspect Scalp Electrode", CHANNEL_NAMES, index=8  # Default: C3 (motor cortex)
)
ch_idx = CHANNEL_NAMES.index(channel_name)

# --- Inference on Selected Epoch ---
sample_feat = X_feat[epoch_idx : epoch_idx + 1]
pred = int(model.predict(sample_feat)[0])
probs = model.predict_proba(sample_feat)[0]
actual = int(y[epoch_idx])

col1, col2, col3 = st.columns(3)
col1.metric("Predicted State", TASK_LABELS[pred])
col2.metric("Ground Truth", TASK_LABELS[actual])
col3.metric("Model Confidence", f"{probs[pred] * 100:.1f}%")

if pred == actual:
  st.success("Correctly decoded cognitive state from unseen 2-second EEG window.")
else:
  st.warning(
      "Misclassified trial — cross-subject scalp variability can blur motor rhythms."
  )

st.divider()

# --- Visualizations ---
left_col, right_col = st.columns(2)

with left_col:
  st.subheader(f"Filtered EEG Signal — Channel {channel_name}")
  times = np.linspace(0, 2.0, X.shape[-1])
  signal_uv = X[epoch_idx, ch_idx, :] * 1e6  # Convert Volts to microvolts

  fig1, ax1 = plt.subplots(figsize=(6, 3.2))
  ax1.plot(times, signal_uv, color="#1f77b4", linewidth=1.2)
  ax1.set_xlabel("Time (seconds)")
  ax1.set_ylabel("Amplitude (µV)")
  ax1.set_title(f"0.5–45 Hz Bandpass + 50 Hz Notch (Epoch #{epoch_idx})")
  ax1.grid(alpha=0.3)
  st.pyplot(fig1)

with right_col:
  st.subheader(f"Relative Bandpower — Channel {channel_name}")
  # Features are stored as [delta(64), theta(64), alpha(64), beta(64), gamma(64)]
  band_names = [b.capitalize() for b in BANDS.keys()]
  ch_powers = [
      sample_feat[0, b_idx * 64 + ch_idx] * 100 for b_idx in range(len(BANDS))
  ]

  fig2, ax2 = plt.subplots(figsize=(6, 3.2))
  bars = ax2.bar(
      band_names,
      ch_powers,
      color=["#4e79a7", "#59a14f", "#f28e2b", "#e15759", "#b07aa1"],
  )
  ax2.set_ylabel("Relative Power (%)")
  ax2.set_ylim(0, max(ch_powers) * 1.25)
  ax2.set_title("Welch PSD Energy Distribution")
  for bar, val in zip(bars, ch_powers):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        val + 1,
        f"{val:.1f}%",
        ha="center",
        fontsize=9,
    )
  st.pyplot(fig2)