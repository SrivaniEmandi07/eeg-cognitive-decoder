# NeuroDecode: Cross-Subject EEG Cognitive State Decoder

Live Demo: https://neurodecode-eeg.streamlit.app

A machine learning pipeline and interactive dashboard for decoding motor imagery tasks (imagined fists vs. imagined feet) from 64-channel EEG signals. Trained and evaluated on the PhysioNet EEG Motor Movement/Imagery Dataset using Leave-One-Subject-Out (LOSO) cross-validation.

## Overview
Built while preparing for NeuroHack 2027 (IIT Madras), NeuroDecode explores real-world neural signal processing rather than clean benchmark datasets. Conventional Brain-Computer Interfaces (BCIs) require lengthy per-user calibration sessions because brainwave patterns shift across individuals—this project prototypes a calibration-free pipeline that decodes motor imagery states on completely unseen subjects from 64-channel EEG signals.

EEG signals vary noticeably across individuals due to differences in skull conductivity, head geometry, and sensor placement. Instead of splitting trials randomly across the same subjects—which leaks subject-specific patterns into the test set—this project evaluates every model on completely unseen subjects using 10-subject LOSO cross-validation.

The pipeline processes 2-second motor imagery windows (160 Hz) through:
1. **Preprocessing (`src/preprocess.py`):** Standardizes 64-channel 10-05 electrode names, applies a 50 Hz notch filter to remove powerline noise, and uses a 0.5–45 Hz bandpass filter.
2. **Feature Extraction (`src/features.py`):** Computes Welch's Power Spectral Density (PSD) and extracts relative bandpower across Delta, Theta, Alpha, Beta, and Gamma bands (5 bands × 64 channels = 320 features per epoch).
3. **Classification (`src/train.py`):** Benchmarks spatial filtering (CSP) against spectral features using XGBoost, SVM, and LDA.
4. **Visualization (`app.py`):** Streamlit dashboard displaying interactive Plotly waveforms, per-channel spectral power distributions, 2D 64-channel scalp topomaps, and live inference on uploaded `.edf` files.

## 10-Subject LOSO Results

| Model | Features | LOSO Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| **XGBoost** | 320 Welch PSD relative bandpower features | **61.33% ± 5.81%** | **0.6269** |
| RBF SVM (Hybrid) | 6 CSP components + 320 Welch PSD features | 57.00% ± 7.95% | 0.5520 |
| LDA (Baseline) | 6 Ledoit-Wolf regularized CSP components | 48.33% ± 5.00% | 0.4109 |

Common Spatial Patterns (CSP) struggled to generalize across unseen subjects because spatial covariance matrices shift between individuals. Normalizing power across frequency bands gave XGBoost better cross-subject stability.

## Filter & Feature Ablation Study (`experiments.py`)

To test whether restricting signals strictly to the sensorimotor Mu/Beta band (`8–30 Hz`) improves cross-subject generalization, both spatial filtering (`CSP + LDA`) and spectral gradient boosting (`XGBoost`) were evaluated across the same 10-subject LOSO splits:

| Pipeline | Passband | LOSO Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: |
| **XGBoost (320 features)** | **0.5–45 Hz** | **62.33% ± 3.35%** | **0.6113** |
| XGBoost (128 Mu/Beta features) | 8–30 Hz | 56.33% ± 11.59% | 0.5459 |
| CSP + LDA (6 components) | 8–30 Hz | 54.00% ± 4.90% | 0.4690 |
| CSP + LDA (6 components) | 0.5–45 Hz | 48.33% ± 5.00% | 0.3817 |

* **Why 8–30 Hz helped CSP:** Removing slow Delta drift (`0.5–8 Hz`) prevented large-amplitude low-frequency artifacts from distorting CSP covariance matrices (+5.67% gain).
* **Why 0.5–45 Hz helped XGBoost:** Full-spectrum relative bandpower preserved cross-band normalization context across Delta, Theta, and Gamma bands, keeping inter-subject variance tight (`±3.35%`).

![XGBoost Feature Importance Topomap](assets/feature_importance_topomap.png)

## Project Structure

```text
eeg-cognitive-decoder/
├── .streamlit/
│   └── config.toml               # Dark theme settings
├── assets/
│   └── feature_importance_topomap.png
├── models/
│   └── best_eeg_model.joblib     # Trained XGBoost model
├── src/
│   ├── preprocess.py             # EEGBCI loading, notch & bandpass filtering
│   ├── features.py               # Welch PSD relative bandpower extraction
│   └── train.py                  # 10-subject LOSO evaluation & model saving
├── api.py                        # FastAPI REST inference service (/health, /predict)
├── app.py                        # Streamlit + Plotly + MNE topomap dashboard
├── experiments.py                # Filter ablation & feature importance study
└── requirements.txt              # Python dependencies
```

## Local Setup

Clone the repository and install dependencies inside a virtual environment:

```bash
git clone https://github.com/SrivaniEmandi07/eeg-cognitive-decoder.git
cd eeg-cognitive-decoder
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Run the 10-subject LOSO benchmark and retrain the saved model:

```bash
python src/train.py
```

Start the dashboard locally:

```bash
streamlit run app.py
```

Start the FastAPI inference server locally:

```bash
uvicorn api:app --reload
