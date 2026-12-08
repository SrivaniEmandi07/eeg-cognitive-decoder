import os
import sys
import tempfile
import joblib
import matplotlib.pyplot as plt
import mne
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Add src/ to Python's module search path so app.py can import preprocess and features
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from features import BANDS, extract_bandpower_features
from preprocess import load_and_filter_eeg

st.set_page_config(
    page_title="NeuroDecode | EEG Cognitive State Analyzer",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B0F19;
        background-image:
            radial-gradient(circle at 50% 0%, rgba(0, 245, 212, 0.07) 0%, transparent 55%),
            radial-gradient(rgba(148, 163, 184, 0.16) 1px, transparent 1px);
        background-size: 100% 100%, 24px 24px;
    }
    .neuro-header {
        background: linear-gradient(90deg, rgba(0, 245, 212, 0.08), rgba(59, 130, 246, 0.05));
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1.2rem;
    }
    .neuro-title {
        font-size: 1.75rem;
        font-weight: 600;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.4px;
    }
    .neuro-sub {
        color: #94A3B8;
        font-size: 0.9rem;
        margin-top: 0.35rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(19, 26, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CHANNEL_NAMES = [
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FT8", "T7", "T8", "T9", "T10", "TP7", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz",
]

TASK_LABELS = {
    0: "Task 1 · Imagined Fists",
    1: "Task 2 · Imagined Feet",
}


# Cache the trained model in memory so widget interactions do not reload it from disk
@st.cache_resource
def load_model(path: str = "models/best_eeg_model.joblib"):
    return joblib.load(path)


# Attach 3D standard 10-05 scalp coordinates so MNE knows where to place each sensor on the topomap
@st.cache_resource
def get_mne_info(sfreq: float = 160.0):
    info = mne.create_info(ch_names=CHANNEL_NAMES, sfreq=sfreq, ch_types="eeg")
    montage = mne.channels.make_standard_montage("standard_1005")
    info.set_montage(montage)
    return info


@st.cache_data
def get_subject_data(subject_id: int):
    X, y, sfreq = load_and_filter_eeg(subject_id=subject_id)
    X_feat = extract_bandpower_features(X, sfreq=sfreq)
    return X, y, X_feat, sfreq


def process_uploaded_edf(uploaded_file):
    # MNE requires a file path on disk rather than an in-memory byte stream
    with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
        mne.datasets.eegbci.standardize(raw)
        raw.notch_filter(freqs=50.0, verbose=False)
        raw.filter(l_freq=0.5, h_freq=45.0, verbose=False)

        events, _ = mne.events_from_annotations(raw, verbose=False)
        event_id = {"Task_1": 2, "Task_2": 3}
        epochs = mne.Epochs(
            raw,
            events,
            event_id,
            tmin=0.0,
            tmax=2.0,
            baseline=None,
            preload=True,
            verbose=False,
        )
        X = epochs.get_data()
        # Shift MNE event IDs (2 and 3) to binary class labels (0 and 1) expected by XGBoost
        y = epochs.events[:, -1] - 2
        sfreq = epochs.info["sfreq"]
        X_feat = extract_bandpower_features(X, sfreq=sfreq)
        return X, y, X_feat, sfreq
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


st.markdown(
    """
    <div class="neuro-header">
        <div class="neuro-title">NeuroDecode · 64-Channel EEG Cognitive State Analyzer</div>
        <div class="neuro-sub">
            50 Hz Notch + 0.5–45 Hz Bandpass Filtering &nbsp;|&nbsp; Welch PSD Spectral Decomposition &nbsp;|&nbsp; XGBoost (61.33% 10-Subject LOSO)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.path.exists("models/best_eeg_model.joblib"):
    st.error("Model artifact missing. Run `python src/train.py` first.")
    st.stop()

model = load_model()

st.sidebar.header("Signal & Trial Controls")
data_source = st.sidebar.radio(
    "Input Source", ["PhysioNet Benchmark Subjects", "Upload Custom .EDF File"]
)

if data_source == "PhysioNet Benchmark Subjects":
    subject_id = st.sidebar.selectbox(
        "Select Unseen Subject ID", list(range(1, 11)), index=0
    )
    X, y, X_feat, sfreq = get_subject_data(subject_id)
else:
    uploaded = st.sidebar.file_uploader(
        "Upload 64-Channel PhysioNet .edf", type=["edf"]
    )
    if uploaded is None:
        st.info(
            "Upload a `.edf` motor-imagery recording in the sidebar, or switch back to **PhysioNet Benchmark Subjects**."
        )
        st.stop()
    X, y, X_feat, sfreq = process_uploaded_edf(uploaded)

epoch_idx = st.sidebar.slider("2-Second Epoch Window", 0, len(y) - 1, 0)
channel_name = st.sidebar.selectbox(
    "Inspect Scalp Electrode", CHANNEL_NAMES, index=8  # Index 8 corresponds to C3 (left motor cortex)
)
band_choice = st.sidebar.selectbox(
    "Topomap Frequency Band",
    ["Delta", "Theta", "Alpha", "Beta", "Gamma"],
    index=2,  # Index 2 corresponds to Alpha (8-13 Hz mu rhythm)
)

ch_idx = CHANNEL_NAMES.index(channel_name)
band_idx = ["Delta", "Theta", "Alpha", "Beta", "Gamma"].index(band_choice)

sample_feat = X_feat[epoch_idx : epoch_idx + 1]
pred = int(model.predict(sample_feat)[0])
probs = model.predict_proba(sample_feat)[0]
actual = int(y[epoch_idx])

col1, col2, col3 = st.columns([1.4, 1.4, 1])
col1.metric(
    "Decoded State",
    TASK_LABELS[pred],
    delta="Match" if pred == actual else "-Mismatch",
)
col2.metric("Ground Truth", TASK_LABELS[actual])
col3.metric("Confidence", f"{probs[pred] * 100:.1f}%")

st.markdown("---")

left_col, right_col = st.columns([1.3, 1])

with left_col:
    st.subheader(f"Filtered EEG Trace · Electrode {channel_name}")
    times = np.linspace(0, 2.0, X.shape[-1])
    # MNE stores raw EEG amplitudes in Volts; multiply by 1e6 to display in microvolts (µV)
    signal_uv = X[epoch_idx, ch_idx, :] * 1e6

    fig_wave = go.Figure()
    fig_wave.add_trace(
        go.Scatter(
            x=times,
            y=signal_uv,
            mode="lines",
            line=dict(color="#00F5D4", width=2),
            fill="tozeroy",
            fillcolor="rgba(0, 245, 212, 0.08)",
            hovertemplate="Time: %{x:.3f}s<br>Amplitude: %{y:.2f} µV<extra></extra>",
        )
    )
    fig_wave.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19, 26, 42, 0.6)",
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(title="Time (seconds)", gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title="Amplitude (µV)", gridcolor="rgba(148,163,184,0.12)"),
    )
    st.plotly_chart(fig_wave, width="stretch")

with right_col:
    st.subheader(f"Spectral Power · Electrode {channel_name}")
    band_names = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
    # Features are stacked sequentially as 5 bands x 64 channels (320 total features per epoch)
    ch_powers = [sample_feat[0, b * 64 + ch_idx] * 100 for b in range(5)]
    colors = ["#3B82F6", "#8B5CF6", "#00F5D4", "#F59E0B", "#EC4899"]

    fig_bar = go.Figure(
        go.Bar(
            x=band_names,
            y=ch_powers,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in ch_powers],
            textposition="outside",
            hovertemplate="%{x} Band: %{y:.2f}%<extra></extra>",
        )
    )
    fig_bar.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19, 26, 42, 0.6)",
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        yaxis=dict(
            title="Relative Power (%)",
            range=[0, max(ch_powers) * 1.25],
            gridcolor="rgba(148,163,184,0.12)",
        ),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
    )
    st.plotly_chart(fig_bar, width="stretch")

topo_col, prob_col = st.columns([1, 1.3])

with topo_col:
    st.subheader(f"64-Channel Scalp Topomap · {band_choice} Band")
    # Slice the 64 channel values belonging to the selected frequency band
    band_all_channels = sample_feat[0, band_idx * 64 : (band_idx + 1) * 64] * 100
    info = get_mne_info(sfreq)

    fig_topo, ax_topo = plt.subplots(figsize=(4.2, 3.6))
    fig_topo.patch.set_alpha(0.0)
    im, _ = mne.viz.plot_topomap(
        band_all_channels,
        info,
        axes=ax_topo,
        show=False,
        cmap="plasma",
        contours=4,
    )
    cbar = plt.colorbar(im, ax=ax_topo, fraction=0.046, pad=0.04)
    cbar.set_label("Relative Power (%)", color="#E2E8F0")
    cbar.ax.yaxis.set_tick_params(color="#E2E8F0")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#E2E8F0")
    st.pyplot(fig_topo)

with prob_col:
    st.subheader("XGBoost Class Probability Distribution")
    fig_prob = go.Figure(
        go.Bar(
            x=[probs[0] * 100, probs[1] * 100],
            y=[TASK_LABELS[0], TASK_LABELS[1]],
            orientation="h",
            marker_color=[
                "#00F5D4" if pred == 0 else "#475569",
                "#00F5D4" if pred == 1 else "#475569",
            ],
            text=[f"{probs[0]*100:.1f}%", f"{probs[1]*100:.1f}%"],
            textposition="auto",
        )
    )
    fig_prob.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19, 26, 42, 0.6)",
        height=280,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(
            title="Predicted Probability (%)",
            range=[0, 105],
            gridcolor="rgba(148,163,184,0.12)",
        ),
    )
    st.plotly_chart(fig_prob, width="stretch")

