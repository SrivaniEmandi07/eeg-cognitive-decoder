import os
import sys
import joblib
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.decoding import CSP
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from features import extract_bandpower_features
from preprocess import load_and_filter_eeg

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
BAND_NAMES = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]


def run_feature_importance_analysis(output_dir: str = "assets"):
    print("\n--- Experiment 1: XGBoost Spatial & Spectral Feature Importance ---")
    model = joblib.load("models/best_eeg_model.joblib")
    importances = model.feature_importances_  # 320 features = 5 bands x 64 channels

    # Rank all 320 (band, electrode) pairs by gain importance
    ranked_indices = np.argsort(importances)[::-1]
    print("Top 10 Most Important Features:")
    for rank, idx in enumerate(ranked_indices[:10], start=1):
        band = BAND_NAMES[idx // 64]
        ch = CHANNEL_NAMES[idx % 64]
        print(f"  {rank:2d}. {ch:<4s} | {band:<6s} | Importance: {importances[idx]:.4f}")

    # Reshape to (5 bands, 64 channels) to inspect band-level and scalp-level focus
    imp_matrix = importances.reshape(5, 64)
    band_totals = imp_matrix.sum(axis=1) * 100
    print("\nTotal Importance Share by Frequency Band:")
    for b_name, share in zip(BAND_NAMES, band_totals):
        print(f"  {b_name:<6s}: {share:.1f}%")

    # Plot scalp topomap of summed importance across all bands per electrode
    channel_importance = imp_matrix.sum(axis=0)
    info = mne.create_info(ch_names=CHANNEL_NAMES, sfreq=160.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"))

    fig, (ax_topo, ax_bar) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor="#0B0F19")
    im, _ = mne.viz.plot_topomap(
        channel_importance, info, axes=ax_topo, show=False, cmap="plasma", contours=4
    )
    ax_topo.set_title("Scalp Electrode Importance (All Bands)", color="#F8FAFC", pad=12)
    cbar = plt.colorbar(im, ax=ax_topo, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#E2E8F0")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#E2E8F0")

    ax_bar.set_facecolor("#131A2A")
    colors = ["#3B82F6", "#8B5CF6", "#00F5D4", "#F59E0B", "#EC4899"]
    bars = ax_bar.bar(BAND_NAMES, band_totals, color=colors)
    ax_bar.set_title("Feature Importance by Frequency Band (%)", color="#F8FAFC", pad=12)
    ax_bar.set_ylabel("Importance Share (%)", color="#94A3B8")
    ax_bar.tick_params(colors="#E2E8F0")
    for bar, val in zip(bars, band_totals):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.6,
            f"{val:.1f}%",
            ha="center",
            color="#F8FAFC",
            fontsize=9,
        )

    plt.tight_layout()
    save_path = os.path.join(output_dir, "feature_importance_topomap.png")
    plt.savefig(save_path, dpi=200, facecolor="#0B0F19")
    plt.close()
    print(f"Saved plot to {save_path}")


def extract_motor_bandpower(X: np.ndarray, sfreq: float) -> np.ndarray:
    # Extract Mu (8-13 Hz) and Beta (13-30 Hz) relative power within the 8-30 Hz motor range
    freqs, psd = welch(X, fs=sfreq, nperseg=X.shape[-1], axis=-1)
    total_mask = (freqs >= 8.0) & (freqs <= 30.0)
    mu_mask = (freqs >= 8.0) & (freqs <= 13.0)
    beta_mask = (freqs > 13.0) & (freqs <= 30.0)

    total_power = np.trapezoid(psd[:, :, total_mask], freqs[total_mask], axis=-1) + 1e-12
    mu_rel = np.trapezoid(psd[:, :, mu_mask], freqs[mu_mask], axis=-1) / total_power
    beta_rel = np.trapezoid(psd[:, :, beta_mask], freqs[beta_mask], axis=-1) / total_power
    return np.hstack([mu_rel, beta_rel])  # 128 features (2 motor bands x 64 channels)


def run_narrowband_ablation():
    print("\n--- Experiment 2: 8-30 Hz Narrowband Motor Filter vs. 0.5-45 Hz Broadband ---")
    X_broad_list, X_narrow_list, y_list, groups_list = [], [], [], []
    sfreq = 160.0

    for subj in range(1, 11):
        X_sub, y_sub, sfreq = load_and_filter_eeg(subject_id=subj)
        # Apply zero-phase 8-30 Hz Mu/Beta bandpass filter on top of cleaned epochs
        X_sub_narrow = mne.filter.filter_data(
            X_sub.astype(np.float64), sfreq=sfreq, l_freq=8.0, h_freq=30.0, verbose=False
        )
        X_broad_list.append(X_sub)
        X_narrow_list.append(X_sub_narrow)
        y_list.append(y_sub)
        groups_list.append(np.full(len(y_sub), subj))

    X_broad = np.concatenate(X_broad_list, axis=0)
    X_narrow = np.concatenate(X_narrow_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    groups = np.concatenate(groups_list, axis=0)

    feat_broad = extract_bandpower_features(X_broad, sfreq=sfreq)
    feat_narrow = extract_motor_bandpower(X_narrow, sfreq=sfreq)

    logo = LeaveOneGroupOut()
    results = {
        "CSP + LDA (0.5-45 Hz)": [],
        "CSP + LDA (8-30 Hz Motor)": [],
        "XGBoost (0.5-45 Hz, 320 feat)": [],
        "XGBoost (8-30 Hz Motor, 128 feat)": [],
    }
    f1s = {k: [] for k in results}

    for train_idx, test_idx in logo.split(X_broad, y, groups):
        y_tr, y_te = y[train_idx], y[test_idx]

        # 1. Broadband CSP + LDA
        csp_broad = make_pipeline(
            CSP(n_components=6, reg="ledoit_wolf", log=True), LinearDiscriminantAnalysis()
        )
        csp_broad.fit(X_broad[train_idx], y_tr)
        p1 = csp_broad.predict(X_broad[test_idx])
        results["CSP + LDA (0.5-45 Hz)"].append(accuracy_score(y_te, p1))
        f1s["CSP + LDA (0.5-45 Hz)"].append(f1_score(y_te, p1, average="macro"))

        # 2. Narrowband 8-30 Hz CSP + LDA
        csp_narrow = make_pipeline(
            CSP(n_components=6, reg="ledoit_wolf", log=True), LinearDiscriminantAnalysis()
        )
        csp_narrow.fit(X_narrow[train_idx], y_tr)
        p2 = csp_narrow.predict(X_narrow[test_idx])
        results["CSP + LDA (8-30 Hz Motor)"].append(accuracy_score(y_te, p2))
        f1s["CSP + LDA (8-30 Hz Motor)"].append(f1_score(y_te, p2, average="macro"))

        # 3. Broadband XGBoost
        xgb_broad = XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss"
        )
        xgb_broad.fit(feat_broad[train_idx], y_tr)
        p3 = xgb_broad.predict(feat_broad[test_idx])
        results["XGBoost (0.5-45 Hz, 320 feat)"].append(accuracy_score(y_te, p3))
        f1s["XGBoost (0.5-45 Hz, 320 feat)"].append(f1_score(y_te, p3, average="macro"))

        # 4. Narrowband 8-30 Hz XGBoost
        xgb_narrow = XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42, eval_metric="logloss"
        )
        xgb_narrow.fit(feat_narrow[train_idx], y_tr)
        p4 = xgb_narrow.predict(feat_narrow[test_idx])
        results["XGBoost (8-30 Hz Motor, 128 feat)"].append(accuracy_score(y_te, p4))
        f1s["XGBoost (8-30 Hz Motor, 128 feat)"].append(f1_score(y_te, p4, average="macro"))

    print("\n10-Subject LOSO Filter Ablation Summary:")
    for name in results:
        acc_mean = np.mean(results[name]) * 100
        acc_std = np.std(results[name]) * 100
        f1_mean = np.mean(f1s[name])
        print(f"  {name:<34s} | Accuracy: {acc_mean:5.2f}% ± {acc_std:4.2f}% | Macro F1: {f1_mean:.4f}")


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    run_feature_importance_analysis("assets")
    run_narrowband_ablation()