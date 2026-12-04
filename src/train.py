import os
from features import extract_bandpower_features
import joblib
from mne.decoding import CSP
import numpy as np
from preprocess import load_multi_subject_eeg
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
import mne
mne.set_log_level("WARNING")


def run_benchmark():
  print("1. Loading 10 subjects of cleaned EEG epochs...")
  X_raw, y, groups, sfreq = load_multi_subject_eeg(
      subject_ids=list(range(1, 11))
  )

  print("2. Extracting PSD Bandpower features...")
  X_band = extract_bandpower_features(X_raw, sfreq=sfreq)

  logo = LeaveOneGroupOut()
  results = {
      "Bandpower + XGBoost (Baseline)": {"acc": [], "f1": []},
      "CSP + LDA (Spatial Filter)": {"acc": [], "f1": []},
      "Hybrid (CSP + Bandpower) + SVM": {"acc": [], "f1": []},
  }

  print("3. Running 10-Subject Leave-One-Subject-Out (LOSO) Benchmark...")
  for train_idx, test_idx in logo.split(X_raw, y, groups):
    X_tr_raw, X_te_raw = X_raw[train_idx], X_raw[test_idx]
    X_tr_bp, X_te_bp = X_band[train_idx], X_band[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    # Model 1: Bandpower + XGBoost 
    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
        eval_metric="logloss",
    )
    xgb.fit(X_tr_bp, y_tr)
    p1 = xgb.predict(X_te_bp)
    results["Bandpower + XGBoost (Baseline)"]["acc"].append(
        accuracy_score(y_te, p1)
    )
    results["Bandpower + XGBoost (Baseline)"]["f1"].append(
        f1_score(y_te, p1, zero_division=0)
    )

    # Model 2: CSP + LDA 
    csp_lda = make_pipeline(
        CSP(n_components=6, reg="ledoit_wolf", log=True),
        LinearDiscriminantAnalysis(),
    )
    csp_lda.fit(X_tr_raw, y_tr)
    p2 = csp_lda.predict(X_te_raw)
    results["CSP + LDA (Spatial Filter)"]["acc"].append(
        accuracy_score(y_te, p2)
    )
    results["CSP + LDA (Spatial Filter)"]["f1"].append(
        f1_score(y_te, p2, zero_division=0)
    )

    # Model 3: Hybrid (CSP + Bandpower) + RBF SVM
    csp = CSP(n_components=6, reg="ledoit_wolf", log=True)
    X_tr_csp = csp.fit_transform(X_tr_raw, y_tr)
    X_te_csp = csp.transform(X_te_raw)

    X_tr_hyb = np.hstack([X_tr_csp, X_tr_bp])
    X_te_hyb = np.hstack([X_te_csp, X_te_bp])

    svm_pipe = make_pipeline(
        StandardScaler(), SVC(C=1.0, kernel="rbf", probability=True)
    )
    svm_pipe.fit(X_tr_hyb, y_tr)
    p3 = svm_pipe.predict(X_te_hyb)
    results["Hybrid (CSP + Bandpower) + SVM"]["acc"].append(
        accuracy_score(y_te, p3)
    )
    results["Hybrid (CSP + Bandpower) + SVM"]["f1"].append(
        f1_score(y_te, p3, zero_division=0)
    )

  print("\n================ LOSO BENCHMARK (10 SUBJECTS) ================")
  for name, scores in results.items():
    print(
        f"{name:<32} | Acc: {np.mean(scores['acc']):.4f} ±"
        f" {np.std(scores['acc']):.4f} | F1: {np.mean(scores['f1']):.4f}"
    )
  print("==============================================================\n")

  # Fit and save the Hybrid CSP + Bandpower + SVM pipeline on all 10 subjects
  os.makedirs("models", exist_ok=True)
  final_csp = CSP(n_components=6, reg="ledoit_wolf", log=True)
  X_csp_all = final_csp.fit_transform(X_raw, y)
  X_hyb_all = np.hstack([X_csp_all, X_band])

  final_svm = make_pipeline(
      StandardScaler(), SVC(C=1.0, kernel="rbf", probability=True)
  )
  final_svm.fit(X_hyb_all, y)

  joblib.dump(
      {"csp": final_csp, "classifier": final_svm},
      "models/hybrid_eeg_pipeline.joblib",
  )
  print("Saved final hybrid pipeline to models/hybrid_eeg_pipeline.joblib")


if __name__ == "__main__":
  run_benchmark()