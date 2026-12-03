import os
from features import extract_bandpower_features
import joblib
import numpy as np
from preprocess import load_multi_subject_eeg
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from xgboost import XGBClassifier


def run_training():
  print("1. Loading and filtering 10 subjects of EEG data...")
  X_raw, y, groups, sfreq = load_multi_subject_eeg(
      subject_ids=list(range(1, 11))
  )

  print(
      "2. Extracting Delta, Theta, Alpha, Beta, Gamma relative band powers..."
  )
  X_feat = extract_bandpower_features(X_raw, sfreq=sfreq)
  print(f"   Feature matrix shape: {X_feat.shape}")

  print("3. Running Leave-One-Subject-Out (LOSO) Cross-Validation...")
  logo = LeaveOneGroupOut()
  accs, f1s = [], []

  for train_idx, test_idx in logo.split(X_feat, y, groups):
    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_feat[train_idx], y[train_idx])
    preds = model.predict(X_feat[test_idx])

    accs.append(accuracy_score(y[test_idx], preds))
    f1s.append(f1_score(y[test_idx], preds, zero_division=0))

  print(f"\n--- LOSO Validation Results (10 Subjects) ---")
  print(f"Mean Accuracy : {np.mean(accs):.4f} ± {np.std(accs):.4f}")
  print(f"Mean F1-Score : {np.mean(f1s):.4f}")

  # Train final model on all 10 subjects and save artifact
  os.makedirs("models", exist_ok=True)
  final_model = XGBClassifier(
      n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42
  )
  final_model.fit(X_feat, y)
  joblib.dump(final_model, "models/xgb_eeg_model.joblib")
  print("Saved trained model to models/xgb_eeg_model.joblib")


if __name__ == "__main__":
  run_training()