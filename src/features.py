import numpy as np
from scipy.integrate import simpson
from scipy.signal import welch

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def extract_bandpower_features(X: np.ndarray, sfreq: float = 160.0) -> np.ndarray:
  """
    Converts raw EEG tensor (n_epochs, n_channels, n_timepoints) into a 2D tabular
    feature matrix (n_epochs, n_channels * 5) of relative band powers.
    """
  n_epochs, n_channels, n_times = X.shape
  freqs, psd = welch(X, fs=sfreq, nperseg=min(256, n_times), axis=-1)

  total_power = simpson(psd, x=freqs, axis=-1) + 1e-12
  band_features = []

  for low, high in BANDS.values():
    idx = np.logical_and(freqs >= low, freqs <= high)
    band_power = simpson(psd[:, :, idx], x=freqs[idx], axis=-1)
    rel_power = band_power / total_power  # Normalized relative power
    band_features.append(rel_power)

  # Stack into shape (n_epochs, n_channels * 5) -> 64 channels * 5 bands = 320 features
  features = np.concatenate(band_features, axis=1)
  return features