import mne
import numpy as np


def load_and_filter_eeg(subject_id: int = 1, runs: list[int] = [6, 10]):
  """
    Fetches 64-channel EEG recordings, applies 50 Hz notch + 0.5–45 Hz
    bandpass filtering, and segments the signal into 2-second labeled epochs.
    """
  raw_fnames = mne.datasets.eegbci.load_data(
      subject_id, runs, update_path=False
  )
  raw = mne.io.concatenate_raws([
      mne.io.read_raw_edf(f, preload=True, verbose=False) for f in raw_fnames
  ])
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

  X = epochs.get_data()  # (n_epochs, n_channels, n_timepoints)
  y = epochs.events[:, -1] - 2  # Binary labels: 0 or 1
  return X, y, epochs.info["sfreq"]


def load_multi_subject_eeg(subject_ids: list[int] = list(range(1, 11))):
  """Loads and stacks EEG epochs across multiple subjects with subject group IDs."""
  X_all, y_all, groups = [], [], []
  for sid in subject_ids:
    X_sub, y_sub, sfreq = load_and_filter_eeg(subject_id=sid)
    X_all.append(X_sub)
    y_all.append(y_sub)
    groups.append(np.full(len(y_sub), sid))
  return (
      np.concatenate(X_all, axis=0),
      np.concatenate(y_all, axis=0),
      np.concatenate(groups, axis=0),
      sfreq,
  )


if __name__ == "__main__":
  X, y, groups, sfreq = load_multi_subject_eeg(subject_ids=[1, 2, 3])
  print(
      f"Multi-subject EEG tensor: {X.shape} | Labels: {y.shape} | Subjects:"
      f" {np.unique(groups)}"
  )