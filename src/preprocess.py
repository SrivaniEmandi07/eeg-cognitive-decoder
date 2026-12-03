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
      mne.io.read_raw_edf(f, preload=True, verbose=False)
      for f in raw_fnames
  ])
  mne.datasets.eegbci.standardize(raw)

  # Remove 50 Hz powerline noise and isolate Delta–Gamma brainwaves (0.5–45 Hz)
  raw.notch_filter(freqs=50.0, verbose=False)
  raw.filter(l_freq=0.5, h_freq=45.0, verbose=False)

  # Segment continuous signal into 2-second windows for Task 1 vs Task 2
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

  X = epochs.get_data()  # Shape: (n_epochs, n_channels, n_timepoints)
  y = epochs.events[:, -1] - 2  # Binary labels: 0 or 1
  return X, y, epochs.info["sfreq"]


if __name__ == "__main__":
  X, y, sfreq = load_and_filter_eeg()
  print(
      f"Success! Cleaned EEG tensor shape: {X.shape} at {sfreq} Hz |"
      f" Labels: {y.shape}"
  )