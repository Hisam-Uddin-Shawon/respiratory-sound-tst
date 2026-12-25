"""Loading, patient-wise splitting, patching and log-mel features."""
from pathlib import Path

import librosa
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

SAMPLE_RATE = 4000
MAX_ORIGINAL_SAMPLES = 200_000  # length limit at the original rate (about 4.5 s at 44.1 kHz)
N_FFT = 512  # patches are zero-padded to this length before the FFT
N_MELS = 64


def load_cycles(data_dir):
    """Load the cycles, remove very long ones and z-score normalize each cycle."""
    data_dir = Path(data_dir)
    signals = np.load(data_dir / "signals.npy", allow_pickle=True)
    info = np.load(data_dir / "info.npz")

    # length filter, removes 244 of the 6898 cycles
    lengths = np.array([len(s) for s in signals])
    keep = lengths * info["original_rates"] / SAMPLE_RATE <= MAX_ORIGINAL_SAMPLES

    # z-score per cycle, removes loudness differences between devices
    normalized = []
    for signal in signals[keep]:
        signal = signal.astype(np.float32)
        signal = signal - np.mean(signal)
        normalized.append(signal / (np.std(signal) + 1e-8))
    return normalized, info["labels"][keep], info["patients"][keep]


def split_by_patient(labels, patients, seed=42):
    """60:20:20 split in which no patient appears in more than one set."""
    # 60% train, 40% rest
    first = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
    train, rest = next(first.split(labels, labels, groups=patients))
    # rest is halved into validation and test
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val, test = next(second.split(rest, labels[rest], groups=patients[rest]))
    return train, rest[val], rest[test]


def create_patches(signal, patch_size):
    """Zero-pad the end of the signal and cut it into consecutive patches."""
    n_patches = int(np.ceil(len(signal) / patch_size))
    padded = np.pad(signal, (0, n_patches * patch_size - len(signal)))
    return padded.reshape(n_patches, patch_size)


class LogMel:
    """Turn every raw patch into one vector of 64 log-mel values."""

    def __init__(self, patch_size):
        self.window = np.hanning(patch_size).astype(np.float32)
        self.filters = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS,
                                           fmin=50, fmax=2000).astype(np.float32)

    def __call__(self, patches):
        # Hann window -> FFT -> power -> mel filters -> log
        power = np.abs(np.fft.rfft(patches * self.window, n=N_FFT, axis=1)) ** 2
        return np.log(power @ self.filters.T + 1e-10).astype(np.float32)


def make_features(signals, splits, patch_size, features):
    """Return one list of (n_patches, input_dim) arrays for each split."""
    # raw patches: 100 samples for 25 ms, 500 samples for 125 ms
    sets = [[create_patches(signals[i], patch_size) for i in index] for index in splits]
    if features == "logmel":
        log_mel = LogMel(patch_size)
        sets = [[log_mel(patches) for patches in one_set] for one_set in sets]
        # mean and std from the training set only, no leakage from val/test
        train_patches = np.concatenate(sets[0], axis=0)
        mean, std = train_patches.mean(axis=0), train_patches.std(axis=0) + 1e-6
        sets = [[(patches - mean) / std for patches in one_set] for one_set in sets]
    return sets


class CycleDataset(Dataset):
    def __init__(self, patches, labels):
        self.patches = patches
        self.labels = labels

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        return (torch.tensor(self.patches[index], dtype=torch.float32),
                torch.tensor(self.labels[index], dtype=torch.long))


def collate(batch):
    """Pad the cycles of a batch to the same length. The mask is True at padded positions."""
    sequences, labels = zip(*batch)
    longest = max(len(s) for s in sequences)
    padded = torch.zeros(len(sequences), longest, sequences[0].shape[1])
    mask = torch.ones(len(sequences), longest, dtype=torch.bool)
    for i, sequence in enumerate(sequences):
        padded[i, :len(sequence)] = sequence
        mask[i, :len(sequence)] = False
    return padded, torch.stack(labels), mask
