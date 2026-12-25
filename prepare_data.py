"""Cut the ICBHI 2017 recordings into breathing cycles sampled at 4 kHz.

Usage:
    python prepare_data.py --icbhi-dir path/to/ICBHI_final_database --out-dir data
"""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

# lowest sampling rate in ICBHI, so nothing is upsampled
SAMPLE_RATE = 4000

# (crackle, wheeze) flags -> class: 0 normal, 1 wheeze, 2 crackle, 3 both
LABELS = {(0, 0): 0, (0, 1): 1, (1, 0): 2, (1, 1): 3}


def load_recording(path):
    """Read a WAV file as mono, scale it by its peak and resample it to 4 kHz."""
    rate, audio = wavfile.read(path)
    # stereo to mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    # peak normalization, sign of the waveform is kept
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak
    # resample to 4 kHz
    if rate != SAMPLE_RATE:
        ratio = Fraction(SAMPLE_RATE, int(rate))
        audio = resample_poly(audio, ratio.numerator, ratio.denominator).astype(np.float32)
    return audio, rate


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--icbhi-dir", type=Path, required=True,
                        help="folder with the ICBHI .wav and .txt files")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    wav_files = sorted(args.icbhi_dir.glob("*.wav"))
    if not wav_files:
        raise SystemExit(f"No .wav files found in {args.icbhi_dir}")

    cycles, labels, patients, original_rates = [], [], [], []
    for wav_path in wav_files:
        audio, rate = load_recording(wav_path)
        # patient ID is the first part of the file name, needed later for the split
        patient_id = int(wav_path.stem.split("_")[0])
        # one line per breathing cycle: start, end, crackle, wheeze
        for line in wav_path.with_suffix(".txt").read_text().splitlines():
            if not line.strip():
                continue
            start, end, crackle, wheeze = line.split()
            # cut the cycle, times are in seconds
            cycle = audio[int(float(start) * SAMPLE_RATE):int(float(end) * SAMPLE_RATE)]
            if len(cycle) == 0:
                continue
            cycles.append(cycle)
            labels.append(LABELS[int(crackle), int(wheeze)])
            patients.append(patient_id)
            original_rates.append(rate)

    # cycles have different lengths, so an object array
    signals = np.empty(len(cycles), dtype=object)
    signals[:] = cycles

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "signals.npy", signals, allow_pickle=True)
    np.savez(args.out_dir / "info.npz", labels=np.array(labels), patients=np.array(patients),
             original_rates=np.array(original_rates))
    print(f"Saved {len(cycles)} cycles from {len(wav_files)} recordings "
          f"and {len(set(patients))} patients to {args.out_dir}")
    print("Cycles per class (normal, wheeze, crackle, both):", np.bincount(labels, minlength=4))


if __name__ == "__main__":
    main()
