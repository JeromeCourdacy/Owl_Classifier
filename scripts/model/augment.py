"""
Owl TinyML pipeline - Waveform augmentation (adapted from Mathieu Bornet's 4.NoiseAugmenting.py)

Creates augmented copies of the TRAIN windows listed in split.csv,
to make the model robust to forest noise and to small natural variations of the songs.
Validation and test windows are never augmented.

Class-aware augmentation:
  - owl classes (pygmy, boreal): noise mixing, Gaussian noise, small pitch shift, small time stretch
  - negative class: only noise mixing and Gaussian noise (pitch/stretch would create unnatural sounds)

All parameters come from config.py.
"""

import argparse
from collections import defaultdict
from itertools import cycle
import random
import warnings
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from audioread import DecodeError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config
from scripts.model import dataset

warnings.filterwarnings('ignore', category=UserWarning)


random.seed(config.SEED)
np.random.seed(config.SEED)

# ==========================================
# 1. CORE AUGMENTATION FUNCTIONS
# ==========================================

def calculate_rms(y):
    if np.all(y == 0): return 1e-10
    return np.sqrt(np.mean(y**2))

def add_environmental_noise(signal, noise, snr_db):
    rms_signal = calculate_rms(signal)
    rms_noise = calculate_rms(noise)
    rms_noise_target = rms_signal / (10 ** (snr_db / 20.0))
    noise_scaled = noise * (rms_noise_target / rms_noise)
    mixed = signal + noise_scaled
    max_val = np.max(np.abs(mixed))
    if max_val > 1.0: mixed = mixed / max_val
    return mixed

def add_gaussian_noise(signal, snr_db):
    noise = np.random.randn(len(signal))
    return add_environmental_noise(signal, noise, snr_db)

def apply_pitch_shift(signal, sr, n_steps):
    return librosa.effects.pitch_shift(y=signal, sr=sr, n_steps=n_steps)

def apply_time_stretch(signal, rate, target_length):
    stretched = librosa.effects.time_stretch(y=signal, rate=rate)
    if len(stretched) < target_length:
        stretched = np.pad(stretched, (0, target_length - len(stretched)))
    else:
        stretched = stretched[:target_length]
    return stretched


# ==========================================
# NOISE BANK
# ==========================================

def build_noise_bank(rows):
    """Group labeled negative training windows by subclass."""
    bank = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["class"] == config.NOISE_CLASS:
            bank[row["subclass"]].append(row)
    return dict(bank)


def plan_background_mixes(rows, noise_bank):
    """Choose which training owl windows get a mix and balance subclasses."""
    rng = random.Random(config.SEED)
    mixes = {}
    eligible_count = 0
    for cls in config.CLASSES:
        if cls == config.NOISE_CLASS or config.N_AUG_PER_WINDOW.get(cls, 0) < 1:
            continue
        eligible = [row["row_id"] for row in rows if row["split"] == "train" and row["class"] == cls]
        eligible_count += len(eligible)
        mix_count = round(eligible_count * config.OWL_BACKGROUND_MIX_FRACTION) - len(mixes)
        selected = rng.sample(eligible, mix_count)
        subclasses = sorted(noise_bank)
        if selected and not subclasses:
            raise ValueError("Owl background mixing requires negative windows in the training split.")
        rng.shuffle(subclasses)
        mixes.update(zip(selected, cycle(subclasses)))
    return mixes


def get_background_window(noise_bank, subclass):
    """Load the labeled interval, including when it is inside a longer recording."""
    candidates = noise_bank[subclass]
    while candidates:
        row = random.choice(candidates)
        try:
            (_, signal), = dataset.load_windows(row["recording"], [row])
        except (OSError, RuntimeError, EOFError, DecodeError) as exc:
            warnings.warn(f"Skipping background window {row['row_id']}: {exc}", RuntimeWarning)
        else:
            if np.isfinite(signal).all() and np.any(signal):
                return row, signal
        candidates.remove(row)
    raise ValueError(f"No usable training background windows for subclass {subclass!r}.")


# ==========================================
# ONE AUGMENTED COPY
# ==========================================

def augment_window(signal, cls, noise_bank, background_subclass=None):
    """Return the augmented signal, augmentation name, parameter, and background row."""
    if cls == config.NOISE_CLASS:
        risoux = config.NEGATIVE_MIX_SUBCLASS
        background_subclass = random.choice((None, risoux)) if noise_bank.get(risoux) else None

    if background_subclass is not None:
        aug = "snr"
    elif cls == config.NOISE_CLASS:
        aug = "gauss"
    else:
        aug = random.choice(("gauss", "pitch", "stretch"))

    background_row = None
    if aug == "snr":
        param = random.uniform(*config.SNR_RANGE_DB)
        background_row, noise = get_background_window(noise_bank, background_subclass)
        out = add_environmental_noise(signal, noise, param)
    elif aug == "gauss":
        param = random.uniform(*config.GAUSS_SNR_RANGE_DB)
        out = add_gaussian_noise(signal, param)
    elif aug == "pitch":
        param = random.uniform(-config.PITCH_SEMITONES, config.PITCH_SEMITONES)
        out = apply_pitch_shift(signal, config.SR, param)
    else:  # "stretch"
        param = random.uniform(*config.STRETCH_RANGE)
        out = apply_time_stretch(signal, param, len(signal))
    return out.astype(np.float32), aug, param, background_row


# ==========================================
# COMMAND LINE
# ==========================================

def save_examples(train_rows, noise_bank, n, out_dir):
    """Write n augmented windows, each with its original, as .wav files to listen to."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.wav"):
        old.unlink()
    rows = [r for r in train_rows if config.N_AUG_PER_WINDOW.get(r["class"], 0) > 0]
    sample = random.sample(rows, min(n, len(rows)))
    mixes = plan_background_mixes(sample, noise_bank)
    for recording, rec_rows in dataset.group_by_recording(sample).items():
        for row, signal in dataset.load_windows(recording, rec_rows):
            out, aug, param, _ = augment_window(signal, row["class"], noise_bank, mixes.get(row["row_id"]))
            name = f'{row["class"]}_{Path(recording).stem}_{float(row["start_s"]):.2f}s'
            sf.write(out_dir / f"{name}_original.wav", signal, config.SR)
            sf.write(out_dir / f"{name}_{aug}_{param:+.2f}.wav", out, config.SR)


def main():
    parser = argparse.ArgumentParser(description="Augment the TRAIN windows of split.csv.")
    parser.add_argument("--save-examples", type=int, default=0, metavar="N",
                        help="write N augmented examples (+ originals) as .wav to listen to")
    parser.add_argument("--examples-dir", type=Path, default=config.DATA / "augment_examples",
                        help="folder for the examples (emptied first)")
    args = parser.parse_args()

    rows = dataset.read_train_rows()
    noise_bank = build_noise_bank(rows)
    print(f"{len(rows)} train windows, {sum(map(len, noise_bank.values()))} background windows")
    for cls in config.CLASSES:
        n = sum(r["class"] == cls for r in rows)
        copies = n * config.N_AUG_PER_WINDOW.get(cls, 0)
        print(f"  {cls}: {n} windows -> {copies} augmented copies")

    if args.save_examples:
        save_examples(rows, noise_bank, args.save_examples, args.examples_dir)
        print(f"Examples written to {args.examples_dir}")


if __name__ == "__main__":
    main()
