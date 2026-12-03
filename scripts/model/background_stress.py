"""Measure owl-to-negative prediction flips after adding validation backgrounds.

From the project root, run
    python -m scripts.model.background_stress

The default classifier is model/cnn_float32.keras. Pass a model path to test
another export. Normalization comes from --report or the model's sibling
report.txt, with reconstructed training statistics in normalization.txt as a
fallback for the bundled classifier.
Use the split and spectrogram settings from the training run. Each sampled owl
window is paired with one window from each negative subclass, and each pair
is reused across all requested SNRs.
"""

import argparse
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd

import config
from scripts.model import augment, dataset, spectrogram


DEFAULT_MODEL = config.ROOT / "model" / "cnn_float32.keras"


def read_normalization(report):
    if config.NORM_MODE == "instance":
        return None
    match = re.search(r"NORM_MU\s*=\s*(\S+)\s+NORM_STD\s*=\s*(\S+)", report.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"Training normalization values missing from {report}")
    mean, std = map(float, match.groups())
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError(f"Invalid training normalization in {report}")
    return mean, std


def choose_windows(rows, per_class, seed, excluded_ids=()):
    """Sample the same positives for every subclass, with a shuffled background per pair."""
    validation = [row for row in rows
                  if row["split"] == "validation" and row["row_id"] not in excluded_ids]
    rng = random.Random(seed)
    positives = []
    for label in config.CLASSES:
        if label == config.NOISE_CLASS:
            continue
        pool = [row for row in validation if row["class"] == label]
        if len(pool) < per_class:
            raise ValueError(f"Only {len(pool)} validation windows available for {label}")
        positives.extend(rng.sample(pool, per_class))

    backgrounds = {}
    subclasses = sorted({row["subclass"] for row in rows if row["class"] == config.NOISE_CLASS})
    if not subclasses or "" in subclasses:
        raise ValueError("Expected named negative subclasses in split.csv")
    for subclass in subclasses:
        pool = [row for row in validation
                if row["class"] == config.NOISE_CLASS and row["subclass"] == subclass]
        if len(pool) < len(positives):
            raise ValueError(
                f"{subclass} has {len(pool)} validation windows, but {len(positives)} "
                "are needed for distinct pairs. Reduce --per-class."
            )
        backgrounds[subclass] = rng.sample(pool, len(positives))
    return positives, backgrounds


def load_signals(rows, by_id):
    pending = [row for row in rows if row["row_id"] not in by_id]
    for recording, group in dataset.group_by_recording(pending).items():
        for row, signal in dataset.load_windows(recording, group):
            valid = np.isfinite(signal).all() and np.any(signal)
            by_id[row["row_id"]] = signal.copy() if valid else None


def sample_audio(rows, per_class, seed):
    signals = {}
    excluded_ids = set()
    while True:
        positives, backgrounds = choose_windows(rows, per_class, seed, excluded_ids)
        selected = positives + [row for group in backgrounds.values() for row in group]
        load_signals(selected, signals)
        invalid = {row["row_id"] for row in selected if signals[row["row_id"]] is None}
        if not invalid:
            return positives, backgrounds, signals
        print(f"Resampling after excluding {len(invalid)} silent or non-finite validation windows.")
        excluded_ids.update(invalid)


def predict(model, signals, normalization):
    features = np.stack([spectrogram.audio_to_melspectrogram(signal) for signal in signals])
    if normalization is None:
        mean = features.mean(axis=(1, 2), keepdims=True)
        std = features.std(axis=(1, 2), keepdims=True) + 1e-8
    else:
        mean, std = normalization
    probabilities = model.predict(((features - mean) / std)[..., np.newaxis], verbose=0)
    if probabilities.shape != (len(features), len(config.CLASSES)):
        raise ValueError(f"Expected one score per owl model class, got {probabilities.shape}")
    return probabilities


def evaluate(model, positives, backgrounds, signals, levels, normalization):
    labels = np.array(config.CLASSES)
    negative_index = config.CLASSES.index(config.NOISE_CLASS)
    owl_signals = [signals[row["row_id"]] for row in positives]
    clean_scores = predict(model, owl_signals, normalization)
    clean_labels = labels[clean_scores.argmax(axis=1)]
    trials = []
    for subclass, rows in backgrounds.items():
        background_signals = [signals[row["row_id"]] for row in rows]
        background_scores = predict(model, background_signals, normalization)
        background_labels = labels[background_scores.argmax(axis=1)]
        for snr in levels:
            mixed_scores = predict(
                model,
                (augment.add_environmental_noise(owl, bg, snr)
                 for owl, bg in zip(owl_signals, background_signals)),
                normalization,
            )
            mixed_labels = labels[mixed_scores.argmax(axis=1)]
            for i, (owl, bg) in enumerate(zip(positives, rows)):
                true_label = owl["class"]
                clean_correct = clean_labels[i] == true_label
                trials.append({
                    "owl_class": true_label,
                    "negative_subclass": subclass,
                    "snr_db": snr,
                    "owl_row_id": owl["row_id"],
                    "owl_recording": owl["source_recording"],
                    "owl_start_s": owl["source_start_s"],
                    "background_row_id": bg["row_id"],
                    "background_recording": bg["source_recording"],
                    "background_start_s": bg["source_start_s"],
                    "clean_prediction": clean_labels[i],
                    "background_prediction": background_labels[i],
                    "mixed_prediction": mixed_labels[i],
                    "clean_correct": clean_correct,
                    "mixed_correct": mixed_labels[i] == true_label,
                    "flip_to_negative": clean_correct and mixed_labels[i] == config.NOISE_CLASS,
                    "clean_negative_score": clean_scores[i, negative_index],
                    "background_negative_score": background_scores[i, negative_index],
                    "mixed_negative_score": mixed_scores[i, negative_index],
                })
    return pd.DataFrame(trials)


def summarize(trials):
    summary = trials.groupby(["owl_class", "negative_subclass", "snr_db"]).agg(
        trials=("clean_correct", "size"),
        clean_correct=("clean_correct", "sum"),
        mixed_correct=("mixed_correct", "sum"),
        flips_to_negative=("flip_to_negative", "sum"),
    )
    summary["mixed_recall"] = summary["mixed_correct"] / summary["trials"]
    summary["flip_rate_when_clean_correct"] = (
        summary["flips_to_negative"] / summary["clean_correct"].replace(0, np.nan)
    )
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, nargs="?", default=DEFAULT_MODEL,
                        help="Saved float32 .keras owl classifier (defaults to model/cnn_float32.keras)")
    parser.add_argument("--report", type=Path, help="Training normalization report (defaults to sibling report.txt)")
    parser.add_argument("--split-csv", type=Path, default=config.SPLIT_CSV)
    parser.add_argument("--output", type=Path, default=Path("outputs/background_stress"))
    parser.add_argument("--per-class", type=int, default=30, help="Positive validation windows per owl class")
    parser.add_argument("--snr-db", nargs="+", type=float, default=[20, 15, 10, 5, 0, -5],
                        help="Whole-window owl-to-background SNRs; lower means louder background")
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()
    if args.per_class < 1 or not np.isfinite(args.snr_db).all() or len(set(args.snr_db)) != len(args.snr_db):
        parser.error("Use a positive --per-class and distinct finite --snr-db values")
    if not args.model.is_file():
        parser.error(f"Missing model: {args.model}")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Choose a new or empty output directory: {args.output}")

    report = args.report or args.model.with_name("report.txt")
    if args.report is None and not report.exists() and args.model.resolve() == DEFAULT_MODEL.resolve():
        report = DEFAULT_MODEL.with_name("normalization.txt")
    try:
        normalization = read_normalization(report)
    except (OSError, ValueError) as exc:
        parser.error(f"{exc}. Use --report to specify a training normalization report.")
    if normalization is not None:
        print(f"Using normalization from {report}")
    positives, backgrounds, signals = sample_audio(
        dataset.read_split_rows(args.split_csv), args.per_class, args.seed
    )

    import keras

    print(f"Loading model from {args.model}")
    model = keras.models.load_model(args.model, compile=False)
    trials = evaluate(model, positives, backgrounds, signals, args.snr_db, normalization)
    summary = summarize(trials)
    args.output.mkdir(parents=True, exist_ok=True)
    trials.to_csv(args.output / "trials.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(f"{len(trials):,} mixtures across {len(backgrounds)} negative subclasses.")
    print(f"Per-pair predictions and subclass/SNR flip rates saved to {args.output}")


if __name__ == "__main__":
    main()
