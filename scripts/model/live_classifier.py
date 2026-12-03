"""Show live Mac microphone predictions from the INT8 owl classifier.

Run from the repository root with python -m scripts.model.live_classifier.
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import soxr

import config
from scripts.model import background_stress, spectrogram


UPDATE_SECONDS = 0.5
HISTORY_SECONDS = 8
COLORS = {"negative": "#a5adbf", "boreal": "#79d6fe", "pygmy": "#f6ca76"}


class Int8Classifier:
    def __init__(self, path, normalization):
        import tensorflow as tf

        self.normalization = normalization
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        self.interpreter.allocate_tensors()
        self.input, = self.interpreter.get_input_details()
        self.output, = self.interpreter.get_output_details()
        frames = 1 + (config.WINDOW_SAMPLES - config.N_FFT) // config.HOP
        if (
            self.input["dtype"] != np.int8
            or tuple(self.input["shape"]) != (1, config.N_MELS, frames, 1)
            or self.output["dtype"] != np.int8
            or tuple(self.output["shape"]) != (1, len(config.CLASSES))
        ):
            raise ValueError("Expected an INT8 owl model with the configured spectrogram and class dimensions.")

    def predict(self, mel):
        if self.normalization is None:
            mean, std = mel.mean(), mel.std() + 1e-8
        else:
            mean, std = self.normalization
        features = (mel - mean) / std
        in_scale, in_zero = self.input["quantization"]
        out_scale, out_zero = self.output["quantization"]
        encoded = np.clip(np.round(features / in_scale + in_zero), -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.input["index"], encoded[np.newaxis, ..., np.newaxis])
        self.interpreter.invoke()
        result = self.interpreter.get_tensor(self.output["index"])[0]
        return (result.astype(np.float32) - out_zero) * out_scale


class RollingAudio:
    """Accumulate four half-second blocks and reset after gaps in capture."""

    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.block_size = round(sample_rate * UPDATE_SECONDS)
        self.blocks = deque(maxlen=round(config.WINDOW_SAMPLES / config.SR / UPDATE_SECONDS))
        self.last_index = 0

    def push(self, index, samples, overflow=False):
        gap = overflow or index != self.last_index + 1
        self.last_index = index
        if gap:
            self.blocks.clear()
        if len(samples) != self.block_size:
            self.blocks.clear()
            return True
        self.blocks.append(samples)
        return gap

    def window(self):
        if len(self.blocks) < self.blocks.maxlen:
            return None
        samples = np.concatenate(self.blocks)
        if self.sample_rate != config.SR:
            samples = soxr.resample(samples, self.sample_rate, config.SR, quality="HQ")
        if len(samples) < config.WINDOW_SAMPLES:
            samples = np.pad(samples, (0, config.WINDOW_SAMPLES - len(samples)))
        return samples[-config.WINDOW_SAMPLES:]


def show_live(classifier, sd, device):
    import matplotlib

    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    info = sd.query_devices(device, "input")
    sample_rate = config.SR
    try:
        sd.check_input_settings(device=device, channels=1, dtype="float32", samplerate=sample_rate)
    except sd.PortAudioError:
        sample_rate = int(info["default_samplerate"])
    rolling = RollingAudio(sample_rate)
    pending = deque(maxlen=8)
    block_index = 0

    def capture(indata, frames, time_info, status):
        nonlocal block_index
        block_index += 1
        pending.append((block_index, indata[:, 0].copy(), status.input_overflow))

    mel = spectrogram.audio_to_melspectrogram(np.zeros(config.WINDOW_SAMPLES, dtype=np.float32))
    classifier.predict(mel)
    columns = round(HISTORY_SECONDS * config.SR / config.HOP)
    history = np.full((config.N_MELS, columns), config.NOISE_FLOOR_DB, dtype=np.float32)
    last_window_index = None

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(10, 5.8))
        fig.canvas.manager.set_window_title("Live Owl Classifier")
        fig.patch.set_facecolor("#131925")
        fig.subplots_adjust(left=0.1, right=0.92, bottom=0.14, top=0.74)
        title = fig.text(0.1, 0.91, "Listening for owls…", fontsize=25, fontweight="bold")
        scores_label = fig.text(0.1, 0.84, "Waiting for two seconds of audio", color="#a5adbf")
        status_label = fig.text(0.1, 0.035, info["name"], color="#a5adbf", fontsize=9)
        image = ax.imshow(
            history, origin="lower", aspect="auto", interpolation="nearest", cmap="magma",
            extent=(-HISTORY_SECONDS, 0, 0.5, config.N_MELS + 0.5),
            vmin=config.NOISE_FLOOR_DB, vmax=0,
        )
        ax.set(xlabel="Seconds before latest prediction", ylabel="Mel band", xticks=range(-8, 1, 2))
        fig.colorbar(image, ax=ax, pad=0.02, label="Relative level (dB)")

    def update():
        nonlocal last_window_index
        while pending:
            if rolling.push(*pending.popleft()):
                history.fill(config.NOISE_FLOOR_DB)
                last_window_index = None
                title.set_text("Listening for owls…")
                title.set_color("white")
                scores_label.set_text("Audio gap. Waiting for a complete window.")
                image.set_data(history)
                fig.canvas.draw_idle()
            samples = rolling.window()
            if samples is None:
                continue
            features = spectrogram.audio_to_melspectrogram(samples)
            scores = classifier.predict(features)
            label = config.CLASSES[int(scores.argmax())]
            if last_window_index is None:
                new_columns = features.shape[1]
            else:
                hops_per_update = UPDATE_SECONDS * config.SR / config.HOP
                new_columns = round(rolling.last_index * hops_per_update) - round(last_window_index * hops_per_update)
            history[:, :-new_columns] = history[:, new_columns:]
            history[:, -new_columns:] = features[:, -new_columns:]
            last_window_index = rolling.last_index
            title.set_text(label.capitalize())
            title.set_color(COLORS.get(label, "white"))
            scores_label.set_text("    ".join(f"{c.capitalize()} {p:.0%}" for c, p in zip(config.CLASSES, scores)))
            image.set_data(history)
            fig.canvas.draw_idle()

    timer = fig.canvas.new_timer(interval=75)
    timer.add_callback(update)
    with sd.InputStream(
        device=device, channels=1, dtype="float32", samplerate=sample_rate,
        blocksize=rolling.block_size, callback=capture,
    ):
        status_label.set_text(f"{info['name']}   ·   2 s window   ·   0.5 s updates")
        timer.start()
        try:
            plt.show(block=True)
        finally:
            timer.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="INT8 .tflite export (defaults to the latest local run)")
    parser.add_argument("--report", type=Path, help="Training report (defaults to report.txt beside the model)")
    parser.add_argument("--device", help="Microphone device name or number")
    parser.add_argument("--list-devices", action="store_true", help="List available audio devices and exit")
    args = parser.parse_args()

    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        parser.error(f"Microphone support is unavailable: {exc}. Install sounddevice in the owls environment.")

    if args.list_devices:
        print(sd.query_devices())
        return
    device = int(args.device) if args.device and args.device.isdecimal() else args.device
    model = args.model or next(
        (p for p in sorted(config.ROOT.glob("outputs/model_*/cnn_int8_ptq.tflite"), reverse=True)
         if p.with_name("report.txt").is_file()), None,
    )
    if model is None or not model.is_file():
        parser.error("Provide an INT8 TFLite export with --model.")
    try:
        normalization = background_stress.read_normalization(args.report or model.with_name("report.txt"))
        classifier = Int8Classifier(model, normalization)
        print(f"Using {model}")
        show_live(classifier, sd, device)
    except sd.PortAudioError as exc:
        parser.error(f"Could not open the microphone: {exc}. Check macOS microphone access or use --list-devices.")
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
