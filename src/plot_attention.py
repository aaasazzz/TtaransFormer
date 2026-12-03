"""Visualize the final history position's temporal attention in the ASOS-free model."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import HOUR, SEED, VALIDATION_END, WindowData, complete_windows, keras, select_period


def plot_attention(path, series, example_scores, mean_scores, station, target, sample_count):
    lags = np.arange(-len(series), 0)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 7), layout="constrained",
                             gridspec_kw={"height_ratios": [1.4, 1, 2]})
    stock, example, average = axes
    fig.suptitle("Which past hours receive attention?", fontsize=17, fontweight="bold")
    stock.plot(lags, series, color="#176b75", linewidth=1.5)
    stock.set_title(f"Example · station {station} · forecast for {target:%Y-%m-%d %H:%M} KST",
                    loc="left")
    stock.set_ylabel("Bikes available")
    stock.grid(axis="y", alpha=0.25)

    heatmap = example.imshow(example_scores * 100, cmap="viridis", aspect="auto",
                             extent=(lags[0] - 0.5, -0.5, len(example_scores) + 0.5, 0.5),
                             interpolation="nearest", vmin=0)
    example.set_yticks(np.arange(1, len(example_scores) + 1),
                       [f"Head {head + 1}" for head in range(len(example_scores))])
    example.set_title("Example · attention weights from the latest input hour", loc="left")
    fig.colorbar(heatmap, ax=example, location="right", label="Attention (%)")

    for head, scores in enumerate(mean_scores, start=1):
        average.plot(lags, scores * 100, label=f"Head {head}", linewidth=1.5)
    average.axhline(100 / len(lags), color="#6b7280", linestyle="--", linewidth=1,
                    label="Equal weight per hour")
    average.set_title(f"Mean attention · {sample_count:,} sampled 2025 test forecasts", loc="left")
    average.set_ylabel("Attention (%)")
    average.set_xlabel("Hours before the forecast target")
    average.set_xticks([*range(lags[0], -1, 24), -1])
    average.set_xlim(lags[0] - 0.5, -0.5)
    average.grid(axis="y", alpha=0.25)
    average.legend(frameon=False, loc="upper left", ncols=3)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def load_attention(directory, raw, fit_stop, lookback, use_weather):
    data = WindowData(raw, fit_stop, lookback, batch=64, use_weather=use_weather)
    name = "with_asos" if use_weather else "without_asos"
    with np.load(directory / f"{name}_inputs.npz") as saved:
        np.testing.assert_array_equal(saved["station_no"], raw["station_no"])
        for key, values in data.normalization.items():
            np.testing.assert_allclose(saved[key], values)
    model = keras.models.load_model(directory / f"{name}.keras", compile=False)
    attention = next(layer for layer in model.layers if isinstance(layer, keras.layers.MultiHeadAttention))
    history_encoder = keras.Model(model.inputs[0], attention.input[0])
    return data, history_encoder, attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/hourly.npz"))
    parser.add_argument("--experiment", type=Path, default=Path("outputs/mapo"))
    parser.add_argument("--station", default="00102")
    parser.add_argument("--target", type=datetime.fromisoformat, default=datetime(2025, 6, 4, 9))
    parser.add_argument("--sample-size", type=int, default=2048)
    args = parser.parse_args()
    if args.sample_size < 1 or args.target.tzinfo is not None:
        parser.error("Use a positive sample size and a target in local time without a UTC offset.")

    with np.load(args.input) as archive:
        raw = dict(archive)
    metrics = json.loads((args.experiment / "metrics.json").read_text(encoding="utf-8"))
    lookback = metrics["best"]["lookback"]
    start = datetime.fromisoformat(raw["start"].item())
    fit_stop = (VALIDATION_END - start) // HOUR
    windows = complete_windows(raw["bike"], raw["weather"], lookback)
    trained = np.unique(select_period(windows, 0, fit_stop)[:, 0])
    test = select_period(windows, fit_stop, raw["bike"].shape[1], trained)
    if len(test) != metrics["eligible_test_windows"]:
        parser.error("The input does not match the experiment's test sample count.")
    station_rows = test[raw["station_no"][test[:, 0]] == args.station]
    if not len(station_rows):
        parser.error("No eligible test targets for the selected station.")
    target_index = (args.target - start) // HOUR
    example = station_rows[np.argmin(np.abs(station_rows[:, 1] - target_index))]
    rng = np.random.default_rng(SEED)
    subset = test[rng.choice(len(test), size=min(args.sample_size, len(test)), replace=False)]

    data, history_encoder, attention = load_attention(args.experiment, raw, fit_stop, lookback, False)

    def attention_scores(history):
        encoded = history_encoder(history, training=False)
        # The regression head consumes the encoder output at the last history position.
        _, scores = attention(encoded[:, -1:, :], encoded, return_attention_scores=True, training=False)
        return np.asarray(scores[:, :, 0, :])

    (example_inputs, _), = data.dataset(example[None, :])
    history = example_inputs[0]
    example_scores = attention_scores(history)[0]
    encoded = history_encoder(history, training=False)
    _, all_scores = attention(encoded, encoded, return_attention_scores=True, training=False)
    np.testing.assert_allclose(example_scores, all_scores[0, :, -1, :], atol=1e-6)

    scores = np.concatenate([attention_scores(inputs[0]) for inputs, _ in data.dataset(subset)])
    np.testing.assert_allclose(scores.sum(axis=-1), 1.0, atol=1e-5)
    mean_scores = scores.mean(axis=0)
    station, index = example
    target = start + int(index) * HOUR
    path = args.experiment / "attention.png"
    plot_attention(path, raw["bike"][station, index - lookback:index], example_scores,
                   mean_scores, args.station, target, len(scores))
    for head, weights in enumerate(mean_scores, start=1):
        print(f"Head {head}: peak at {lookback - weights.argmax()} hours before target; "
              f"last 24 hours receive {weights[-24:].sum():.1%} of mean attention")
    print(f"{path}: {len(scores)} test windows, {len(np.unique(subset[:, 0]))} stations; "
          f"example {args.station} / {target:%Y-%m-%d %H:%M}")


if __name__ == "__main__":
    main()
