"""Compare temporal attention in the two 168-hour inventory models."""

import argparse
from datetime import datetime
from html import escape
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from plot_attention import load_attention
from train import HOUR, SEED, VALIDATION_END, complete_windows, select_period


HOURS_PER_DAY = 24
BACKGROUND = "#101822"
TEXT = "#e6effb"
ACCENT = "#ffe199"
MODEL_NAMES = ("Without ASOS", "With ASOS")


def mean_attention(data, encoder, attention, windows, bins):
    total = 0
    for (history, *_), _ in data.dataset(windows):
        encoded = encoder(history, training=False)
        _, scores = attention(encoded, encoded, return_attention_scores=True, training=False)
        scores = np.asarray(scores)
        by_key_day = scores.reshape(*scores.shape[:-1], bins, HOURS_PER_DAY).sum(axis=-1)
        last_query = by_key_day[:, :, -1:, :]
        by_day = by_key_day.reshape(scores.shape[0], scores.shape[1], bins, HOURS_PER_DAY, bins)
        grouped = np.concatenate((by_day.mean(axis=3), last_query), axis=2)
        total += grouped.sum(axis=0, dtype=np.float64)
    result = total / len(windows)
    np.testing.assert_allclose(result.sum(axis=-1), 1, atol=1e-6)
    return result * 100


def plot_comparison(path, matrices, labels, sample_count, station_count):
    bins = len(labels)
    uniform = 100 / bins
    spread = np.max(np.abs(matrices - uniform))
    norm = TwoSlopeNorm(vmin=uniform - spread, vcenter=uniform, vmax=uniform + spread)
    with plt.rc_context({"figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND,
                         "axes.labelcolor": TEXT, "axes.edgecolor": BACKGROUND,
                         "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT}):
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 10.6), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.17, right=0.86, top=0.83, bottom=0.15, hspace=0.35, wspace=0.27)
        fig.text(0.08, 0.95, "How the 168-hour models use past time blocks",
                 fontsize=20, fontweight="bold")
        fig.text(0.08, 0.917,
                 f"2025 test set · Same {sample_count:,} forecasts across {station_count} stations")
        fig.text(0.08, 0.887,
                 "Columns sum attention within each 24-hour block. Rows average queries within each block.")
        for model, row in enumerate(axes):
            for head, ax in enumerate(row):
                matrix = matrices[model, head]
                im = ax.imshow(matrix, cmap="RdBu", norm=norm, interpolation="nearest", aspect="auto")
                ax.set_title(f'{"Without ASOS" if model == 0 else "With ASOS"} · Head {head + 1}',
                             loc="left", fontsize=12, fontweight="bold", pad=17)
                ax.set_xticks(np.arange(bins), labels, fontsize=8, rotation=42, ha="right",
                              rotation_mode="anchor")
                ax.set_yticks(np.arange(bins + 1), [*labels, "Final input (−1h)"], fontsize=9)
                ax.tick_params(length=0, labelbottom=True)
                for query, values in enumerate(matrix):
                    for key, value in enumerate(values):
                        color = "white" if abs(value - uniform) > 0.58 * spread else "#122034"
                        ax.text(key, query, f"{value:.2f}", ha="center", va="center",
                                fontsize=8.5, color=color, fontweight="bold" if query == bins else "normal")
                ax.add_patch(Rectangle((-0.5, bins - 0.5), bins, 1, fill=False, edgecolor=ACCENT,
                                       linewidth=2, clip_on=False))
                if head == 0:
                    ax.set_ylabel("Query time block (hours before forecast)")
                if model == 1:
                    ax.set_xlabel("Referenced time block (hours before forecast)")
        cax = fig.add_axes([0.89, 0.40, 0.016, 0.22])
        colorbar = fig.colorbar(im, cax=cax)
        colorbar.set_label("Attention weight (%)")
        fig.text(0.08, 0.039,
                 "Outlined row: final input query used by the forecast. Neutral color: an even 14.3% per block.",
                 color=ACCENT)
        fig.savefig(path, dpi=175)
        plt.close(fig)


def export_inspectus(path, matrices, labels, sample_count, station_count):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    import inspectus

    InteractiveShell.instance()
    short_labels = [f"D−{day}" for day in range(len(labels), 0, -1)]
    charts = []
    for index, matrix in enumerate(matrices.reshape(-1, *matrices.shape[-2:])):
        with capture_output() as output:
            inspectus.attention(matrix / 100, [*short_labels, "−1h"], short_labels,
                                chart_types=["attention_matrix"])
        assets, chart = [item.data["text/html"] for item in output.outputs]
        hidden = "" if index == 0 else " hidden"
        charts.append(f'<div class="chart" data-chart="{index}"{hidden}>{chart}</div>')
    template = Path(__file__).with_name("inspectus_view.html.template").read_text(encoding="utf-8")
    page = (template.replace("{{sampling}}", escape(f"2025년 테스트 · {station_count}개 대여소 · 동일 표본 {sample_count:,}건"))
            .replace("{{data}}", json.dumps({"matrices": matrices.tolist(), "ranges": labels}))
            .replace("{{assets}}", assets)
            .replace("{{charts}}", "".join(charts)))
    path.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/hourly.npz"))
    parser.add_argument("--experiment", type=Path, default=Path("outputs/mapo"))
    parser.add_argument("--sample-size", type=int, default=2048)
    parser.add_argument("--inspectus", action="store_true",
                        help="Also export an offline interactive HTML file (requires inspectus and ipython).")
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("The sample size must be positive.")
    with np.load(args.input) as archive:
        raw = dict(archive)
    metrics = json.loads((args.experiment / "metrics.json").read_text(encoding="utf-8"))
    lookback = metrics["best"]["lookback"]
    if lookback != 7 * HOURS_PER_DAY:
        parser.error("This comparison requires the 168-hour experiment.")
    fit_stop = (VALIDATION_END - datetime.fromisoformat(raw["start"].item())) // HOUR
    windows = complete_windows(raw["bike"], raw["weather"], lookback)
    trained = np.unique(select_period(windows, 0, fit_stop)[:, 0])
    test = select_period(windows, fit_stop, raw["bike"].shape[1], trained)
    if not len(test) or len(test) != metrics["eligible_test_windows"]:
        parser.error("The input does not match the experiment's test sample count.")
    rng = np.random.default_rng(SEED)
    subset = test[rng.choice(len(test), size=min(args.sample_size, len(test)), replace=False)]
    bins = lookback // HOURS_PER_DAY
    matrices = np.stack([
        mean_attention(*load_attention(args.experiment, raw, fit_stop, lookback, use_weather), subset, bins)
        for use_weather in (False, True)
    ])
    labels = [f"−{lag}…−{lag - 23}" for lag in range(lookback, 0, -HOURS_PER_DAY)]
    station_count = len(np.unique(subset[:, 0]))
    path = args.experiment / "course_attention_comparison.png"
    plot_comparison(path, matrices, labels, len(subset), station_count)
    for name, model in zip(MODEL_NAMES, matrices):
        for head, matrix in enumerate(model, start=1):
            final = matrix[-1]
            print(f"{name} / head {head}: peak block {labels[final.argmax()]} ({final.max():.2f}%); "
                  f"most recent block {final[-1]:.2f}%")
    print(f"{path} · {len(subset)} forecasts across {station_count} stations")
    if args.inspectus:
        html = args.experiment / "course_attention_inspectus.html"
        export_inspectus(html, matrices, labels, len(subset), station_count)
        print(html)


if __name__ == "__main__":
    main()
