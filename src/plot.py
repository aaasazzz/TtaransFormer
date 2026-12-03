"""Create a test MAE comparison and a station forecast plot from an experiment."""

import argparse
import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


METHODS = {
    "persistence": ("Last observed count", "#687687"),
    "without_asos": ("Transformer without ASOS", "#28669a"),
    "with_asos": ("Transformer with ASOS", "#16907b"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--station", default="00102")
    parser.add_argument("--start", type=datetime.fromisoformat, default=datetime(2025, 6, 2))
    args = parser.parse_args()
    directory = args.directory
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    end = args.start + timedelta(days=7)
    with gzip.open(directory / "predictions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if row["station_no"] == args.station and args.start <= datetime.fromisoformat(row["datetime"]) < end
        ]
    if not rows:
        parser.error("No predictions match the selected station and week.")
    fig, ax = plt.subplots(figsize=(8.5, 3.7), layout="constrained")
    items = list(METHODS.items())
    bars = ax.barh([label for _, (label, _) in items], [metrics["mae"][key] for key, _ in items],
                   color=[color for _, (_, color) in items], height=0.48)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.4f", padding=5)
    ax.set_xlim(0, max(metrics["mae"].values()) * 1.18)
    ax.set_xlabel("Mean absolute error (bikes)")
    ax.set_title(f"2025 test · {metrics['eligible_test_windows']:,} forecasts / {metrics['test_station_count']} stations",
                 loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(directory / "mae.png", dpi=160)
    plt.close(fig)

    by_hour = {datetime.fromisoformat(row["datetime"]): row for row in rows}
    hours = [args.start + timedelta(hours=index) for index in range(24 * 7)]
    fig, ax = plt.subplots(figsize=(11, 4.1), layout="constrained")
    for key, (label, color) in METHODS.items():
        values = [float(by_hour[h][key]) if h in by_hour else float("nan") for h in hours]
        ax.plot(hours, values, label=label, color=color, linewidth=1.3, alpha=0.86)
    actual = [float(by_hour[h]["actual"]) if h in by_hour else float("nan") for h in hours]
    ax.plot(hours, actual, label="Observed", color="#151f2d", linewidth=1.85)
    ax.set_title(f"One-hour-ahead inventory · station {args.station}", loc="left")
    ax.set_ylabel("Available bikes")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2)
    fig.savefig(directory / "forecast.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
