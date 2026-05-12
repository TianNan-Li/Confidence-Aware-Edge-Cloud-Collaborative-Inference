#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


METHODS = [
    {
        "label": "Edge-only",
        "scenario": "edge-only",
        "marker": "o",
        "linestyle": "-",
    },
    {
        "label": "Cloud-only",
        "scenario": "all-cloud",
        "marker": "^",
        "linestyle": "-",
    },
    {
        "label": "Fixed threshold",
        "scenario": "collab-async",
        "threshold": 0.98,
        "adaptive": False,
        "marker": "s",
        "linestyle": "-",
    },
    {
        "label": "Adaptive budget",
        "scenario": "collab-async",
        "adaptive": True,
        "target_cloud_ratio": 0.15,
        "marker": "v",
        "linestyle": "-",
    },
]


def read_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def as_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def is_single_snr(row):
    return row.get("radioml_snr_min") == row.get("radioml_snr_max")


def match_method(row, method):
    if row.get("dataset_type") != "radioml":
        return False
    if row.get("edge_model_name") != "real_cnn1d_radioml":
        return False
    if row.get("normalize_iq") not in ("True", "true", True):
        return False
    if not is_single_snr(row):
        return False
    if row.get("scenario") != method["scenario"]:
        return False
    if "adaptive" in method:
        adaptive = row.get("adaptive_threshold", "").lower() == "true"
        if adaptive != method["adaptive"]:
            return False
    if "threshold" in method:
        if abs(as_float(row.get("threshold"), -1.0) - method["threshold"]) > 1e-6:
            return False
    if "target_cloud_ratio" in method:
        if abs(as_float(row.get("target_cloud_ratio"), -1.0) - method["target_cloud_ratio"]) > 1e-6:
            return False
    return True


def collect_series(rows, method):
    points = {}
    for row in rows:
        if not match_method(row, method):
            continue
        snr = as_float(row.get("radioml_snr_min"))
        acc = as_float(row.get("overall_accuracy"))
        if snr is None or acc is None:
            continue
        current = points.get(snr)
        if current is None or acc > current:
            points[snr] = acc
    return sorted(points.items())


def plot(rows, output):
    plt.figure(figsize=(6.0, 4.0))
    plotted = 0
    for method in METHODS:
        series = collect_series(rows, method)
        if not series:
            continue
        x = [p[0] for p in series]
        y = [p[1] / 100.0 for p in series]
        plt.plot(
            x,
            y,
            marker=method["marker"],
            linestyle=method["linestyle"],
            linewidth=1.8,
            markersize=5,
            label=method["label"],
        )
        plotted += 1

    if plotted == 0:
        raise SystemExit("No single-SNR RadioML runs found in the summary CSV.")

    plt.xlabel("SNR/dB")
    plt.ylabel("Classification Accuracy")
    plt.ylim(0.90, 0.97)
    plt.xticks(list(range(10, 20, 2)))
    plt.yticks([0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97])
    plt.grid(True, linestyle="-", linewidth=0.55, alpha=0.65)
    plt.legend(loc="lower left", frameon=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot RadioML accuracy versus SNR curves.")
    parser.add_argument("--summary", default="real_deploy_summary.csv")
    parser.add_argument("--output", default="paper_figures/radioml_accuracy_vs_snr.png")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plot(read_rows(args.summary), output)
    print(f"Saved to {output.resolve()}")


if __name__ == "__main__":
    main()
