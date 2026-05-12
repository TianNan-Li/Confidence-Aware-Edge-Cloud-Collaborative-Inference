#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


SERIES = [
    {
        "name": "RadioML primary",
        "dataset_type": "radioml",
        "edge_model_name": "real_cnn1d_radioml",
        "snr_min": "10",
        "snr_max": "18",
        "marker": "o",
    },
    {
        "name": "RadioML ResNet20 edge",
        "dataset_type": "radioml",
        "edge_model_name": "real_resnet20_radioml",
        "snr_min": "10",
        "snr_max": "18",
        "marker": "s",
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


def filter_series(rows, spec):
    out = []
    for row in rows:
        if row.get("scenario") != "collab-async":
            continue
        if row.get("adaptive_threshold", "").lower() == "true":
            continue
        if row.get("offload_policy") not in ("", "confidence_threshold"):
            continue
        if row.get("dataset_type") != spec["dataset_type"]:
            continue
        if row.get("edge_model_name") != spec["edge_model_name"]:
            continue
        if row.get("radioml_snr_min") != spec["snr_min"] or row.get("radioml_snr_max") != spec["snr_max"]:
            continue
        threshold = as_float(row.get("threshold"))
        if threshold is None or threshold <= 0 or threshold > 1:
            continue
        out.append(row)
    out.sort(key=lambda row: as_float(row.get("threshold"), 0))
    return out


def plot_metric(rows, output, metric, ylabel, scale=1.0):
    plt.figure(figsize=(6.4, 4.0))
    for spec in SERIES:
        series = filter_series(rows, spec)
        if not series:
            continue
        x = [as_float(row["threshold"]) for row in series]
        y = [as_float(row[metric], 0.0) * scale for row in series]
        plt.plot(x, y, marker=spec["marker"], linewidth=2, label=spec["name"])

    plt.xlabel("Confidence threshold")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()


def plot_tradeoff_panel(rows, spec, output):
    series = filter_series(rows, spec)
    if not series:
        return

    x = [as_float(row["threshold"]) for row in series]
    metrics = [
        ("overall_accuracy", "Accuracy (%)", 1.0),
        ("cloud_ratio", "Cloud ratio (%)", 100.0),
        ("avg_latency_ms_per_sample", "Latency (ms/sample)", 1.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0))
    for ax, (metric, ylabel, scale) in zip(axes, metrics):
        y = [as_float(row[metric], 0.0) * scale for row in series]
        ax.plot(x, y, marker=spec["marker"], linewidth=2.2, color="#1f77b4")
        ax.set_xlabel("Threshold")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)
        ax.tick_params(axis="both", labelsize=8)
    fig.suptitle(spec["name"], fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(output, dpi=300)
    plt.close(fig)


def plot_accuracy_cloud_pareto(rows, output):
    plt.figure(figsize=(6.2, 4.0))
    label_thresholds = {
        "RadioML primary": {0.5, 0.7, 0.9, 0.98},
        "RadioML ResNet20 edge": {0.9, 0.98, 0.995},
    }
    label_offsets = {
        "RadioML primary": [(6, -12), (6, 6), (6, 8), (6, 8)],
        "RadioML ResNet20 edge": [(6, 6), (6, 6), (6, 2)],
    }
    for spec in SERIES:
        series = filter_series(rows, spec)
        if not series:
            continue
        x = [as_float(row["cloud_ratio"], 0.0) * 100 for row in series]
        y = [as_float(row["overall_accuracy"], 0.0) for row in series]
        labels = [as_float(row["threshold"], 0.0) for row in series]
        plt.plot(x, y, marker=spec["marker"], linewidth=2.4, markersize=6, label=spec["name"])
        offset_idx = 0
        for xi, yi, threshold in zip(x, y, labels):
            if threshold not in label_thresholds.get(spec["name"], set()):
                continue
            offsets = label_offsets.get(spec["name"], [(5, 5)])
            offset = offsets[min(offset_idx, len(offsets) - 1)]
            offset_idx += 1
            plt.annotate(
                f"$T={threshold:g}$",
                (xi, yi),
                textcoords="offset points",
                xytext=offset,
                fontsize=7,
            )

    plt.xlabel("Cloud offloading ratio (%)")
    plt.ylabel("Accuracy (%)")
    plt.xlim(left=-2)
    plt.ylim(80.5, 94.5)
    plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()


def plot_offloading_policy_ablation(rows, output):
    selected_names = [
        "real_deploy_results_radioml_realcnn1d_snr10_18_random015",
        "real_deploy_results_radioml_realcnn1d_snr10_18_lowconf015",
        "real_deploy_results_radioml_realcnn1d_snr10_18_adaptive_cr015",
    ]
    labels = ["Random", "Low-conf.", "Adaptive"]
    selected = []
    by_name = {row.get("run_name"): row for row in rows}
    for name in selected_names:
        if name in by_name:
            selected.append(by_name[name])
    if len(selected) != len(selected_names):
        return

    cloud = [as_float(row.get("cloud_ratio"), 0.0) * 100 for row in selected]
    accuracy = [as_float(row.get("overall_accuracy"), 0.0) for row in selected]
    latency = [as_float(row.get("avg_latency_ms_per_sample"), 0.0) for row in selected]

    x = range(len(labels))
    fig, ax1 = plt.subplots(figsize=(6.2, 3.7))
    bars = ax1.bar(x, accuracy, width=0.55, color="#4c78a8", label="Accuracy")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(92.0, 93.4)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels)
    ax1.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.55)

    ax2 = ax1.twinx()
    ax2.plot(x, cloud, marker="o", linewidth=2.2, color="#f58518", label="Cloud ratio")
    ax2.plot(x, latency, marker="s", linewidth=2.2, color="#54a24b", label="Latency")
    ax2.set_ylabel("Cloud ratio (%) / latency (ms)")
    ax2.set_ylim(0, max(cloud) + 4)

    for bar, value in zip(bars, accuracy):
        ax1.annotate(
            f"{value:.2f}",
            (bar.get_x() + bar.get_width() / 2, value),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8,
        )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot threshold curves from real deployment summary CSV.")
    parser.add_argument("--summary", default="real_deploy_summary.csv")
    parser.add_argument("--out_dir", default="paper_figures")
    args = parser.parse_args()

    rows = read_rows(args.summary)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_metric(rows, out_dir / "threshold_accuracy.png", "overall_accuracy", "Accuracy (%)")
    plot_metric(rows, out_dir / "threshold_cloud_ratio.png", "cloud_ratio", "Cloud ratio (%)", scale=100.0)
    plot_metric(rows, out_dir / "threshold_latency.png", "avg_latency_ms_per_sample", "Latency (ms/sample)")
    plot_tradeoff_panel(rows, SERIES[0], out_dir / "threshold_tradeoff_radioml_strong.png")
    plot_tradeoff_panel(rows, SERIES[1], out_dir / "threshold_tradeoff_radioml_resnet20.png")
    plot_accuracy_cloud_pareto(rows, out_dir / "accuracy_cloud_pareto.png")
    plot_offloading_policy_ablation(rows, out_dir / "offloading_policy_ablation.png")
    print(f"Saved figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
