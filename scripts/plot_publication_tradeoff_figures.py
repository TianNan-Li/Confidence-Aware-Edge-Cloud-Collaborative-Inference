#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TRADEOFF_RUNS = [
    ("Edge-only", "real_deploy_results_radioml_retrained_realcnn_snr10_18_edgeonly_wireless"),
    ("Adaptive 5%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr005_wireless"),
    ("Adaptive 10%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr010_wireless"),
    ("Adaptive 15%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr015_wireless"),
    ("Adaptive 20%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr020_wireless"),
    ("Fixed T=0.95", "real_deploy_results_radioml_retrained_realcnn_snr10_18_flush032_t095_wireless"),
    ("All-cloud", "real_deploy_results_radioml_retrained_realcnn_snr10_18_allcloud_wireless"),
]

ADAPTIVE_RUNS = [
    ("5%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr005_wireless"),
    ("10%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr010_wireless"),
    ("15%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr015_wireless"),
    ("20%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr020_wireless"),
]

FIXED_THRESHOLD_RUNS = [
    ("0.60", "real_deploy_results_radioml_retrained_realcnn_snr10_18_t060_async32_wireless"),
    ("0.70", "real_deploy_results_radioml_retrained_realcnn_snr10_18_t070_async32_wireless"),
    ("0.80", "real_deploy_results_radioml_retrained_realcnn_snr10_18_t080_async32_wireless"),
    ("0.90", "real_deploy_results_radioml_retrained_realcnn_snr10_18_t090_async32_wireless"),
    ("0.95", "real_deploy_results_radioml_retrained_realcnn_snr10_18_flush032_t095_wireless"),
    ("0.98", "real_deploy_results_radioml_retrained_realcnn_snr10_18_t098_async32_wireless"),
]

ROUTING_ABLATION_RUNS = [
    ("Random", "real_deploy_results_radioml_retrained_realcnn_snr10_18_random015_wireless"),
    ("Low-conf.", "real_deploy_results_radioml_retrained_realcnn_snr10_18_lowconf015_wireless"),
    ("Adaptive", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr015_wireless"),
]

FLUSH_SIZE_RUNS = [
    ("1", "real_deploy_results_radioml_retrained_realcnn_snr10_18_flush001_t095_wireless"),
    ("8", "real_deploy_results_radioml_retrained_realcnn_snr10_18_flush008_t095_wireless"),
    ("16", "real_deploy_results_radioml_retrained_realcnn_snr10_18_flush016_t095_wireless"),
    ("32", "real_deploy_results_radioml_retrained_realcnn_snr10_18_flush032_t095_wireless"),
    ("64", "real_deploy_results_radioml_retrained_realcnn_snr10_18_flush064_t095_wireless"),
]


def read_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def as_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_row(by_name, run_name):
    row = by_name.get(run_name)
    if row is None:
        raise KeyError(f"Missing run in summary: {run_name}")
    return row


def point_from_row(label, row):
    return {
        "label": label,
        "cloud_ratio": as_float(row.get("cloud_ratio")) * 100.0,
        "accuracy": as_float(row.get("overall_accuracy")),
        "latency": as_float(row.get("avg_latency_ms_per_sample")),
    }


def build_points(by_name, runs):
    return [point_from_row(label, get_row(by_name, run_name)) for label, run_name in runs]


def plot_tradeoff(by_name, output):
    points = build_points(by_name, TRADEOFF_RUNS)
    by_label = {p["label"]: p for p in points}
    adaptive_points = [
        by_label["Adaptive 5%"],
        by_label["Adaptive 10%"],
        by_label["Adaptive 15%"],
        by_label["Adaptive 20%"],
    ]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    ax.plot(
        [p["latency"] for p in adaptive_points],
        [p["accuracy"] for p in adaptive_points],
        "-o",
        color="#1f77b4",
        linewidth=2.1,
        markersize=6.5,
        markeredgecolor="black",
        markeredgewidth=0.6,
        label="Adaptive budget",
        zorder=3,
    )

    adaptive_offsets = {
        "Adaptive 5%": (-8, -16),
        "Adaptive 10%": (12, 9),
        "Adaptive 15%": (12, -14),
        "Adaptive 20%": (8, 10),
    }
    for p in adaptive_points:
        dx, dy = adaptive_offsets[p["label"]]
        ax.annotate(
            p["label"].replace("Adaptive ", ""),
            (p["latency"], p["accuracy"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7,
            color="#1f77b4",
            ha="center",
            va="center",
            annotation_clip=False,
        )

    key_points = [
        ("Edge-only", "s", "#7f7f7f", "Edge-only"),
        ("Fixed T=0.95", "D", "#ff7f0e", "Fixed threshold"),
        ("All-cloud", "*", "#d62728", "All-cloud"),
    ]
    for label, marker, color, legend_label in key_points:
        p = by_label[label]
        ax.scatter(
            p["latency"],
            p["accuracy"],
            marker=marker,
            s=110 if marker != "*" else 150,
            color=color,
            edgecolors="black",
            linewidths=0.7,
            label=legend_label,
            zorder=4,
        )

    label_offsets = {
        "Edge-only": (12, -12, "left"),
        "Fixed T=0.95": (10, 12, "left"),
        "All-cloud": (-10, -15, "right"),
    }
    for label in label_offsets:
        p = by_label[label]
        dx, dy, ha = label_offsets[label]
        ax.annotate(
            label,
            (p["latency"], p["accuracy"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7,
            ha=ha,
            va="center",
            annotation_clip=False,
        )

    ax.set_xlabel("Latency (ms/sample)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(0, max(p["latency"] for p in points) * 1.08)
    ax.set_ylim(min(p["accuracy"] for p in points) - 0.35, max(p["accuracy"] for p in points) + 0.35)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_adaptive_budget(by_name, output):
    points = build_points(by_name, ADAPTIVE_RUNS)

    fig, ax1 = plt.subplots(figsize=(6.2, 3.8))
    x = [p["cloud_ratio"] for p in points]
    acc = [p["accuracy"] for p in points]
    lat = [p["latency"] for p in points]

    ax1.plot(x, acc, marker="o", linewidth=2.2, color="#1f77b4", label="Accuracy")
    for p in points:
        ax1.annotate(p["label"], (p["cloud_ratio"], p["accuracy"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7)
    ax1.set_xlabel("Actual cloud ratio (%)")
    ax1.set_ylabel("Accuracy (%)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)

    ax2 = ax1.twinx()
    ax2.plot(x, lat, marker="s", linewidth=2.0, color="#d62728", label="Latency")
    ax2.set_ylabel("Latency (ms/sample)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fixed_threshold_curve(by_name, output):
    points = build_points(by_name, FIXED_THRESHOLD_RUNS)

    fig, ax1 = plt.subplots(figsize=(6.2, 3.8))
    x = [p["cloud_ratio"] for p in points]
    acc = [p["accuracy"] for p in points]
    lat = [p["latency"] for p in points]

    ax1.plot(x, acc, marker="o", linewidth=2.2, color="#2ca02c", label="Accuracy")
    for p in points:
        ax1.annotate(p["label"], (p["cloud_ratio"], p["accuracy"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7)
    ax1.set_xlabel("Cloud ratio (%)")
    ax1.set_ylabel("Accuracy (%)", color="#2ca02c")
    ax1.tick_params(axis="y", labelcolor="#2ca02c")
    ax1.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)

    ax2 = ax1.twinx()
    ax2.plot(x, lat, marker="s", linewidth=2.0, color="#9467bd", label="Latency")
    ax2.set_ylabel("Latency (ms/sample)", color="#9467bd")
    ax2.tick_params(axis="y", labelcolor="#9467bd")

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_summary(by_name, output):
    flush_points = build_points(by_name, FLUSH_SIZE_RUNS)

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    flush_sizes = [int(p["label"]) for p in flush_points]
    latencies = [p["latency"] for p in flush_points]
    requests = [
        int(as_float(get_row(by_name, run_name).get("cloud_http_requests")))
        for _, run_name in FLUSH_SIZE_RUNS
    ]
    ax.plot(
        flush_sizes,
        latencies,
        marker="o",
        color="#1f77b4",
        linewidth=2.0,
        markersize=5.5,
        markeredgecolor="black",
        markeredgewidth=0.6,
    )
    for size, latency, request_count in zip(flush_sizes, latencies, requests):
        ax.annotate(
            f"{request_count} req.",
            (size, latency),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=6.8,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(flush_sizes)
    ax.set_xticklabels([str(s) for s in flush_sizes])
    ax.set_xlabel("Cloud buffer size $B_c$")
    ax.set_ylabel("Latency (ms/sample)")
    ax.set_ylim(0.45, max(latencies) + 0.28)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Create publication-ready wireless deployment figures.")
    parser.add_argument("--summary", default="real_deploy_summary.csv")
    parser.add_argument("--out_dir", default="paper_figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.summary)
    by_name = {row.get("run_name"): row for row in rows}

    plot_tradeoff(by_name, out_dir / "wireless_accuracy_latency_tradeoff_scatter.png")
    plot_adaptive_budget(by_name, out_dir / "wireless_adaptive_budget_curve.png")
    plot_fixed_threshold_curve(by_name, out_dir / "wireless_fixed_threshold_curve.png")
    plot_ablation_summary(by_name, out_dir / "wireless_ablation_summary.png")
    print(f"Saved figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
