#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = EXPERIMENT_ROOT / "tables" / "collected_results.csv"
DEFAULT_OUT = EXPERIMENT_ROOT / "tables" / "paper_tables.md"


def read_rows(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(value, digits=3):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return ""


def pct(value, digits=2):
    try:
        return f"{float(value) * 100:.{digits}f}"
    except (TypeError, ValueError):
        return ""


def table_main(rows):
    selected = [r for r in rows if r["experiment_name"].startswith("main_")]
    lines = [
        "## Main Results",
        "",
        "| Dataset | Experiment | Edge-only Acc (%) | Cloud-only Acc (%) | Overall Acc (%) | Cloud Ratio (%) | Latency (ms/sample) | Speedup vs Cloud |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in selected:
        lines.append(
            "| {dataset} | {exp} | {edge_alone} | {cloud_alone} | {overall} | {cloud_ratio} | {latency} | {speedup} |".format(
                dataset=r["dataset"],
                exp=r["experiment_name"],
                edge_alone=fnum(r["edge_alone_accuracy"], 2),
                cloud_alone=fnum(r["cloud_alone_accuracy"], 2),
                overall=fnum(r["overall_accuracy"], 2),
                cloud_ratio=pct(r["cloud_ratio"], 2),
                latency=fnum(r["avg_per_sample_latency_ms"], 4),
                speedup=fnum(r["speedup_ratio"], 2),
            )
        )
    return lines


def table_ablation(rows):
    selected = [r for r in rows if r["experiment_name"].startswith("ablation_")]
    lines = [
        "## Ablation Study",
        "",
        "| Dataset | Variant | Overall Acc (%) | Cloud Ratio (%) | Latency (ms/sample) | Pipeline Speedup |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in selected:
        lines.append(
            "| {dataset} | {exp} | {overall} | {cloud_ratio} | {latency} | {pipeline} |".format(
                dataset=r["dataset"],
                exp=r["experiment_name"],
                overall=fnum(r["overall_accuracy"], 2),
                cloud_ratio=pct(r["cloud_ratio"], 2),
                latency=fnum(r["avg_per_sample_latency_ms"], 4),
                pipeline=fnum(r["pipeline_speedup"], 2),
            )
        )
    return lines


def table_threshold(rows):
    selected = [r for r in rows if r["experiment_name"].startswith("threshold_")]
    grouped = defaultdict(list)
    for r in selected:
        grouped[r["dataset"]].append(r)

    lines = ["## Threshold Sensitivity", ""]
    for dataset, items in grouped.items():
        lines.extend([
            f"### {dataset}",
            "",
            "| Threshold | Overall Acc (%) | Cloud Ratio (%) | Latency (ms/sample) |",
            "|---:|---:|---:|---:|",
        ])
        for r in sorted(items, key=lambda x: float(x["threshold"] or 0)):
            lines.append(
                "| {threshold} | {overall} | {cloud_ratio} | {latency} |".format(
                    threshold=fnum(r["threshold"], 2),
                    overall=fnum(r["overall_accuracy"], 2),
                    cloud_ratio=pct(r["cloud_ratio"], 2),
                    latency=fnum(r["avg_per_sample_latency_ms"], 4),
                )
            )
        lines.append("")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    rows = read_rows(Path(args.csv))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = ["# Paper Tables", ""]
    lines.extend(table_main(rows))
    lines.append("")
    lines.extend(table_ablation(rows))
    lines.append("")
    lines.extend(table_threshold(rows))
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote paper tables to {out}")


if __name__ == "__main__":
    main()

