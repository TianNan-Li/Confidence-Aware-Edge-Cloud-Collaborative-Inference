#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


MAIN_ROWS = [
    (
        "RadioML wireless",
        "RealCNN1D / ComplexCNN1D",
        "Edge-only",
        "real_deploy_results_radioml_retrained_realcnn_snr10_18_edgeonly_wireless",
        None,
        "0",
    ),
    (
        "RadioML wireless",
        "RealCNN1D / ComplexCNN1D",
        "Adaptive budget",
        "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr015_wireless",
        None,
        "0.15 target",
    ),
    (
        "RadioML wireless",
        "RealCNN1D / ComplexCNN1D",
        "Fixed threshold",
        "real_deploy_results_radioml_retrained_realcnn_snr10_18_flush032_t095_wireless",
        None,
        "0.95",
    ),
    (
        "RadioML wireless",
        "RealCNN1D / ComplexCNN1D",
        "All-cloud",
        "real_deploy_results_radioml_retrained_realcnn_snr10_18_allcloud_wireless",
        None,
        "1.01",
    ),
    (
        "Link11 wireless",
        "RealResNet20 / ComplexResNet50",
        "Edge-only",
        "real_deploy_results_link11_full_edgeonly_wireless",
        None,
        "0",
    ),
    (
        "Link11 wireless",
        "RealResNet20 / ComplexResNet50",
        "Adaptive budget",
        "real_deploy_results_link11_full_adaptive_cr015_wireless",
        None,
        "0.15 target",
    ),
    (
        "Link11 wireless",
        "RealResNet20 / ComplexResNet50",
        "Fixed threshold",
        "real_deploy_results_link11_full_t095_async32_wireless",
        None,
        "0.95",
    ),
    (
        "Link11 wireless",
        "RealResNet20 / ComplexResNet50",
        "All-cloud",
        "real_deploy_results_link11_full_allcloud_wireless",
        None,
        "1.01",
    ),
    (
        "LoRa RFFI wireless",
        "TinyCNN1D / RealResNet20",
        "Edge-only",
        "real_deploy_results_lora_rffi_5dev_edgeonly_wireless",
        None,
        "0",
    ),
    (
        "LoRa RFFI wireless",
        "TinyCNN1D / RealResNet20",
        "Adaptive budget",
        "real_deploy_results_lora_rffi_5dev_adaptive_cr015_wireless",
        None,
        "0.15 target",
    ),
    (
        "LoRa RFFI wireless",
        "TinyCNN1D / RealResNet20",
        "Fixed threshold",
        "real_deploy_results_lora_rffi_5dev_t098_wireless",
        None,
        "0.98",
    ),
    (
        "LoRa RFFI wireless",
        "TinyCNN1D / RealResNet20",
        "All-cloud",
        "real_deploy_results_lora_rffi_5dev_allcloud_wireless",
        None,
        "1.01",
    ),
]


OUT_FIELDS = [
    "Dataset",
    "Edge/Cloud Model",
    "Method",
    "Threshold",
    "Accuracy (%)",
    "Cloud Ratio (%)",
    "Latency (ms/sample)",
    "Speedup vs Cloud",
    "Accuracy Drop vs Cloud (pp)",
]


def read_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def as_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def fmt(value, digits=2):
    if value == "":
        return ""
    return f"{as_float(value):.{digits}f}"


def find_row(rows, run_name, scenario_override):
    candidates = [row for row in rows if row.get("run_name") == run_name]
    if not candidates and scenario_override == "edge-only":
        base_name = run_name.replace("_t080", "")
        candidates = [row for row in rows if row.get("run_name") == base_name]
    if not candidates:
        return None
    row = dict(candidates[0])
    if scenario_override:
        row["scenario"] = scenario_override
    return row


def build_table(rows):
    by_name = {row.get("run_name"): row for row in rows}
    cloud_baselines = {}
    for dataset, _model, method, run_name, _scenario_override, _threshold_label in MAIN_ROWS:
        if method != "All-cloud" or run_name not in by_name:
            continue
        cloud_baselines[dataset] = {
            "accuracy": as_float(by_name[run_name].get("overall_accuracy")),
            "latency": as_float(by_name[run_name].get("avg_latency_ms_per_sample")),
        }

    out = []
    for dataset, model, method, run_name, scenario_override, threshold_label in MAIN_ROWS:
        row = find_row(rows, run_name, scenario_override)
        if row is None:
            out.append(
                {
                    "Dataset": dataset,
                    "Edge/Cloud Model": model,
                    "Method": method,
                    "Threshold": "",
                    "Accuracy (%)": "MISSING",
                    "Cloud Ratio (%)": "",
                    "Latency (ms/sample)": "",
                    "Speedup vs Cloud": "",
                    "Accuracy Drop vs Cloud (pp)": "",
                }
            )
            continue

        baseline = cloud_baselines.get(dataset, {})
        latency = as_float(row.get("avg_latency_ms_per_sample"))
        accuracy = as_float(row.get("overall_accuracy"))
        cloud_latency = as_float(baseline.get("latency"))
        cloud_accuracy = as_float(baseline.get("accuracy"))
        speedup = cloud_latency / latency if latency > 0 and cloud_latency > 0 else 0.0
        accuracy_drop = cloud_accuracy - accuracy if cloud_accuracy else 0.0

        out.append(
            {
                "Dataset": dataset,
                "Edge/Cloud Model": model,
                "Method": method,
                "Threshold": threshold_label or fmt(row.get("threshold"), 3).rstrip("0").rstrip("."),
                "Accuracy (%)": fmt(row.get("overall_accuracy"), 2),
                "Cloud Ratio (%)": fmt(as_float(row.get("cloud_ratio")) * 100, 2),
                "Latency (ms/sample)": fmt(row.get("avg_latency_ms_per_sample"), 3),
                "Speedup vs Cloud": "1.00" if method == "All-cloud" else fmt(speedup, 2),
                "Accuracy Drop vs Cloud (pp)": "0.00" if method == "All-cloud" else fmt(accuracy_drop, 2),
            }
        )
    return out


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, rows):
    lines = []
    lines.append("| " + " | ".join(OUT_FIELDS) + " |")
    lines.append("| " + " | ".join(["---"] * len(OUT_FIELDS)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row[field]) for field in OUT_FIELDS) + " |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Create paper-ready tables from real deployment summary CSV.")
    parser.add_argument("--summary", default="real_deploy_summary.csv")
    parser.add_argument("--csv_out", default="paper_main_results_table.csv")
    parser.add_argument("--md_out", default="paper_main_results_table.md")
    args = parser.parse_args()

    rows = read_rows(args.summary)
    table = build_table(rows)
    write_csv(args.csv_out, table)
    write_markdown(args.md_out, table)
    print(f"Saved CSV to {Path(args.csv_out).resolve()}")
    print(f"Saved Markdown to {Path(args.md_out).resolve()}")


if __name__ == "__main__":
    main()
