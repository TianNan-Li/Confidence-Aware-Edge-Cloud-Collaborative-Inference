#!/usr/bin/env python3
import argparse
import csv
import json
import re
from pathlib import Path


FIELDS = [
    "run_name",
    "scenario",
    "dataset_type",
    "threshold",
    "adaptive_threshold",
    "target_cloud_ratio",
    "avg_adaptive_threshold",
    "min_adaptive_threshold",
    "max_adaptive_threshold",
    "offload_policy",
    "offload_ratio",
    "total_samples",
    "overall_accuracy",
    "edge_accuracy",
    "cloud_accuracy_on_uploaded",
    "edge_total",
    "cloud_total",
    "cloud_ratio",
    "avg_latency_ms_per_sample",
    "total_wall_time_ms",
    "avg_http_roundtrip_ms",
    "simulated_network_delay_ms",
    "avg_cloud_server_compute_ms",
    "cloud_http_requests",
    "avg_cloud_samples_per_request",
    "async_cloud",
    "cloud_flush_size",
    "max_pending_cloud",
    "edge_model_name",
    "normalize_iq",
    "radioml_snr_min",
    "radioml_snr_max",
    "add_noise",
    "noise_type",
    "noise_snr_db",
    "noise_factor",
    "speedup_vs_allcloud",
    "accuracy_drop_vs_allcloud",
    "source_json",
]


def infer_scenario(run_name, data):
    name = run_name.lower()
    if "allcloud" in name or float(data.get("threshold", -1)) > 1:
        return "all-cloud"
    if "edgeonly" in name or float(data.get("threshold", 1)) == 0:
        return "edge-only"
    if data.get("async_cloud") is False or re.search(r"(^|_)sync(\d+)?($|_)", name):
        return "collab-sync"
    return "collab-async"


def find_baselines(rows):
    baselines = {}
    for row in rows:
        if row["scenario"] != "all-cloud":
            continue
        key = (
            row.get("dataset_type"),
            row.get("edge_model_name"),
            row.get("radioml_snr_min"),
            row.get("radioml_snr_max"),
            row.get("normalize_iq"),
        )
        current = baselines.get(key)
        if current is None or float(row["overall_accuracy"] or 0) > float(current["overall_accuracy"] or 0):
            baselines[key] = row
    return baselines


def add_comparisons(rows):
    baselines = find_baselines(rows)
    for row in rows:
        key = (
            row.get("dataset_type"),
            row.get("edge_model_name"),
            row.get("radioml_snr_min"),
            row.get("radioml_snr_max"),
            row.get("normalize_iq"),
        )
        baseline = baselines.get(key)
        if baseline is None:
            row["speedup_vs_allcloud"] = ""
            row["accuracy_drop_vs_allcloud"] = ""
            continue
        latency = float(row.get("avg_latency_ms_per_sample") or 0)
        base_latency = float(baseline.get("avg_latency_ms_per_sample") or 0)
        acc = float(row.get("overall_accuracy") or 0)
        base_acc = float(baseline.get("overall_accuracy") or 0)
        row["speedup_vs_allcloud"] = base_latency / latency if latency > 0 else ""
        row["accuracy_drop_vs_allcloud"] = base_acc - acc


def sort_key(row):
    dataset_rank = {"link11": 0, "radioml": 1, "rml2016": 2}
    scenario_rank = {"edge-only": 0, "collab-async": 1, "collab-sync": 2, "all-cloud": 3}
    threshold = row.get("threshold")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        threshold = 999.0
    return (
        dataset_rank.get(row.get("dataset_type"), 99),
        row.get("edge_model_name") or "",
        row.get("radioml_snr_min") or "",
        row.get("radioml_snr_max") or "",
        scenario_rank.get(row.get("scenario"), 99),
        threshold,
        row.get("run_name") or "",
    )


def collect_results(root):
    rows = []
    for json_path in sorted(root.glob("real_deploy_results_*/real_deploy_results.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"skip {json_path}: {exc}")
            continue

        run_name = json_path.parent.name
        row = {field: "" for field in FIELDS}
        row["run_name"] = run_name
        row["scenario"] = infer_scenario(run_name, data)
        try:
            row["source_json"] = str(json_path.relative_to(root))
        except ValueError:
            row["source_json"] = str(json_path)
        for field in FIELDS:
            if field in data:
                row[field] = data[field]

        if not row["edge_model_name"]:
            if "realcnn1d" in run_name.lower():
                row["edge_model_name"] = "real_cnn1d_radioml"
            elif row["dataset_type"] == "radioml":
                row["edge_model_name"] = "real_resnet20_radioml"

        if row["threshold"] == "" and (match := re.search(r"_t(\d+)", run_name.lower())):
            raw = match.group(1)
            row["threshold"] = float(f"0.{raw}") if len(raw) <= 3 else ""

        rows.append(row)
    add_comparisons(rows)
    rows.sort(key=sort_key)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Summarize real deployment JSON results into a CSV table.")
    parser.add_argument("--root", default=".", help="Workspace root containing real_deploy_results_* directories.")
    parser.add_argument("--output", default="real_deploy_summary.csv")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    rows = collect_results(root)
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Collected {len(rows)} runs")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
