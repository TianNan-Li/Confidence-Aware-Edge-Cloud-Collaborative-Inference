#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = EXPERIMENT_ROOT / "outputs"
DEFAULT_OUT = EXPERIMENT_ROOT / "tables" / "collected_results.csv"

FIELDS = [
    "run_id",
    "dataset",
    "experiment_name",
    "threshold",
    "edge_alone_accuracy",
    "cloud_alone_accuracy",
    "overall_accuracy",
    "edge_accuracy",
    "cloud_accuracy",
    "cloud_ratio",
    "avg_per_sample_latency_ms",
    "speedup_ratio",
    "pipeline_speedup",
    "cloud_batch_calls",
    "cloud_batch_size",
    "total_samples",
    "cloud_latency_ms",
    "bandwidth_mbps",
    "image_size_mb",
    "target_cloud_ratio",
    "initial_cloud_ratio",
    "created_at",
]


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_metadata(result_file):
    metadata_file = result_file.parent / "metadata.json"
    if metadata_file.exists():
        return load_json(metadata_file)
    return {}


def collect_rows(root):
    for result_file in sorted(root.rglob("collaborative_inference_results.json")):
        result = load_json(result_file)
        metadata = read_metadata(result_file)
        cfg = result.get("experiment_config", {})
        exp = metadata.get("experiment", {})
        run_id = metadata.get("run_id", result_file.parent.name)

        base = {
            "run_id": run_id,
            "dataset": cfg.get("dataset_type", metadata.get("dataset", "")),
            "experiment_name": exp.get("name", result_file.parent.name),
            "edge_alone_accuracy": result.get("edge_alone_accuracy", ""),
            "cloud_alone_accuracy": result.get("cloud_alone_accuracy", ""),
            "cloud_latency_ms": cfg.get("cloud_latency_ms", ""),
            "bandwidth_mbps": cfg.get("bandwidth_mbps", ""),
            "image_size_mb": cfg.get("image_size_mb", ""),
            "target_cloud_ratio": exp.get("override_args", {}).get("target_cloud_ratio", ""),
            "initial_cloud_ratio": exp.get("override_args", {}).get("initial_cloud_ratio", ""),
            "created_at": metadata.get("created_at", ""),
        }

        for item in result.get("threshold_results", []):
            row = dict(base)
            for field in [
                "threshold",
                "overall_accuracy",
                "edge_accuracy",
                "cloud_accuracy",
                "cloud_ratio",
                "avg_per_sample_latency_ms",
                "speedup_ratio",
                "pipeline_speedup",
                "cloud_batch_calls",
                "cloud_batch_size",
                "total_samples",
            ]:
                row[field] = item.get(field, "")
            yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = list(collect_rows(root))
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})

    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

