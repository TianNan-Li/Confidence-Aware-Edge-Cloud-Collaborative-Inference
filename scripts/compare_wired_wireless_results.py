#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


PAIRS = [
    (
        "RadioML edge-only",
        "real_deploy_results_radioml_realcnn1d_snr10_18_edgeonly_wired",
        "real_deploy_results_radioml_realcnn1d_snr10_18_edgeonly_wireless",
    ),
    (
        "RadioML all-cloud",
        "real_deploy_results_radioml_realcnn1d_snr10_18_allcloud_wired",
        "real_deploy_results_radioml_realcnn1d_snr10_18_allcloud_wireless",
    ),
    (
        "RadioML collab T=0.98",
        "real_deploy_results_radioml_realcnn1d_snr10_18_t098_async32_wired",
        "real_deploy_results_radioml_realcnn1d_snr10_18_t098_async32_wireless",
    ),
    (
        "RadioML adaptive 15%",
        "real_deploy_results_radioml_realcnn1d_snr10_18_adaptive_cr015_wired",
        "real_deploy_results_radioml_realcnn1d_snr10_18_adaptive_cr015_wireless",
    ),
    (
        "Link11 all-cloud",
        "real_deploy_results_link11_full_allcloud",
        "real_deploy_results_link11_full_allcloud_wireless",
    ),
    (
        "Link11 collab T=0.95",
        "real_deploy_results_link11_full_t095_async32",
        "real_deploy_results_link11_full_t095_async32_wireless",
    ),
    (
        "LoRa edge-only",
        "real_deploy_results_lora_rffi_5dev_edgeonly_wired",
        "real_deploy_results_lora_rffi_5dev_edgeonly_wireless",
    ),
    (
        "LoRa all-cloud",
        "real_deploy_results_lora_rffi_5dev_allcloud_wired",
        "real_deploy_results_lora_rffi_5dev_allcloud_wireless",
    ),
    (
        "LoRa collab T=0.98",
        "real_deploy_results_lora_rffi_5dev_t098_wired",
        "real_deploy_results_lora_rffi_5dev_t098_wireless",
    ),
    (
        "LoRa adaptive 15%",
        "real_deploy_results_lora_rffi_5dev_adaptive_cr015_wired",
        "real_deploy_results_lora_rffi_5dev_adaptive_cr015_wireless",
    ),
]


FIELDS = [
    "Method",
    "Wired Acc. (%)",
    "Wireless Acc. (%)",
    "Acc. Delta (pp)",
    "Wired Cloud (%)",
    "Wireless Cloud (%)",
    "Wired Latency",
    "Wireless Latency",
    "Latency Ratio",
    "Wired RTT",
    "Wireless RTT",
    "Status",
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


def index_rows(rows):
    return {row.get("run_name"): row for row in rows}


def build_row(label, wired_name, wireless_name, by_name):
    wired = by_name.get(wired_name)
    wireless = by_name.get(wireless_name)
    if wired is None or wireless is None:
        return {
            "Method": label,
            "Wired Acc. (%)": "MISSING" if wired is None else fmt(wired.get("overall_accuracy"), 2),
            "Wireless Acc. (%)": "MISSING" if wireless is None else fmt(wireless.get("overall_accuracy"), 2),
            "Acc. Delta (pp)": "",
            "Wired Cloud (%)": "",
            "Wireless Cloud (%)": "",
            "Wired Latency": "",
            "Wireless Latency": "",
            "Latency Ratio": "",
            "Wired RTT": "",
            "Wireless RTT": "",
            "Status": "missing wired" if wired is None else "missing wireless",
        }

    wired_acc = as_float(wired.get("overall_accuracy"))
    wireless_acc = as_float(wireless.get("overall_accuracy"))
    wired_latency = as_float(wired.get("avg_latency_ms_per_sample"))
    wireless_latency = as_float(wireless.get("avg_latency_ms_per_sample"))
    ratio = wireless_latency / wired_latency if wired_latency > 0 else 0.0
    return {
        "Method": label,
        "Wired Acc. (%)": fmt(wired_acc, 2),
        "Wireless Acc. (%)": fmt(wireless_acc, 2),
        "Acc. Delta (pp)": fmt(wireless_acc - wired_acc, 2),
        "Wired Cloud (%)": fmt(as_float(wired.get("cloud_ratio")) * 100, 2),
        "Wireless Cloud (%)": fmt(as_float(wireless.get("cloud_ratio")) * 100, 2),
        "Wired Latency": fmt(wired_latency, 3),
        "Wireless Latency": fmt(wireless_latency, 3),
        "Latency Ratio": fmt(ratio, 2),
        "Wired RTT": fmt(wired.get("avg_http_roundtrip_ms"), 2),
        "Wireless RTT": fmt(wireless.get("avg_http_roundtrip_ms"), 2),
        "Status": "ok",
    }


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, rows):
    lines = ["| " + " | ".join(FIELDS) + " |", "| " + " | ".join(["---"] * len(FIELDS)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row[field]) for field in FIELDS) + " |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Compare wired and wireless real deployment runs.")
    parser.add_argument("--summary", default="real_deploy_summary.csv")
    parser.add_argument("--csv_out", default="wireless_vs_wired_summary.csv")
    parser.add_argument("--md_out", default="wireless_vs_wired_summary.md")
    args = parser.parse_args()

    by_name = index_rows(read_rows(args.summary))
    table = [build_row(label, wired, wireless, by_name) for label, wired, wireless in PAIRS]
    write_csv(args.csv_out, table)
    write_markdown(args.md_out, table)
    print(f"Saved CSV to {Path(args.csv_out).resolve()}")
    print(f"Saved Markdown to {Path(args.md_out).resolve()}")


if __name__ == "__main__":
    main()
