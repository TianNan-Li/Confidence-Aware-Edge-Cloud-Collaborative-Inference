#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


RUNS = [
    ("Edge-only", "real_deploy_results_lora_rffi_5dev_edgeonly_wireless"),
    ("All-cloud", "real_deploy_results_lora_rffi_5dev_allcloud_wireless"),
    (r"Fixed $T=0.98$", "real_deploy_results_lora_rffi_5dev_t098_wireless"),
    (r"Adaptive $r_c=0.15$", "real_deploy_results_lora_rffi_5dev_adaptive_cr015_wireless"),
]

FIELDS = [
    "Policy",
    "Accuracy (%)",
    "Cloud Ratio (%)",
    "Latency (ms/sample)",
    "Speedup vs All-cloud",
    "Accuracy Gain vs Edge (pp)",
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
    return f"{as_float(value):.{digits}f}"


def build_table(rows):
    by_name = {row.get("run_name"): row for row in rows}
    edge = by_name.get("real_deploy_results_lora_rffi_5dev_edgeonly_wireless", {})
    cloud = by_name.get("real_deploy_results_lora_rffi_5dev_allcloud_wireless", {})
    edge_acc = as_float(edge.get("overall_accuracy"))
    cloud_latency = as_float(cloud.get("avg_latency_ms_per_sample"))

    out = []
    for policy, run_name in RUNS:
        row = by_name.get(run_name)
        if row is None:
            missing = {field: "" for field in FIELDS}
            missing["Policy"] = policy
            missing["Accuracy (%)"] = "MISSING"
            out.append(missing)
            continue

        latency = as_float(row.get("avg_latency_ms_per_sample"))
        speedup = cloud_latency / latency if latency > 0 else 0.0
        acc = as_float(row.get("overall_accuracy"))
        out.append({
            "Policy": policy,
            "Accuracy (%)": fmt(acc, 2),
            "Cloud Ratio (%)": fmt(as_float(row.get("cloud_ratio")) * 100, 2),
            "Latency (ms/sample)": fmt(latency, 3),
            "Speedup vs All-cloud": fmt(speedup, 2),
            "Accuracy Gain vs Edge (pp)": fmt(acc - edge_acc, 2),
        })
    return out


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


def latex_escape(value):
    value = str(value)
    protected = []
    for token in [r"$T=0.98$", r"$r_c=0.15$"]:
        if token in value:
            placeholder = f"@@MATH{len(protected)}@@"
            value = value.replace(token, placeholder)
            protected.append((placeholder, token))
    for src, dst in {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}.items():
        value = value.replace(src, dst)
    for placeholder, token in protected:
        value = value.replace(placeholder, token)
    return value


def write_latex(path, rows):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{LoRa RFFI deployment results under the wireless edge--cloud setting.}",
        r"\label{tab:lora_rffi_results}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Policy & Acc. & Cloud & Latency & Speedup & Gain \\",
        r" & (\%) & (\%) & (ms/sample) & ($\times$) & (pp) \\",
        r"\midrule",
    ]
    for row in rows:
        values = [
            row["Policy"],
            row["Accuracy (%)"],
            row["Cloud Ratio (%)"],
            row["Latency (ms/sample)"],
            row["Speedup vs All-cloud"],
            row["Accuracy Gain vs Edge (pp)"],
        ]
        lines.append(" & ".join(latex_escape(v) for v in values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Create LoRa RFFI deployment result table.")
    parser.add_argument("--summary", default="real_deploy_summary.csv")
    parser.add_argument("--csv_out", default="paper_lora_rffi_table.csv")
    parser.add_argument("--md_out", default="paper_lora_rffi_table.md")
    parser.add_argument("--tex_out", default="paper_lora_rffi_table.tex")
    args = parser.parse_args()

    table = build_table(read_rows(args.summary))
    write_csv(args.csv_out, table)
    write_markdown(args.md_out, table)
    write_latex(args.tex_out, table)
    print(f"Saved CSV to {Path(args.csv_out).resolve()}")
    print(f"Saved Markdown to {Path(args.md_out).resolve()}")
    print(f"Saved LaTeX to {Path(args.tex_out).resolve()}")


if __name__ == "__main__":
    main()
