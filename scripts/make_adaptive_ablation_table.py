#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


RUNS = [
    ("Random offloading", "real_deploy_results_radioml_retrained_realcnn_snr10_18_random015_wireless", "exact"),
    ("Fixed low-confidence ratio", "real_deploy_results_radioml_retrained_realcnn_snr10_18_lowconf015_wireless", "exact"),
    ("Adaptive cloud budget", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr015_wireless", "exact"),
]


FIELDS = [
    "Method",
    "Cloud Budget",
    "Actual Cloud Ratio (%)",
    "Accuracy (%)",
    "Latency (ms/sample)",
    "Speedup vs Cloud",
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


def budget_label(row):
    if str(row.get("adaptive_threshold")).lower() == "true":
        return f"{as_float(row.get('target_cloud_ratio')) * 100:.0f}% target"
    if row.get("offload_ratio"):
        return f"{as_float(row.get('offload_ratio')) * 100:.0f}% fixed"
    return "-"


def mean(values):
    return sum(values) / len(values) if values else 0.0


def std(values):
    if len(values) <= 1:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def aggregate_rows(method, rows):
    acc = [as_float(row.get("overall_accuracy")) for row in rows]
    cloud = [as_float(row.get("cloud_ratio")) * 100 for row in rows]
    latency = [as_float(row.get("avg_latency_ms_per_sample")) for row in rows]
    speedup = [as_float(row.get("speedup_vs_allcloud")) for row in rows]
    budget = budget_label(rows[0]) if rows else "-"
    acc_text = f"{mean(acc):.2f}"
    if len(rows) > 1:
        acc_text += f" $\\pm$ {std(acc):.2f}"
    return {
        "Method": method,
        "Cloud Budget": budget,
        "Actual Cloud Ratio (%)": f"{mean(cloud):.2f}",
        "Accuracy (%)": acc_text,
        "Latency (ms/sample)": f"{mean(latency):.3f}",
        "Speedup vs Cloud": f"{mean(speedup):.2f}",
    }


def build_table(rows):
    out = []
    by_name = {row.get("run_name"): row for row in rows}
    for method, run_name, match_mode in RUNS:
        if match_mode == "prefix":
            matched = [
                row for row in rows
                if row.get("run_name") == run_name or row.get("run_name", "").startswith(run_name + "_seed")
            ]
        else:
            matched = [by_name[run_name]] if run_name in by_name else []
        if not matched:
            out.append({field: "MISSING" if field == "Accuracy (%)" else "" for field in FIELDS})
            out[-1]["Method"] = method
            continue
        out.append(aggregate_rows(method, matched))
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
    for src, dst in {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}.items():
        value = value.replace(src, dst)
    return value


def write_latex(path, rows):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation study of offloading policies on RadioML2016.10A under the wireless deployment setting.}",
        r"\label{tab:adaptive_ablation}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{p{0.27\linewidth}ccccc}",
        r"\toprule",
        r"Method & Budget & Cloud (\%) & Acc. (\%) & Latency & Speedup \\",
        r"\midrule",
    ]
    for row in rows:
        values = [
            row["Method"],
            row["Cloud Budget"],
            row["Actual Cloud Ratio (%)"],
            row["Accuracy (%)"],
            row["Latency (ms/sample)"],
            row["Speedup vs Cloud"],
        ]
        lines.append(" & ".join(latex_escape(v) for v in values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Create adaptive offloading ablation table.")
    parser.add_argument("--summary", default="real_deploy_summary.csv")
    parser.add_argument("--csv_out", default="paper_adaptive_ablation_table.csv")
    parser.add_argument("--md_out", default="paper_adaptive_ablation_table.md")
    parser.add_argument("--tex_out", default="paper_adaptive_ablation_table.tex")
    args = parser.parse_args()

    rows = read_rows(args.summary)
    table = build_table(rows)
    write_csv(args.csv_out, table)
    write_markdown(args.md_out, table)
    write_latex(args.tex_out, table)
    print(f"Saved CSV to {Path(args.csv_out).resolve()}")
    print(f"Saved Markdown to {Path(args.md_out).resolve()}")
    print(f"Saved LaTeX to {Path(args.tex_out).resolve()}")


if __name__ == "__main__":
    main()
