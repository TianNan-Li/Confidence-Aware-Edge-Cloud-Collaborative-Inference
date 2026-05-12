#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


RUNS = [
    ("5%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr005_wireless"),
    ("10%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr010_wireless"),
    ("15%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr015_wireless"),
    ("20%", "real_deploy_results_radioml_retrained_realcnn_snr10_18_adaptive_cr020_wireless"),
]

FIELDS = [
    "Target Budget",
    "Actual Cloud Ratio (%)",
    "Avg. Threshold",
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


def build_table(rows):
    by_name = {row.get("run_name"): row for row in rows}
    out = []
    for budget, run_name in RUNS:
        row = by_name.get(run_name)
        if row is None:
            out.append({field: "MISSING" if field == "Accuracy (%)" else "" for field in FIELDS})
            out[-1]["Target Budget"] = budget
            continue
        out.append({
            "Target Budget": budget,
            "Actual Cloud Ratio (%)": fmt(as_float(row.get("cloud_ratio")) * 100, 2),
            "Avg. Threshold": fmt(row.get("avg_adaptive_threshold"), 3),
            "Accuracy (%)": fmt(row.get("overall_accuracy"), 2),
            "Latency (ms/sample)": fmt(row.get("avg_latency_ms_per_sample"), 3),
            "Speedup vs Cloud": fmt(row.get("speedup_vs_allcloud"), 2),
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
    for src, dst in {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}.items():
        value = value.replace(src, dst)
    return value


def write_latex(path, rows):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Adaptive cloud-budget control on RadioML2016.10A under the wireless deployment setting.}",
        r"\label{tab:adaptive_budget}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{cccccc}",
        r"\toprule",
        r"Target & Actual Cloud & Avg. $\tau_t$ & Acc. & Latency & Speedup \\",
        r"Budget & (\%) & & (\%) & (ms/sample) & vs Cloud \\",
        r"\midrule",
    ]
    for row in rows:
        values = [
            row["Target Budget"],
            row["Actual Cloud Ratio (%)"],
            row["Avg. Threshold"],
            row["Accuracy (%)"],
            row["Latency (ms/sample)"],
            row["Speedup vs Cloud"],
        ]
        lines.append(" & ".join(latex_escape(v) for v in values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Create adaptive cloud-budget table.")
    parser.add_argument("--summary", default="real_deploy_summary.csv")
    parser.add_argument("--csv_out", default="paper_adaptive_budget_table.csv")
    parser.add_argument("--md_out", default="paper_adaptive_budget_table.md")
    parser.add_argument("--tex_out", default="paper_adaptive_budget_table.tex")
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
