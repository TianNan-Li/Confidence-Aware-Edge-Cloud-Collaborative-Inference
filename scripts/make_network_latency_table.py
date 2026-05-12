#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


RUNS = [
    ("0", "real_deploy_results_radioml_realcnn1d_snr10_18_netdelay000_async32_wired"),
    ("20", "real_deploy_results_radioml_realcnn1d_snr10_18_netdelay020_async32_wired"),
    ("50", "real_deploy_results_radioml_realcnn1d_snr10_18_netdelay050_async32_wired"),
    ("100", "real_deploy_results_radioml_realcnn1d_snr10_18_netdelay100_async32_wired"),
    ("200", "real_deploy_results_radioml_realcnn1d_snr10_18_netdelay200_async32_wired"),
]

FIELDS = [
    "Added RTT (ms)",
    "Avg. HTTP RTT (ms)",
    "Accuracy (%)",
    "Cloud Ratio (%)",
    "Latency (ms/sample)",
    "HTTP Requests",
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
    for delay, run_name in RUNS:
        row = by_name.get(run_name)
        if row is None:
            out.append({field: "MISSING" if field == "Accuracy (%)" else "" for field in FIELDS})
            out[-1]["Added RTT (ms)"] = delay
            continue
        out.append({
            "Added RTT (ms)": delay,
            "Avg. HTTP RTT (ms)": fmt(row.get("avg_http_roundtrip_ms"), 1),
            "Accuracy (%)": fmt(row.get("overall_accuracy"), 2),
            "Cloud Ratio (%)": fmt(as_float(row.get("cloud_ratio")) * 100, 2),
            "Latency (ms/sample)": fmt(row.get("avg_latency_ms_per_sample"), 3),
            "HTTP Requests": str(int(as_float(row.get("cloud_http_requests")))),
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
        r"\caption{Network-delay sensitivity of asynchronous collaborative inference on RadioML2016.10A under the wired deployment setting.}",
        r"\label{tab:network_latency}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{cccccc}",
        r"\toprule",
        r"Added RTT & HTTP RTT & Acc. & Cloud & Latency & HTTP \\",
        r"(ms) & (ms) & (\%) & (\%) & (ms/sample) & Req. \\",
        r"\midrule",
    ]
    for row in rows:
        values = [
            row["Added RTT (ms)"],
            row["Avg. HTTP RTT (ms)"],
            row["Accuracy (%)"],
            row["Cloud Ratio (%)"],
            row["Latency (ms/sample)"],
            row["HTTP Requests"],
        ]
        lines.append(" & ".join(latex_escape(v) for v in values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Create network-delay sensitivity table.")
    parser.add_argument("--summary", default="real_deploy_summary.csv")
    parser.add_argument("--csv_out", default="paper_network_latency_table.csv")
    parser.add_argument("--md_out", default="paper_network_latency_table.md")
    parser.add_argument("--tex_out", default="paper_network_latency_table.tex")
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
