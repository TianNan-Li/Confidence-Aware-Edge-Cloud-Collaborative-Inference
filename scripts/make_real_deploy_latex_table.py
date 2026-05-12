#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


COLUMNS = [
    ("Dataset", "Dataset"),
    ("Edge/Cloud Model", "Model"),
    ("Method", "Method"),
    ("Threshold", "Control"),
    ("Accuracy (%)", "Acc. (\\%)"),
    ("Cloud Ratio (%)", "Cloud (\\%)"),
    ("Latency (ms/sample)", "Latency (ms)"),
    ("Speedup vs Cloud", "Speedup"),
    ("Accuracy Drop vs Cloud (pp)", "$\\Delta$Acc. (pp)"),
]


def latex_escape(value):
    value = str(value)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    for src, dst in replacements.items():
        value = value.replace(src, dst)
    return value


def read_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_latex(rows, caption, label):
    align = "lllcccccc"
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + align + r"}",
        r"\toprule",
        " & ".join(header for _, header in COLUMNS) + r" \\",
        r"\midrule",
    ]

    last_dataset = None
    for row in rows:
        dataset = row.get("Dataset", "")
        if last_dataset is not None and dataset != last_dataset:
            lines.append(r"\midrule")
        last_dataset = dataset
        values = [latex_escape(row.get(field, "")) for field, _ in COLUMNS]
        lines.append(" & ".join(values) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Convert main real-deployment results CSV to an IEEE-style LaTeX table.")
    parser.add_argument("--input", default="paper_main_results_table.csv")
    parser.add_argument("--output", default="paper_main_results_table.tex")
    parser.add_argument(
        "--caption",
        default="Real edge--cloud deployment results on Link11 and RadioML2016.10A.",
    )
    parser.add_argument("--label", default="tab:real_deploy_results")
    args = parser.parse_args()

    rows = read_rows(args.input)
    tex = build_latex(rows, args.caption, args.label)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(tex, encoding="utf-8")
    print(f"Saved to {output.resolve()}")


if __name__ == "__main__":
    main()
