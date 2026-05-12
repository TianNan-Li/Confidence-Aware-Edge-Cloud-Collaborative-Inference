#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT_ROOT = EXPERIMENT_ROOT / "src"
DATASETS_PATH = EXPERIMENT_ROOT / "configs" / "datasets.json"
MATRIX_PATH = EXPERIMENT_ROOT / "configs" / "experiment_matrix.json"
OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def append_option(cmd, option_name, value):
    cmd.extend([f"--{option_name}", normalize_value(value)])


def make_command(project_root, dataset_name, dataset_cfg, default_args, experiment):
    args = dict(default_args)
    args.update(experiment.get("override_args", {}))

    cmd = [
        sys.executable,
        str(project_root / "edge_cloud_collaborative.py"),
        "--dataset_type",
        dataset_cfg["dataset_type"],
        "--data_path",
        dataset_cfg["data_path"],
        "--num_classes",
        str(dataset_cfg["num_classes"]),
        "--edge_model_path",
        dataset_cfg["edge_model_path"],
        "--cloud_model_path",
        dataset_cfg["cloud_model_path"],
        "--radioml_snr_min",
        dataset_cfg.get("radioml_snr_min", "None"),
        "--radioml_snr_max",
        dataset_cfg.get("radioml_snr_max", "None"),
    ]

    for key, value in args.items():
        append_option(cmd, key, value)

    if "num_batches" in experiment:
        append_option(cmd, "num_batches", experiment["num_batches"])

    cmd.extend(experiment.get("args", []))
    return cmd


def validate_paths(project_root, dataset_name, cfg):
    errors = []
    data_path = Path(cfg["data_path"])
    edge_path = project_root / cfg["edge_model_path"]
    cloud_path = project_root / cfg["cloud_model_path"]

    if not data_path.exists():
        errors.append(f"dataset file not found: {data_path}")
    if not edge_path.exists():
        errors.append(f"edge model not found: {edge_path}")
    if not cloud_path.exists():
        errors.append(f"cloud model not found: {cloud_path}")

    return errors


def experiment_id(dataset_name, experiment_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{dataset_name}_{experiment_name}_{timestamp}"


def run_and_log(cmd, cwd, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"
    command_path = output_dir / "command.txt"

    command_path.write_text(" ".join(f'"{c}"' if " " in c else c for c in cmd), encoding="utf-8")

    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        return process.wait()


def expand_suite(matrix, suite):
    if suite == "all":
        experiments = []
        for suite_name, suite_experiments in matrix["suites"].items():
            experiments.extend(suite_experiments)
        return experiments
    return matrix["suites"][suite]


def main():
    parser = argparse.ArgumentParser(description="Run paper experiments for edge_cloud_collaborative.py")
    parser.add_argument("--suite", default="smoke", choices=["smoke", "main", "threshold", "ablation", "routing", "network", "budget", "pipeline", "all"])
    parser.add_argument("--dataset", default=None, help="Run only one dataset key from configs/datasets.json")
    parser.add_argument("--project-root", default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun", action="store_true", help="Run even if an output JSON already exists")
    parser.add_argument("--max-experiments", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    datasets = load_json(DATASETS_PATH)
    matrix = load_json(MATRIX_PATH)
    default_args = matrix["default_args"]
    experiments = expand_suite(matrix, args.suite)

    if not (project_root / "edge_cloud_collaborative.py").exists():
        raise SystemExit(f"edge_cloud_collaborative.py not found under {project_root}")

    planned = []
    for experiment in experiments:
        for dataset_name in experiment["datasets"]:
            if args.dataset and dataset_name != args.dataset:
                continue
            cfg = datasets.get(dataset_name)
            if cfg is None:
                print(f"[SKIP] Unknown dataset key: {dataset_name}")
                continue
            if not cfg.get("enabled", False):
                print(f"[SKIP] {dataset_name}: disabled in datasets.json")
                continue
            errors = validate_paths(project_root, dataset_name, cfg)
            if errors:
                print(f"[SKIP] {dataset_name}/{experiment['name']}:")
                for err in errors:
                    print(f"  - {err}")
                continue
            planned.append((dataset_name, cfg, experiment))

    if args.max_experiments is not None:
        planned = planned[: args.max_experiments]

    if not planned:
        print("No runnable experiments found.")
        return

    print(f"Planned experiments: {len(planned)}")
    for dataset_name, cfg, experiment in planned:
        run_id = experiment_id(dataset_name, experiment["name"])
        output_dir = OUTPUT_ROOT / run_id
        cmd = make_command(project_root, dataset_name, cfg, default_args, experiment)
        cmd.extend(["--save_path", str(output_dir)])

        metadata = {
            "run_id": run_id,
            "dataset": dataset_name,
            "experiment": experiment,
            "dataset_config": cfg,
            "project_root": str(project_root),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        print("")
        print("=" * 88)
        print(f"RUN {run_id}")
        print(" ".join(f'"{c}"' if " " in c else c for c in cmd))

        if args.dry_run:
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        existing = output_dir / "collaborative_inference_results.json"
        if existing.exists() and not args.rerun:
            print(f"[SKIP] result already exists: {existing}")
            continue

        code = run_and_log(cmd, project_root, output_dir)
        if code != 0:
            print(f"[FAIL] {run_id} exited with code {code}")
        else:
            print(f"[OK] {run_id}")


if __name__ == "__main__":
    main()
