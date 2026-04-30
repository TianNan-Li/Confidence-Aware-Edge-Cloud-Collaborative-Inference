#!/usr/bin/env python3
import argparse
import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from torch.utils.data import DataLoader


def add_src_to_path():
    import sys

    src = Path(__file__).resolve().parents[1] / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


add_src_to_path()

from edge_cloud_collaborative import EdgeCloudCollaborativeInference  # noqa: E402
from project import create_model_by_type  # noqa: E402


def load_state_dict(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def make_dataset(args):
    if args.dataset_type == "link11":
        from readdata_link11 import Link11Dataset

        return Link11Dataset(
            args.data_path,
            split="test",
            add_noise=args.add_noise,
            noise_type=args.noise_type,
            noise_snr_db=args.noise_snr_db,
            noise_factor=args.noise_factor,
        )
    if args.dataset_type == "rml2016":
        from readdata_rml2016 import RML2016Dataset

        snr_min = None if args.radioml_snr_min == "None" else int(args.radioml_snr_min)
        snr_max = None if args.radioml_snr_max == "None" else int(args.radioml_snr_max)
        snr_range = None if snr_min is None or snr_max is None else (snr_min, snr_max)
        return RML2016Dataset(
            args.data_path,
            split="test",
            snr_range=snr_range,
            add_noise=args.add_noise,
            noise_type=args.noise_type,
            noise_snr_db=args.noise_snr_db,
            noise_factor=args.noise_factor,
        )
    if args.dataset_type == "radar":
        from readdata_radar import RadarDataset

        return RadarDataset(args.data_path, split="test")
    raise ValueError(f"Unsupported dataset_type for real deploy client: {args.dataset_type}")


def encode_tensor(tensor):
    arr = tensor.detach().cpu().numpy()
    arr = np.ascontiguousarray(arr)
    return {
        "array_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
    }


def call_cloud(cloud_url, inputs, timeout):
    payload = encode_tensor(inputs)
    started = time.time()
    response = requests.post(f"{cloud_url.rstrip('/')}/infer", json=payload, timeout=timeout)
    roundtrip_ms = (time.time() - started) * 1000
    response.raise_for_status()
    data = response.json()
    return data["predictions"], data.get("server_compute_ms", None), roundtrip_ms


def drain_finished_cloud_requests(futures, stats, device, target_dtype, wait_one=False):
    remaining = []
    drained = 0
    for future, upload_targets in futures:
        if future.done() or (wait_one and drained == 0):
            cloud_preds, server_ms, roundtrip_ms = future.result()
            cloud_preds_t = torch.tensor(cloud_preds, device=device, dtype=target_dtype)
            upload_targets = upload_targets.to(device)

            stats["cloud_total"] += int(upload_targets.numel())
            stats["cloud_correct"] += int((cloud_preds_t == upload_targets).sum().item())
            stats["http_roundtrips"].append(roundtrip_ms)
            if server_ms is not None:
                stats["cloud_compute_times"].append(float(server_ms))
            drained += 1
        else:
            remaining.append((future, upload_targets))
    return remaining


def submit_cloud_buffer(executor, futures, args, pending_inputs, pending_targets, stats):
    if not pending_inputs:
        return 0
    upload_inputs = torch.cat(pending_inputs, dim=0)
    upload_targets = torch.cat(pending_targets, dim=0)
    future = executor.submit(call_cloud, args.cloud_url, upload_inputs, args.timeout)
    futures.append((future, upload_targets))
    stats["cloud_http_requests"] += 1
    return int(upload_targets.numel())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_type", required=True)
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--edge_model_path", required=True)
    parser.add_argument("--cloud_url", required=True)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_batches", type=int, default=100)
    parser.add_argument("--radioml_snr_min", default="None")
    parser.add_argument("--radioml_snr_max", default="None")
    parser.add_argument("--add_noise", action="store_true")
    parser.add_argument("--noise_type", default="awgn", choices=["awgn", "factor"])
    parser.add_argument("--noise_snr_db", type=float, default=15.0)
    parser.add_argument("--noise_factor", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--save_path", default="real_deploy_results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cloud_flush_size", type=int, default=32)
    parser.add_argument("--max_pending_cloud", type=int, default=4)
    parser.add_argument("--sync_cloud", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    model_name = f"real_resnet20_{args.dataset_type}" if args.dataset_type != "ads" else "real_resnet20_ads"
    edge_model = create_model_by_type(model_name, args.num_classes, args.dataset_type).to(device)
    edge_model.load_state_dict(load_state_dict(args.edge_model_path, device), strict=False)
    edge_model.eval()

    system = EdgeCloudCollaborativeInference(
        edge_model=edge_model,
        cloud_model=edge_model,
        device=device,
        dataset_type=args.dataset_type,
        use_learned_threshold=False,
        enable_pipeline=False,
    )

    dataset = make_dataset(args)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    stats = {
        "total": 0,
        "edge_total": 0,
        "edge_correct": 0,
        "cloud_total": 0,
        "cloud_correct": 0,
        "cloud_submitted_total": 0,
        "cloud_http_requests": 0,
        "http_roundtrips": [],
        "cloud_compute_times": [],
    }
    pending_inputs = []
    pending_targets = []
    pending_count = 0
    futures = []

    wall_start = time.time()
    pending_limit = max(1, args.max_pending_cloud)
    max_workers = 1 if args.sync_cloud else pending_limit
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for batch_idx, batch in enumerate(loader):
            if args.num_batches and batch_idx >= args.num_batches:
                break

            if isinstance(batch, (list, tuple)):
                inputs, targets = batch[0], batch[1]
            else:
                raise ValueError("Dataset batch format is not supported")

            inputs = inputs.to(device)
            targets = targets.to(device)
            batch_size = targets.numel()

            logits, edge_preds, _ = system.edge_inference(inputs)
            confidences = system.compute_confidence(logits)
            upload_mask = confidences < args.threshold

            edge_mask = ~upload_mask
            if edge_mask.any():
                stats["edge_total"] += int(edge_mask.sum().item())
                stats["edge_correct"] += int((edge_preds[edge_mask] == targets[edge_mask]).sum().item())

            if upload_mask.any():
                upload_inputs = inputs[upload_mask].detach().cpu()
                upload_targets = targets[upload_mask].detach().cpu()
                pending_inputs.append(upload_inputs)
                pending_targets.append(upload_targets)
                pending_count += int(upload_targets.numel())

            stats["total"] += batch_size
            futures = drain_finished_cloud_requests(futures, stats, device, targets.dtype)

            if pending_count >= args.cloud_flush_size:
                submitted = submit_cloud_buffer(executor, futures, args, pending_inputs, pending_targets, stats)
                stats["cloud_submitted_total"] += submitted
                pending_inputs = []
                pending_targets = []
                pending_count = 0
                if args.sync_cloud:
                    futures = drain_finished_cloud_requests(futures, stats, device, targets.dtype, wait_one=True)

            while not args.sync_cloud and len(futures) >= pending_limit:
                futures = drain_finished_cloud_requests(futures, stats, device, targets.dtype, wait_one=True)

            if (batch_idx + 1) % 10 == 0:
                resolved_correct = stats["edge_correct"] + stats["cloud_correct"]
                resolved_total = stats["edge_total"] + stats["cloud_total"]
                visible_cloud_total = stats["cloud_submitted_total"] + pending_count
                print(
                    f"batch={batch_idx + 1}, total={stats['total']}, "
                    f"resolved_acc={100 * resolved_correct / max(resolved_total, 1):.2f}%, "
                    f"cloud_ratio={visible_cloud_total / max(stats['total'], 1):.2%}, "
                    f"http_requests={stats['cloud_http_requests']}"
                )

        if pending_count:
            submitted = submit_cloud_buffer(executor, futures, args, pending_inputs, pending_targets, stats)
            stats["cloud_submitted_total"] += submitted
            pending_inputs = []
            pending_targets = []
            pending_count = 0

        while futures:
            futures = drain_finished_cloud_requests(futures, stats, device, torch.long, wait_one=True)

    wall_ms = (time.time() - wall_start) * 1000
    total = stats["total"]
    edge_total = stats["edge_total"]
    edge_correct = stats["edge_correct"]
    cloud_total = stats["cloud_total"]
    cloud_correct = stats["cloud_correct"]
    correct = edge_correct + cloud_correct
    http_roundtrips = stats["http_roundtrips"]
    cloud_compute_times = stats["cloud_compute_times"]
    result = {
        "dataset_type": args.dataset_type,
        "threshold": args.threshold,
        "total_samples": total,
        "overall_accuracy": 100 * correct / total if total else 0,
        "edge_accuracy": 100 * edge_correct / edge_total if edge_total else 0,
        "cloud_accuracy_on_uploaded": 100 * cloud_correct / cloud_total if cloud_total else 0,
        "edge_total": edge_total,
        "cloud_total": cloud_total,
        "cloud_ratio": cloud_total / total if total else 0,
        "avg_http_roundtrip_ms": float(np.mean(http_roundtrips)) if http_roundtrips else 0,
        "avg_cloud_server_compute_ms": float(np.mean(cloud_compute_times)) if cloud_compute_times else 0,
        "total_wall_time_ms": wall_ms,
        "avg_latency_ms_per_sample": wall_ms / total if total else 0,
        "cloud_url": args.cloud_url,
        "num_batches": args.num_batches,
        "cloud_flush_size": args.cloud_flush_size,
        "async_cloud": not args.sync_cloud,
        "max_pending_cloud": args.max_pending_cloud,
        "cloud_http_requests": stats["cloud_http_requests"],
        "avg_cloud_samples_per_request": cloud_total / stats["cloud_http_requests"] if stats["cloud_http_requests"] else 0,
        "add_noise": args.add_noise,
        "noise_type": args.noise_type,
        "noise_snr_db": args.noise_snr_db if args.add_noise else None,
        "noise_factor": args.noise_factor if args.add_noise else None,
        "radioml_snr_min": args.radioml_snr_min,
        "radioml_snr_max": args.radioml_snr_max,
    }

    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / "real_deploy_results.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
