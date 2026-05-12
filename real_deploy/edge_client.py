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
    if args.dataset_type == "lora_rffi":
        from readdata_lora_rffi import LoRaRFFIDataset

        return LoRaRFFIDataset(
            args.data_path,
            split="test",
            normalize=False,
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
    if args.dataset_type == "radioml":
        from readdata_radioml import RadioMLDataset

        snr_min = None if args.radioml_snr_min == "None" else int(args.radioml_snr_min)
        snr_max = None if args.radioml_snr_max == "None" else int(args.radioml_snr_max)
        snr_filter = None if snr_min is None or snr_max is None else (snr_min, snr_max)
        return RadioMLDataset(
            datapath=args.data_path,
            split="test",
            transform=None,
            snr_filter=snr_filter,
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


def call_cloud(cloud_url, inputs, timeout, simulated_network_delay_ms=0.0):
    payload = encode_tensor(inputs)
    started = time.time()
    if simulated_network_delay_ms > 0:
        time.sleep(simulated_network_delay_ms / 2000.0)
    response = requests.post(f"{cloud_url.rstrip('/')}/infer", json=payload, timeout=timeout)
    if simulated_network_delay_ms > 0:
        time.sleep(simulated_network_delay_ms / 2000.0)
    roundtrip_ms = (time.time() - started) * 1000
    response.raise_for_status()
    data = response.json()
    return data["predictions"], data.get("server_compute_ms", None), roundtrip_ms


def normalize_iq_batch(inputs):
    power = torch.mean(torch.abs(inputs) ** 2, dim=1, keepdim=True)
    return inputs / torch.sqrt(power + 1e-8)


def compute_adaptive_threshold(confidence_history, args, pending_ratio=0.0):
    if len(confidence_history) < args.adaptive_min_history:
        return args.threshold

    window = confidence_history[-args.adaptive_window:]
    threshold = float(np.percentile(window, args.target_cloud_ratio * 100.0))

    # When the cloud queue is already busy, reduce offloading slightly to keep latency bounded.
    threshold -= args.queue_pressure_weight * pending_ratio
    return float(np.clip(threshold, args.adaptive_min_threshold, args.adaptive_max_threshold))


def normalize_routing_weights(args):
    weights = np.array(
        [args.routing_confidence_weight, args.routing_margin_weight, args.routing_entropy_weight],
        dtype=np.float32,
    )
    weights = np.maximum(weights, 0.0)
    total = float(weights.sum())
    if total <= 0:
        return 1.0, 0.0, 0.0
    weights /= total
    return float(weights[0]), float(weights[1]), float(weights[2])


def compute_routing_score(logits, args):
    probs = torch.softmax(logits, dim=1)
    p_max = probs.max(dim=1).values
    if args.routing_score == "confidence":
        return p_max

    if args.routing_score != "hybrid":
        raise ValueError(f"Unsupported routing_score: {args.routing_score}")

    num_classes = probs.shape[1]
    if num_classes <= 1:
        return p_max
    top2 = torch.topk(probs, k=2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)
    entropy_certainty = 1.0 - entropy / np.log(num_classes)
    w_conf, w_margin, w_entropy = normalize_routing_weights(args)
    score = (w_conf * p_max) + (w_margin * margin) + (w_entropy * entropy_certainty)
    return torch.clamp(score, 0.0, 1.0)


def build_upload_mask(scores, active_threshold, args):
    if args.offload_policy == "confidence_threshold":
        return scores < active_threshold

    if args.offload_policy == "random_ratio":
        ratio = max(0.0, min(1.0, args.offload_ratio))
        return torch.rand_like(scores) < ratio

    if args.offload_policy == "low_confidence_ratio":
        ratio = max(0.0, min(1.0, args.offload_ratio))
        upload_mask = torch.zeros_like(scores, dtype=torch.bool)
        if ratio <= 0 or scores.numel() == 0:
            return upload_mask
        k = int(np.ceil(scores.numel() * ratio))
        k = max(1, min(k, scores.numel()))
        indices = torch.topk(scores, k=k, largest=False).indices
        upload_mask[indices] = True
        return upload_mask

    raise ValueError(f"Unsupported offload_policy: {args.offload_policy}")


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
    future = executor.submit(
        call_cloud,
        args.cloud_url,
        upload_inputs,
        args.timeout,
        args.simulated_network_delay_ms,
    )
    futures.append((future, upload_targets))
    stats["cloud_http_requests"] += 1
    return int(upload_targets.numel())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_type", required=True)
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--edge_model_path", required=True)
    parser.add_argument("--edge_model_name", default=None)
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
    parser.add_argument(
        "--simulated_network_delay_ms",
        type=float,
        default=0.0,
        help="Extra synthetic round-trip network delay added around each cloud HTTP request.",
    )
    parser.add_argument("--save_path", default="real_deploy_results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cloud_flush_size", type=int, default=32)
    parser.add_argument("--max_pending_cloud", type=int, default=4)
    parser.add_argument("--sync_cloud", action="store_true")
    parser.add_argument("--normalize_iq", action="store_true")
    parser.add_argument("--adaptive_threshold", action="store_true")
    parser.add_argument("--target_cloud_ratio", type=float, default=0.05)
    parser.add_argument("--adaptive_window", type=int, default=1024)
    parser.add_argument("--adaptive_min_history", type=int, default=256)
    parser.add_argument("--adaptive_min_threshold", type=float, default=0.3)
    parser.add_argument("--adaptive_max_threshold", type=float, default=0.9999)
    parser.add_argument("--queue_pressure_weight", type=float, default=0.03)
    parser.add_argument(
        "--offload_policy",
        default="confidence_threshold",
        choices=["confidence_threshold", "random_ratio", "low_confidence_ratio"],
    )
    parser.add_argument("--offload_ratio", type=float, default=0.15)
    parser.add_argument(
        "--routing_score",
        default="confidence",
        choices=["confidence", "hybrid"],
        help="Score used by confidence_threshold and low_confidence_ratio policies.",
    )
    parser.add_argument("--routing_confidence_weight", type=float, default=0.5)
    parser.add_argument("--routing_margin_weight", type=float, default=0.3)
    parser.add_argument("--routing_entropy_weight", type=float, default=0.2)
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.dataset_type == "lora_rffi":
        default_model_name = "tiny_cnn1d_lora_rffi"
    elif args.dataset_type != "ads":
        default_model_name = f"real_resnet20_{args.dataset_type}"
    else:
        default_model_name = "real_resnet20_ads"
    model_name = args.edge_model_name or default_model_name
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
    confidence_history = []
    threshold_history = []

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
            if args.normalize_iq:
                inputs = normalize_iq_batch(inputs)
            targets = targets.to(device)
            batch_size = targets.numel()

            logits, edge_preds, _ = system.edge_inference(inputs)
            confidences = system.compute_confidence(logits)
            routing_scores = compute_routing_score(logits, args)
            pending_ratio = len(futures) / pending_limit if pending_limit else 0.0
            active_threshold = (
                compute_adaptive_threshold(confidence_history, args, pending_ratio)
                if args.adaptive_threshold
                else args.threshold
            )
            threshold_history.append(active_threshold)
            upload_mask = build_upload_mask(routing_scores, active_threshold, args)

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
            confidence_history.extend(routing_scores.detach().cpu().tolist())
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
                    f"http_requests={stats['cloud_http_requests']}, "
                    f"threshold={active_threshold:.4f}"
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
        "adaptive_threshold": args.adaptive_threshold,
        "offload_policy": args.offload_policy,
        "routing_score": args.routing_score,
        "routing_confidence_weight": args.routing_confidence_weight,
        "routing_margin_weight": args.routing_margin_weight,
        "routing_entropy_weight": args.routing_entropy_weight,
        "offload_ratio": args.offload_ratio if args.offload_policy != "confidence_threshold" else None,
        "target_cloud_ratio": args.target_cloud_ratio if args.adaptive_threshold else None,
        "avg_adaptive_threshold": float(np.mean(threshold_history)) if threshold_history else args.threshold,
        "min_adaptive_threshold": float(np.min(threshold_history)) if threshold_history else args.threshold,
        "max_adaptive_threshold": float(np.max(threshold_history)) if threshold_history else args.threshold,
        "total_samples": total,
        "overall_accuracy": 100 * correct / total if total else 0,
        "edge_accuracy": 100 * edge_correct / edge_total if edge_total else 0,
        "cloud_accuracy_on_uploaded": 100 * cloud_correct / cloud_total if cloud_total else 0,
        "edge_total": edge_total,
        "cloud_total": cloud_total,
        "cloud_ratio": cloud_total / total if total else 0,
        "avg_http_roundtrip_ms": float(np.mean(http_roundtrips)) if http_roundtrips else 0,
        "simulated_network_delay_ms": args.simulated_network_delay_ms,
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
        "edge_model_name": model_name,
        "normalize_iq": args.normalize_iq,
    }

    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / "real_deploy_results.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
