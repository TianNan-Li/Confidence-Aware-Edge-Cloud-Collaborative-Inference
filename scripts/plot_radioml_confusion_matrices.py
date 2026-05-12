#!/usr/bin/env python3
import argparse
import base64
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from project import create_model_by_type  # noqa: E402
from readdata_radioml import RadioMLDataset  # noqa: E402


def load_state_dict(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def normalize_iq_batch(inputs):
    power = torch.mean(torch.abs(inputs) ** 2, dim=1, keepdim=True)
    return inputs / torch.sqrt(power + 1e-8)


def encode_tensor(tensor):
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
    return {
        "array_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
    }


def call_cloud(cloud_url, inputs, timeout):
    response = requests.post(
        f"{cloud_url.rstrip('/')}/infer",
        json=encode_tensor(inputs),
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["predictions"]


def confusion_matrix_np(y_true, y_pred, num_classes):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, pred in zip(y_true, y_pred):
        matrix[int(target), int(pred)] += 1
    return matrix


def normalize_rows(matrix):
    denom = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, np.maximum(denom, 1), where=denom > 0)


def class_names(dataset):
    names = sorted({sample["modulation"] for sample in dataset.samples})
    return names


def run_inference(args):
    device = torch.device(args.device)
    dataset = RadioMLDataset(
        datapath=args.data_path,
        split="test",
        transform=None,
        snr_filter=(args.snr, args.snr),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    edge_model = create_model_by_type(args.edge_model_name, args.num_classes, "radioml").to(device)
    edge_model.load_state_dict(load_state_dict(args.edge_model_path, device), strict=False)
    edge_model.eval()

    targets_all = []
    edge_preds_all = []
    collab_preds_all = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            if args.normalize_iq:
                inputs = normalize_iq_batch(inputs)
            targets = targets.to(device)

            logits = edge_model(inputs)
            probs = torch.softmax(logits, dim=1)
            confidences, edge_preds = probs.max(dim=1)
            upload_mask = confidences < args.threshold

            collab_preds = edge_preds.clone()
            if upload_mask.any():
                cloud_preds = call_cloud(args.cloud_url, inputs[upload_mask].detach().cpu(), args.timeout)
                collab_preds[upload_mask] = torch.tensor(cloud_preds, device=device, dtype=collab_preds.dtype)

            targets_all.extend(targets.detach().cpu().tolist())
            edge_preds_all.extend(edge_preds.detach().cpu().tolist())
            collab_preds_all.extend(collab_preds.detach().cpu().tolist())

    return (
        np.array(targets_all),
        np.array(edge_preds_all),
        np.array(collab_preds_all),
        class_names(dataset),
    )


def plot_panel(ax, matrix, names, title):
    norm = normalize_rows(matrix)
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(names)))
    ax.set_yticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    ax.tick_params(length=0)

    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            if norm[i, j] >= 0.2 or i == j:
                color = "white" if norm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color=color)
    return im


def main():
    parser = argparse.ArgumentParser(description="Plot RadioML edge/collaborative confusion matrices.")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--edge_model_path", required=True)
    parser.add_argument("--cloud_url", default="http://127.0.0.1:8000")
    parser.add_argument("--edge_model_name", default="real_cnn1d_radioml")
    parser.add_argument("--num_classes", type=int, default=11)
    parser.add_argument("--threshold", type=float, default=0.98)
    parser.add_argument("--snr", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--normalize_iq", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="paper_figures/radioml_confusion_snr12.png")
    args = parser.parse_args()

    targets, edge_preds, collab_preds, names = run_inference(args)
    edge_matrix = confusion_matrix_np(targets, edge_preds, args.num_classes)
    collab_matrix = confusion_matrix_np(targets, collab_preds, args.num_classes)

    edge_acc = (targets == edge_preds).mean() * 100.0
    collab_acc = (targets == collab_preds).mean() * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9), constrained_layout=True)
    im = plot_panel(axes[0], edge_matrix, names, f"Edge-only, SNR={args.snr} dB ({edge_acc:.2f}%)")
    plot_panel(axes[1], collab_matrix, names, f"Collaborative, T={args.threshold:g} ({collab_acc:.2f}%)")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86)
    cbar.set_label("Normalized count")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved to {output.resolve()}")


if __name__ == "__main__":
    main()
