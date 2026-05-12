#!/usr/bin/env python3
import argparse
import base64
import json
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request


def add_src_to_path():
    import sys

    src = Path(__file__).resolve().parents[1] / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


add_src_to_path()

from edge_cloud_collaborative import EdgeCloudCollaborativeInference  # noqa: E402
from project import create_model_by_type  # noqa: E402


app = Flask(__name__)
STATE = {}


def load_state_dict(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def decode_array(payload):
    raw = base64.b64decode(payload["array_b64"])
    arr = np.frombuffer(raw, dtype=np.dtype(payload["dtype"]))
    return arr.reshape(payload["shape"])


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "ok": True,
            "dataset_type": STATE["dataset_type"],
            "cloud_model_name": STATE["cloud_model_name"],
            "device": str(STATE["device"]),
            "num_classes": STATE["num_classes"],
        }
    )


@app.route("/infer", methods=["POST"])
def infer():
    started = time.time()
    payload = request.get_json(force=True)
    arr = decode_array(payload)
    inputs = torch.from_numpy(arr).to(STATE["device"])

    with torch.no_grad():
        if STATE["dataset_type"] == "radioml" and STATE["cloud_model_name"] == "complex_cnn1d_radioml":
            prepared = inputs
        else:
            prepared = STATE["system"].preprocess_for_cloud_model(inputs)
        logits = STATE["cloud_model"](prepared)
        preds = logits.argmax(dim=1)
        probs = torch.softmax(logits, dim=1)
        confidences = probs.max(dim=1).values

    elapsed_ms = (time.time() - started) * 1000
    return jsonify(
        {
            "predictions": preds.detach().cpu().tolist(),
            "confidences": confidences.detach().cpu().tolist(),
            "server_compute_ms": elapsed_ms,
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_type", required=True)
    parser.add_argument("--num_classes", type=int, required=True)
    parser.add_argument("--cloud_model_path", required=True)
    parser.add_argument("--cloud_model_name", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.dataset_type == "lora_rffi":
        default_model_name = "real_cnn1d_lora_rffi"
    elif args.dataset_type != "ads":
        default_model_name = f"complex_resnet50_{args.dataset_type}"
    else:
        default_model_name = "complex_resnet50_ads"
    model_name = args.cloud_model_name or default_model_name
    cloud_model = create_model_by_type(model_name, args.num_classes, args.dataset_type).to(device)
    state_dict = load_state_dict(args.cloud_model_path, device)
    cloud_model.load_state_dict(state_dict, strict=False)
    cloud_model.eval()

    system = EdgeCloudCollaborativeInference(
        edge_model=cloud_model,
        cloud_model=cloud_model,
        device=device,
        dataset_type=args.dataset_type,
        use_learned_threshold=False,
        enable_pipeline=False,
    )

    STATE.update(
        {
            "dataset_type": args.dataset_type,
            "cloud_model_name": model_name,
            "num_classes": args.num_classes,
            "device": device,
            "cloud_model": cloud_model,
            "system": system,
        }
    )

    print(json.dumps({"event": "cloud_server_ready", "host": args.host, "port": args.port}, ensure_ascii=False))
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
