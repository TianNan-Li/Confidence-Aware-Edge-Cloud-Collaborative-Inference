# Confidence-Aware Edge-Cloud Collaborative Inference

This repository contains experiment code and paper draft material for confidence-aware edge-cloud collaborative inference for wireless signal recognition.

## Core Idea

The edge device runs a lightweight student model for local inference. High-confidence samples are accepted locally, while low-confidence samples are accumulated and asynchronously uploaded to a cloud teacher model. The design targets real edge-cloud deployment, where HTTP round-trip latency and request granularity can dominate end-to-end performance.

## Main Features

- Confidence-aware selective cloud offloading.
- Teacher-student edge/cloud model structure.
- Low-confidence sample batch aggregation.
- Asynchronous HTTP edge-cloud inference pipeline.
- Real deployment scripts for local edge client and GPU cloud server.
- IEEE IoT-J style paper draft and experimental design notes.

## Repository Structure

```text
configs/              Experiment configuration examples
real_deploy/          Real edge-cloud deployment server/client scripts
scripts/              Experiment orchestration and result collection scripts
src/                  Model, dataset, distillation, and collaborative inference code
paper_draft/          IEEE-style LaTeX draft and experiment design notes
tables/               Result table templates
```

## Real Deployment

Start the cloud server on a GPU server:

```bash
python real_deploy/cloud_server.py \
  --dataset_type link11 \
  --num_classes 7 \
  --cloud_model_path /path/to/pretrained_server_model.pth \
  --host 0.0.0.0 \
  --port 8000
```

Run the edge client locally:

```powershell
python real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\path\to\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\path\to\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.95 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\path\to\results
```

See `paper_draft/iotj_cloud_server_commands.md` and `paper_draft/iotj_experiment_commands.md` for more complete command sets.

## Notes

Datasets and model weights are not included because they are large. See `DATA_AND_WEIGHTS.md`.
