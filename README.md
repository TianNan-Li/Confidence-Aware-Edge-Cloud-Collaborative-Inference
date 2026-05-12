# Budget-Constrained Edge-Cloud Inference for Wireless Signal Sensing

This repository contains code for adaptive edge-cloud collaborative inference
for wireless signal sensing. A lightweight edge model handles high-confidence
samples locally, while low-confidence samples are batched and uploaded to a
high-capacity cloud model. The adaptive controller runs at deployment time and
does not require ground-truth labels.

## Highlights

- Backbone-agnostic edge-cloud inference pipeline.
- Label-free adaptive cloud-budget control.
- Asynchronous HTTP pipeline with low-confidence sample batching.
- Training scripts for teacher/student models and real deployment evaluation.
- Reproducibility utilities for summarizing deployment results.

## Repository Layout

```text
configs/        Example experiment and dataset configuration files.
docs/           Data, weight, deployment, and reproduction notes.
real_deploy/    Cloud server and edge client for real HTTP deployment.
results/        Small CSV summaries used for reference.
scripts/        Training, plotting, and result summarization scripts.
src/            Data loaders, models, distillation utilities, and core logic.
```

## Installation

```bash
conda create -n edgecloud python=3.11
conda activate edgecloud
pip install -r requirements.txt
```

Install the PyTorch build appropriate for your CUDA/CPU environment before
training large models.

## Data and Weights

Datasets and trained weights are not included in Git.

- See `docs/DATA.md` for the expected dataset layout.
- See `docs/MODEL_WEIGHTS.md` for the expected weight layout.
- Copy `configs/datasets.example.json` to `configs/datasets.json` and edit
  paths if you want to run from a config file.

## Quick Start: Real Deployment Evaluation

Start the cloud server:

```bash
python real_deploy/cloud_server.py \
  --dataset_type radioml \
  --num_classes 11 \
  --cloud_model_name complex_cnn1d_radioml \
  --cloud_model_path weights/radioml_cloud/pretrained_server_model.pth \
  --host 0.0.0.0 \
  --port 8000
```

Run the edge client:

```bash
python real_deploy/edge_client.py \
  --dataset_type radioml \
  --num_classes 11 \
  --edge_model_name real_cnn1d_radioml \
  --data_path data/radioml/RML2016.10a_dict_optimized.pkl \
  --edge_model_path weights/radioml_edge/kd_trained_models/client_001_kd_model.pth \
  --cloud_url http://127.0.0.1:8000 \
  --threshold 0.90 \
  --adaptive_threshold \
  --target_cloud_ratio 0.15 \
  --batch_size 32 \
  --cloud_flush_size 32 \
  --max_pending_cloud 4 \
  --radioml_snr_min 10 \
  --radioml_snr_max 18 \
  --normalize_iq \
  --num_batches 0 \
  --save_path outputs/radioml_adaptive_cr015
```

More commands are provided in `docs/REPRODUCE.md`.

## Notes on Public Release

This repository is intended to release code and reproducibility scripts. Raw
datasets, trained weights, and full local experiment folders are intentionally
excluded to avoid redistributing large or restricted artifacts.

## Citation

If this repository helps your research, please cite the associated paper:

```bibtex
@article{li2026budget,
  title  = {Budget-Constrained Edge-Cloud Inference for Wireless Signal Sensing},
  author = {Li, Haomin},
  year   = {2026}
}
```
