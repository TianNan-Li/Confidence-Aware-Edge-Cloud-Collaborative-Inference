# Reproducing the Experiments

The commands below use relative paths and assume that datasets and weights
follow `docs/DATA.md` and `docs/MODEL_WEIGHTS.md`.

## Environment

```bash
conda create -n edgecloud python=3.11
conda activate edgecloud
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build that matches your GPU driver if you plan
to train or serve models on GPU.

## Train RadioML Teacher

```bash
python scripts/train_radioml10a.py \
  --data_path data/radioml/RML2016.10a_dict_optimized.pkl \
  --save_dir weights/radioml_cloud \
  --num_classes 11 \
  --radioml_snr_min 10 \
  --radioml_snr_max 18 \
  --batch_size 256 \
  --teacher_model complex_cnn1d_radioml \
  --student_model real_cnn1d_radioml \
  --teacher_epochs 30 \
  --teacher_patience 6 \
  --teacher_lr 1e-3 \
  --weight_decay 1e-4 \
  --normalize_iq \
  --skip_student
```

## Train RadioML Edge Student

```bash
python scripts/train_radioml10a.py \
  --data_path data/radioml/RML2016.10a_dict_optimized.pkl \
  --save_dir weights/radioml_edge \
  --num_classes 11 \
  --radioml_snr_min 10 \
  --radioml_snr_max 18 \
  --batch_size 256 \
  --teacher_model complex_cnn1d_radioml \
  --student_model real_cnn1d_radioml \
  --skip_teacher \
  --teacher_init weights/radioml_cloud/pretrained_server_model.pth \
  --student_epochs 6 \
  --student_patience 3 \
  --student_lr 3e-4 \
  --weight_decay 1e-4 \
  --kd_temperature 4.0 \
  --kd_alpha 0.4 \
  --normalize_iq
```

The student checkpoint is saved as:

```text
weights/radioml_edge/kd_trained_models/client_001_kd_model.pth
```

You can either use this path directly or copy it to:

```text
weights/radioml_edge/client_001_kd_model.pth
```

## Run Adaptive Edge-Cloud Inference

Start the cloud model:

```bash
python real_deploy/cloud_server.py \
  --dataset_type radioml \
  --num_classes 11 \
  --cloud_model_name complex_cnn1d_radioml \
  --cloud_model_path weights/radioml_cloud/pretrained_server_model.pth \
  --host 0.0.0.0 \
  --port 8000
```

Run the edge-side client:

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

## Summarize Results

```bash
python scripts/summarize_real_deploy_results.py \
  --root . \
  --output results/real_deploy_summary.csv
```

The public repository includes a small CSV summary under `results/` for
reference. Raw per-run result folders are intentionally excluded.

## Optional Windows Runner

On Windows PowerShell, after starting the cloud server, you can run:

```powershell
.\scripts\run_radioml_wireless.ps1 -CloudUrl http://127.0.0.1:8000 -Quick
```
