# Real Edge-Cloud Deployment Experiment

This folder runs a real split deployment:
- Cloud server: `cloud_server.py` loads the teacher/cloud model and exposes HTTP inference.
- Edge client: `edge_client.py` loads the student/edge model, keeps confident samples locally, and uploads low-confidence samples to the cloud.

The updated client supports cross-batch cloud aggregation and asynchronous HTTP requests. This is closer to a real edge-cloud pipeline than sending one request immediately for every DataLoader batch.

## 1. Start Cloud Server

On the rented GPU server:

```bash
cd /hy-tmp/server_upload_package
python edge_cloud_complete_experiment/real_deploy/cloud_server.py \
  --dataset_type link11 \
  --num_classes 7 \
  --cloud_model_path /hy-tmp/server_upload_package/weights/link11/pretrained_server_model.pth \
  --host 0.0.0.0 \
  --port 8000
```

Check it on the server:

```bash
curl http://127.0.0.1:8000/health
```

If the public port is not open, keep using the SSH tunnel on your local PC:

```powershell
ssh -p 20162 -L 8000:127.0.0.1:8000 root@i-2.gpushare.com
```

## 2. Run Edge Client

On your local PC, keep the SSH tunnel window open, then run:

```powershell
cd D:\轻量化
python edge_cloud_complete_experiment\real_deploy\edge_client.py `
  --dataset_type link11 `
  --num_classes 7 `
  --data_path D:\轻量化\数据集\link11_route_two_receivers_data.pkl `
  --edge_model_path D:\轻量化\project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth `
  --cloud_url http://127.0.0.1:8000 `
  --threshold 0.80 `
  --batch_size 32 `
  --cloud_flush_size 32 `
  --max_pending_cloud 4 `
  --num_batches 0 `
  --save_path D:\轻量化\real_deploy_results_link11_full_t080_async32
```

Useful parameters:
- `--cloud_flush_size 32`: accumulate 32 low-confidence samples before one cloud request.
- `--cloud_flush_size 64`: fewer HTTP requests, usually lower communication overhead, but cloud samples wait longer before being sent.
- `--max_pending_cloud 4`: allow up to 4 in-flight cloud HTTP requests while the edge keeps processing.
- `--sync_cloud`: disable async mode for an ablation baseline.

## 3. Output Metrics

The client writes `real_deploy_results.json`.

Key fields:
- `overall_accuracy`
- `edge_accuracy`
- `cloud_accuracy_on_uploaded`
- `cloud_ratio`
- `cloud_http_requests`
- `avg_cloud_samples_per_request`
- `avg_http_roundtrip_ms`
- `avg_latency_ms_per_sample`
- `total_wall_time_ms`

## 4. Suggested Ablation

Run the same threshold twice:

```powershell
# Synchronous baseline
python edge_cloud_complete_experiment\real_deploy\edge_client.py ... --threshold 0.80 --sync_cloud --cloud_flush_size 32

# Asynchronous pipeline
python edge_cloud_complete_experiment\real_deploy\edge_client.py ... --threshold 0.80 --cloud_flush_size 32 --max_pending_cloud 4
```

In the paper, report the change in wall time, average latency, cloud request count, and accuracy.
