# Real Edge-Cloud Deployment

This folder contains a minimal HTTP-based deployment used to measure real
edge-cloud inference latency.

- `cloud_server.py` loads a high-capacity cloud model and exposes `/infer`.
- `edge_client.py` loads a lightweight edge model, keeps high-confidence
  samples locally, and uploads low-confidence samples.
- The client supports adaptive cloud-budget control, asynchronous requests,
  and low-confidence sample batching.

## Start the Cloud Server

Run this on the cloud-side machine:

```bash
python real_deploy/cloud_server.py \
  --dataset_type radioml \
  --num_classes 11 \
  --cloud_model_name complex_cnn1d_radioml \
  --cloud_model_path weights/radioml_cloud/pretrained_server_model.pth \
  --host 0.0.0.0 \
  --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

If the cloud machine is not directly reachable, forward a local port to the
cloud-side `127.0.0.1:8000` by using your own SSH host and port.

## Run the Edge Client

Run this on the edge-side machine:

```bash
python real_deploy/edge_client.py \
  --dataset_type radioml \
  --num_classes 11 \
  --edge_model_name real_cnn1d_radioml \
  --data_path data/radioml/RML2016.10a_dict_optimized.pkl \
  --edge_model_path weights/radioml_edge/client_001_kd_model.pth \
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

Useful parameters:

- `--adaptive_threshold`: enables label-free deployment-time budget control.
- `--target_cloud_ratio`: target fraction of samples uploaded to the cloud.
- `--cloud_flush_size`: number of low-confidence samples per cloud request.
- `--max_pending_cloud`: maximum number of in-flight cloud HTTP requests.
- `--sync_cloud`: disables asynchronous execution for an ablation baseline.

## Output Metrics

The client writes `real_deploy_results.json` under `--save_path`.

Key fields include:

- `overall_accuracy`
- `edge_accuracy`
- `cloud_accuracy_on_uploaded`
- `cloud_ratio`
- `cloud_http_requests`
- `avg_cloud_samples_per_request`
- `avg_http_roundtrip_ms`
- `avg_latency_ms_per_sample`
- `total_wall_time_ms`
