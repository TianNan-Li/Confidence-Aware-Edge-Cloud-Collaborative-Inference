# Cloud Server Commands for IoT-J Experiments

Use these commands on the rented GPU server. Only one cloud server should occupy port `8000` at a time.

## 1. Link11 Cloud Server

Run this for all Link11 clean, noise, threshold, flush-size, and async-sensitivity experiments.

```bash
cd /hy-tmp/server_upload_package

python edge_cloud_complete_experiment/real_deploy/cloud_server.py \
  --dataset_type link11 \
  --num_classes 7 \
  --cloud_model_path /hy-tmp/server_upload_package/weights/link11/pretrained_server_model.pth \
  --host 0.0.0.0 \
  --port 8000
```

Local tunnel:

```powershell
ssh -p 20162 -L 8000:127.0.0.1:8000 root@i-2.gpushare.com
```

Health check:

```powershell
curl http://127.0.0.1:8000/health
```

## 2. RML2016 Cloud Server

Run this for RML2016 threshold and SNR-split experiments.

```bash
cd /hy-tmp/server_upload_package

python edge_cloud_complete_experiment/real_deploy/cloud_server.py \
  --dataset_type rml2016 \
  --num_classes 6 \
  --cloud_model_path /hy-tmp/server_upload_package/weights/rml2016/pretrained_server_model.pth \
  --host 0.0.0.0 \
  --port 8000
```

## 3. Radar Cloud Server

Run this only after adding Radar weights and the Radar `.mat` dataset to the upload package.

Expected server files:

```text
/hy-tmp/server_upload_package/data/RadarDataset_20251124_144839_161000samples_Repeat1.mat
/hy-tmp/server_upload_package/weights/radar/pretrained_server_model.pth
/hy-tmp/server_upload_package/weights/radar/client_001_kd_model.pth
```

Command:

```bash
cd /hy-tmp/server_upload_package

python edge_cloud_complete_experiment/real_deploy/cloud_server.py \
  --dataset_type radar \
  --num_classes 7 \
  --cloud_model_path /hy-tmp/server_upload_package/weights/radar/pretrained_server_model.pth \
  --host 0.0.0.0 \
  --port 8000
```

## 4. Switching Datasets

When switching from Link11 to RML2016 or Radar:

1. Stop the current cloud server with `Ctrl+C`.
2. Start the new cloud server command.
3. Keep or reopen the SSH tunnel.
4. Run the corresponding local edge client commands.

Noise robustness experiments do not require changing the cloud server. The noisy samples are generated on the edge client and uploaded to the same cloud endpoint.
