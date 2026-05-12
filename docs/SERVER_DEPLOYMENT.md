# Server Deployment Notes

The original experiments used a high-performance cloud-side GPU server and a
local edge-side client connected through a wireless edge-cloud link. The code
does not depend on a specific cloud provider.

Minimum recommended cloud-side setup:

- NVIDIA GPU with CUDA support for cloud model inference.
- Python environment matching `requirements.txt`.
- Network access from the edge-side client to the cloud server's HTTP port.

Example cloud command:

```bash
python real_deploy/cloud_server.py \
  --dataset_type radioml \
  --num_classes 11 \
  --cloud_model_name complex_cnn1d_radioml \
  --cloud_model_path weights/radioml_cloud/pretrained_server_model.pth \
  --host 0.0.0.0 \
  --port 8000
```

For secure deployments, place the server behind SSH port forwarding, a VPN, or
a private network endpoint instead of exposing the Flask service directly to
the public internet.
