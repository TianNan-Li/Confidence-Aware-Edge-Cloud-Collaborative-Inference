# Model Weights

Trained weights are not committed to this repository because they are large
binary files and may be tied to dataset redistribution constraints.

Use this layout if you train locally or download weights from a separate
release archive:

```text
weights/
├─ radioml_cloud/
│  └─ pretrained_server_model.pth
├─ radioml_edge/
│  └─ client_001_kd_model.pth
├─ link11_cloud/
│  └─ pretrained_server_model.pth
├─ link11_edge/
│  └─ client_001_kd_model.pth
├─ lora_cloud/
│  └─ pretrained_server_model.pth
└─ lora_edge/
   └─ client_001_kd_model.pth
```

Recommended release practice:

- Keep `*.pth` files out of Git.
- Publish selected final weights through GitHub Releases, Zenodo, or another
  artifact host only if the dataset and model licenses allow redistribution.
- Include checksums for any external weight archive.
