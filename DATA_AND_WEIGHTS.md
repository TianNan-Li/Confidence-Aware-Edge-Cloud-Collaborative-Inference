# Data and Model Weights

Large datasets and model checkpoints are not stored in this repository.

## Expected Local Data

Place datasets under your local workspace, for example:

```text
D:\轻量化\数据集\link11_route_two_receivers_data.pkl
D:\轻量化\数据集\rml2016_style_fixed_SNR6-18dB.pkl
D:\轻量化\数据集\RadioML2016.10A\RML2016.10a_dict.pkl
```

## Expected Model Weights

The real deployment scripts expect trained teacher and student checkpoints:

```text
project\result\complex_complex_resnet50_link11_...\pretrained_server_model.pth
project\result\complex_complex_resnet50_link11_...\kd_trained_models\client_001_kd_model.pth
project\result\complex_complex_resnet50_rml2016_...\pretrained_server_model.pth
project\result\complex_complex_resnet50_rml2016_...\kd_trained_models\client_001_kd_model.pth
```

## Upload Package

For real cloud deployment, prepare an upload package that contains:

```text
edge_cloud_complete_experiment/
data/
weights/
```

Do not commit this upload package to GitHub if it contains `.pkl`, `.mat`, or `.pth` files.

## Public Benchmark Note

For comparison with collaborative automatic modulation classification studies, use the standard RadioML2016.10A dataset where possible. The six-class RML2016 subset used in preliminary experiments is not identical to the standard 11-class benchmark.
