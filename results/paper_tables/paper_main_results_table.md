| Dataset | Edge/Cloud Model | Method | Threshold | Accuracy (%) | Cloud Ratio (%) | Latency (ms/sample) | Speedup vs Cloud | Accuracy Drop vs Cloud (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Link11 | RealResNet20 | Collab, low offload | 0.8 | 84.83 | 1.48 | 3.220 | 4.40 | 3.80 |
| Link11 | RealResNet20 | Collab, async | 0.95 | 86.17 | 5.15 | 0.353 | 40.11 | 2.47 |
| Link11 | ComplexResNet50 | All-cloud | 1.01 | 88.63 | 100.00 | 14.162 | 1.00 | 0.00 |
| RadioML weak | RealResNet20 | Edge-only | 0 | 72.06 | 0.00 | 0.153 | 15.73 | 19.33 |
| RadioML weak | RealResNet20 | Collab, async | 0.995 | 87.13 | 56.30 | 0.825 | 2.91 | 4.27 |
| RadioML weak | ComplexCNN1D | All-cloud | 1.01 | 91.39 | 100.00 | 2.401 | 1.00 | 0.00 |
| RadioML strong | RealCNN1D | Edge-only | 0 | 92.42 | 0.00 | 0.216 | 7.88 | 1.15 |
| RadioML strong | RealCNN1D | Collab, async | 0.98 | 93.39 | 19.68 | 0.330 | 5.14 | 0.18 |
| RadioML strong | RealCNN1D | Collab, adaptive | 0.9 | 93.04 | 14.63 | 0.296 | 5.73 | 0.53 |
| RadioML strong | ComplexCNN1D | All-cloud | 1.01 | 93.58 | 100.00 | 1.971 | 1.00 | 0.00 |
