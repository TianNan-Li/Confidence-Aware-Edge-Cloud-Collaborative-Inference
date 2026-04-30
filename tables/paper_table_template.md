# Paper Table Template

## Table 1. Main Comparison

| Dataset | Method | Accuracy (%) | Cloud Ratio (%) | Latency (ms/sample) | Speedup vs Cloud |
|---|---|---:|---:|---:|---:|
| RML2016 | Edge-only |  | 0.00 |  |  |
| RML2016 | Cloud-only |  | 100.00 |  | 1.00 |
| RML2016 | Ours |  |  |  |  |
| Link11 | Edge-only |  | 0.00 |  |  |
| Link11 | Cloud-only |  | 100.00 |  | 1.00 |
| Link11 | Ours |  |  |  |  |
| Radar | Edge-only |  | 0.00 |  |  |
| Radar | Cloud-only |  | 100.00 |  | 1.00 |
| Radar | Ours |  |  |  |  |

## Table 2. Ablation Study

| Variant | Dynamic Calibration | Learned Threshold | Temporal Context | Online Update | Accuracy (%) | Cloud Ratio (%) | Latency |
|---|---|---|---|---|---:|---:|---:|
| Fixed threshold | No | No | No | No |  |  |  |
| AutoCalib only | Yes | No | No | No |  |  |  |
| Learned no online | Yes | Yes | Yes | No |  |  |  |
| Full method | Yes | Yes | Yes | Yes |  |  |  |
| No temporal context | Yes | Yes | No | Yes |  |  |  |

## Table 3. Network Sensitivity

| Cloud Latency (ms) | Accuracy (%) | Cloud Ratio (%) | Latency (ms/sample) |
|---:|---:|---:|---:|
| 5 |  |  |  |
| 10 |  |  |  |
| 30 |  |  |  |
| 50 |  |  |  |

