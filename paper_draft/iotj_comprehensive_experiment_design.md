# Comprehensive Experiment Design for IEEE Internet of Things Journal

This document upgrades the current real deployment experiments into a complete experimental system suitable for an IEEE Internet of Things Journal submission.

## 1. Experimental Philosophy

The paper should not rely on a single dataset or a single speedup number. A strong IoT-J experiment section should answer five reviewer questions:

1. Does the method work on the main target dataset?
2. Does it generalize to another wireless signal recognition task?
3. Does it remain useful under degraded channel/noise conditions?
4. Which part of the system actually causes the speedup?
5. How sensitive is the method to deployment parameters?

Therefore, the final experiment section should include:

- Multi-dataset evaluation.
- Noise robustness evaluation.
- Threshold tradeoff evaluation.
- Deployment mechanism ablation.
- System parameter sensitivity.
- Real edge-cloud deployment validation.

## 2. Dataset Plan

### Dataset 1: Link11 Main Dataset

Role: primary dataset and main contribution evidence.

Status:

- Data available: `D:\轻量化\数据集\link11_route_two_receivers_data.pkl`
- Cloud weight available: `project\result\complex_complex_resnet50_link11_20251213_131132\pretrained_server_model.pth`
- Edge KD weight available: `project\result\complex_complex_resnet50_link11_20251213_131132\kd_trained_models\client_001_kd_model.pth`
- Existing real deployment results: complete.

Use in paper:

- Main accuracy-latency table.
- Deployment mechanism ablation.
- Noise robustness experiments.
- Parameter sensitivity experiments.

### Dataset 2: RML2016 Six-Class Subset

Role: cross-task transferability validation.

Status:

- Data available: `D:\轻量化\数据集\rml2016_style_fixed_SNR6-18dB.pkl`
- Cloud weight available: `project\result\complex_complex_resnet50_rml2016_20251212_105404\pretrained_server_model.pth`
- Edge KD weight available: `project\result\complex_complex_resnet50_rml2016_20251212_105404\kd_trained_models\client_001_kd_model.pth`
- Existing real deployment results: complete.

Important writing note:

- This is a six-class subset, not the standard 11-class RadioML task.
- Current cloud-only accuracy is 47.88%, so this dataset should be used as transferability and efficiency evidence, not as the main accuracy highlight.

### Dataset 3: Radar Emitter Individual Identification

Role: third dataset to strengthen generality.

Status:

- Weights available:
  - Cloud: `project\result\complex_complex_resnet50_radar_20251124_180624\pretrained_server_model.pth`
  - Edge: `project\result\complex_complex_resnet50_radar_20251124_180624\kd_trained_models\client_001_kd_model.pth`
- Expected data path from training config:
  - `RadarDataset_20251124_144839_161000samples_Repeat1.mat`
- Current issue:
  - The `.mat` dataset file is not found in the current workspace.

Required action:

- Find or regenerate `RadarDataset_20251124_144839_161000samples_Repeat1.mat`.
- Put it under:

```text
D:\轻量化\数据集\Radar Emitter Individual Identification\dataGen\
```

Recommended paper use:

- If cloud-only accuracy is reasonable, include it as a third dataset table.
- If accuracy is unstable, include it as a supplementary deployment case.

## 3. Main Experiment Matrix

### Experiment Group A: Link11 Main Accuracy-Latency Tradeoff

Purpose:

- Show confidence-aware offloading trades accuracy for latency and cloud load.

Already available:

| Threshold | Accuracy | Cloud ratio | Wall time | Speedup vs pure cloud |
|---:|---:|---:|---:|---:|
| 1.01 | 88.63% | 100.00% | 178.44 s | 1.00x |
| 0.80 | 84.83% | 1.48% | 2.76 s | 64.65x |
| 0.90 | 84.98% | 2.39% | 2.67 s | 66.95x |
| 0.95 | 86.17% | 5.15% | 4.45 s | 40.11x |

Recommended addition:

- `threshold=0.70`
- `threshold=0.85`
- `threshold=0.975`

This produces a smoother accuracy-cloud ratio curve.

### Experiment Group B: Link11 Deployment Mechanism Ablation

Purpose:

- Prove speedup comes from batch aggregation and asynchronous pipelining, not accidental measurement.

Already available at `threshold=0.80`:

| Method | Accuracy | Cloud ratio | Wall time | Speedup |
|---|---:|---:|---:|---:|
| Naive sync | 84.83% | 1.48% | 40.57 s | 1.00x |
| Sync aggregation | 84.83% | 1.48% | 4.53 s | 8.95x |
| Async aggregation | 84.83% | 1.48% | 2.76 s | 14.70x |

Recommended addition:

- Repeat sync aggregation at `threshold=0.95`.
- Compare with existing async result at `threshold=0.95`.

### Experiment Group C: Noise Robustness on Link11

Purpose:

- Show the system adapts to harder channel conditions by increasing cloud invocation.
- This is very important for IoT-J because it moves the experiment closer to realistic wireless environments.

Run test-time AWGN noise:

| Noise SNR | Thresholds |
|---:|---|
| clean | 0.80, 0.90, 0.95 |
| 20 dB | 0.90, 0.95 |
| 15 dB | 0.90, 0.95 |
| 10 dB | 0.90, 0.95 |
| 5 dB | 0.90, 0.95 |

Expected trend:

- Accuracy decreases as SNR decreases.
- Cloud ratio increases because the edge model becomes less confident.
- Collaborative inference should degrade more gracefully than edge-only inference.

### Experiment Group D: Cloud Buffer Size Sensitivity

Purpose:

- Show aggregation size is a deployment parameter with a predictable tradeoff.

Use Link11, `threshold=0.95`, async mode:

| cloud_flush_size |
|---:|
| 8 |
| 16 |
| 32 |
| 64 |

Metrics:

- HTTP request count.
- Average samples per request.
- Wall-clock time.
- Tail latency behavior.

Expected trend:

- Smaller buffer: more requests, less waiting.
- Larger buffer: fewer requests, possible tail waiting.
- `32` should be a reasonable balance.

### Experiment Group E: Pending Cloud Request Sensitivity

Purpose:

- Show asynchronous pipeline has a saturation point.

Use Link11, `threshold=0.95`, `cloud_flush_size=32`:

| max_pending_cloud |
|---:|
| 1 |
| 2 |
| 4 |
| 8 |

Expected trend:

- `1`: limited overlap.
- `2/4`: better overlap.
- `8`: may saturate network/cloud and give little extra gain.

### Experiment Group F: RML2016 Transferability

Purpose:

- Show the same deployment framework can transfer to another wireless signal classification task.

Already available:

| Threshold | Accuracy | Cloud ratio | Wall time | Speedup vs pure cloud |
|---:|---:|---:|---:|---:|
| 1.01 | 47.88% | 100.00% | 17.27 s | 1.00x |
| 0.80 | 46.43% | 13.36% | 2.75 s | 6.29x |
| 0.90 | 47.17% | 28.38% | 5.06 s | 3.41x |
| 0.95 | 47.48% | 47.74% | 7.27 s | 2.38x |

Recommended addition:

- Optional RML2016 SNR split experiments using `radioml_snr_min/radioml_snr_max`, e.g. 6-10 dB, 10-14 dB, 14-18 dB.

### Experiment Group G: Radar Third Dataset

Purpose:

- Strengthen multi-dataset evidence.

Required before running:

- Recover or regenerate the Radar `.mat` file.
- Copy Radar weights to server upload package.
- Start cloud server with Radar model.

Minimum Radar matrix:

| Threshold |
|---:|
| 1.01 |
| 0.80 |
| 0.90 |
| 0.95 |

If results are good:

- Include Radar in the main multi-dataset table.

If results are weak:

- Include Radar in supplementary discussion and focus on deployment feasibility.

## 4. Minimum Experiments Needed for a Strong IoT-J Submission

If time is limited, run the following additional experiments first:

1. Link11 noise robustness:
   - SNR 20, 15, 10, 5 dB at threshold 0.95.
2. Link11 flush size sensitivity:
   - `cloud_flush_size = 8, 16, 64` at threshold 0.95.
3. Link11 async sensitivity:
   - `max_pending_cloud = 1, 2, 8` at threshold 0.95.
4. Link11 sync ablation:
   - threshold 0.95 with `--sync_cloud`.
5. Radar:
   - only after the `.mat` file is available.

This gives enough evidence for:

- multi-scenario robustness,
- deployment parameter sensitivity,
- mechanism ablation,
- real edge-cloud system validity.

## 5. Recommended Paper Tables and Figures

### Tables

1. Dataset summary table.
2. Model complexity table: edge model vs cloud model.
3. Link11 main results.
4. Link11 deployment mechanism ablation.
5. Link11 noise robustness.
6. Parameter sensitivity table.
7. Cross-dataset transferability table: Link11, RML2016, Radar.

### Figures

1. System architecture.
2. Accuracy vs cloud invocation ratio.
3. Wall time vs cloud invocation ratio.
4. Noise SNR vs accuracy/cloud ratio.
5. cloud_flush_size vs HTTP request count.
6. max_pending_cloud vs wall time.

## 6. How to Write the Final Claim

Avoid claiming that the model is universally more accurate than all baselines. The stronger claim is:

> The proposed framework provides a practical and tunable edge-cloud collaborative inference mechanism for IoT-oriented wireless signal recognition. It substantially reduces cloud invocation and end-to-end latency while preserving accuracy, and its deployment optimizations are validated under real networked edge-cloud execution.

This claim is well supported by the current and proposed experiments.
