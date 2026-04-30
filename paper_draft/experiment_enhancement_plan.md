# Experiment Enhancement Plan

This document lists the additional experiments and theoretical checks that can strengthen the IEEE Internet of Things Journal submission.

## 1. Core Claims to Support

The paper should support four claims:

1. Confidence-aware offloading reduces cloud invocation ratio with controllable accuracy loss.
2. Batch aggregation reduces HTTP request overhead.
3. Asynchronous cloud requests hide communication latency and improve wall-clock throughput.
4. The framework is transferable across wireless signal recognition datasets.

## 2. Required Tables

### Table A: Link11 Accuracy-Latency Tradeoff

Already available:

| Threshold | Accuracy | Cloud ratio | HTTP requests | Wall time | Latency |
|---:|---:|---:|---:|---:|---:|
| 1.01 | 88.63% | 100.00% | - | 178.44 s | 14.162 ms |
| 0.80 | 84.83% | 1.48% | 6 | 2.76 s | 0.219 ms |
| 0.90 | 84.98% | 2.39% | 10 | 2.67 s | 0.212 ms |
| 0.95 | 86.17% | 5.15% | 20 | 4.45 s | 0.353 ms |

Recommended addition:

- Run thresholds `0.70`, `0.85`, `0.975` if time permits.
- This makes the tradeoff curve smoother.

### Table B: Link11 Deployment Mechanism Ablation

Already available at threshold `0.80`:

| Method | Wall time | Speedup |
|---|---:|---:|
| Naive synchronous | 40.57 s | 1.00x |
| Synchronous aggregation | 4.53 s | 8.95x |
| Asynchronous aggregation | 2.76 s | 14.70x |

Recommended addition:

- Repeat at threshold `0.95`.
- This shows the mechanism still works when cloud ratio is higher.

### Table C: Cloud Flush Size Sensitivity

Run Link11 with threshold `0.95` and asynchronous mode:

| cloud_flush_size | Expected effect |
|---:|---|
| 8 | more HTTP requests, lower waiting before upload |
| 16 | balanced |
| 32 | current default |
| 64 | fewer HTTP requests, possible tail waiting |

Suggested commands only change:

```powershell
--threshold 0.95
--cloud_flush_size 8
--save_path D:\轻量化\real_deploy_results_link11_full_t095_async8
```

Then repeat for `16`, `32`, and `64`.

### Table D: Max Pending Cloud Requests Sensitivity

Run Link11 with threshold `0.95`, `cloud_flush_size=32`:

| max_pending_cloud | Expected effect |
|---:|---|
| 1 | almost no parallel cloud requests |
| 2 | moderate overlap |
| 4 | current default |
| 8 | may improve or saturate network/cloud |

Suggested commands only change:

```powershell
--threshold 0.95
--cloud_flush_size 32
--max_pending_cloud 1
--save_path D:\轻量化\real_deploy_results_link11_full_t095_async32_p1
```

Then repeat for `2`, `4`, and `8`.

### Table E: RML2016 Transferability

Already available:

| Threshold | Accuracy | Cloud ratio | Wall time | Speedup |
|---:|---:|---:|---:|---:|
| 1.01 | 47.88% | 100.00% | 17.27 s | 1.00x |
| 0.80 | 46.43% | 13.36% | 2.75 s | 6.29x |
| 0.90 | 47.17% | 28.38% | 5.06 s | 3.41x |
| 0.95 | 47.48% | 47.74% | 7.27 s | 2.38x |

This table is enough as a supplementary transferability experiment.

## 3. Recommended Figures

1. Accuracy versus cloud invocation ratio.
2. Wall time versus cloud invocation ratio.
3. HTTP request count versus cloud flush size.
4. Latency breakdown: edge time, HTTP round-trip, cloud compute, total wall time.

## 4. Strongest Submission Story

The main story should not be "the model is more accurate than all baselines." The stronger and safer story is:

- The cloud teacher is accurate but slow.
- The edge student is fast but weaker on uncertain samples.
- Confidence-aware offloading creates a controllable accuracy-latency tradeoff.
- Batch aggregation and asynchronous pipelining are necessary for real deployment.
- Real deployment on a local edge computer and rented cloud server validates the system-level gain.

## 5. Minimum Extra Experiments Before Submission

If time is limited, run only these four extra Link11 experiments:

1. `threshold=0.95`, `cloud_flush_size=8`, `max_pending_cloud=4`
2. `threshold=0.95`, `cloud_flush_size=16`, `max_pending_cloud=4`
3. `threshold=0.95`, `cloud_flush_size=64`, `max_pending_cloud=4`
4. `threshold=0.95`, `cloud_flush_size=32`, `sync_cloud`

These experiments can support both aggregation sensitivity and asynchronous ablation at the stronger accuracy setting.
