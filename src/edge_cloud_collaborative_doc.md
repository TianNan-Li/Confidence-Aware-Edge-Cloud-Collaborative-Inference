# 边-云协同推理系统代码说明文档

## 文件概述

**文件名**: `edge_cloud_collaborative.py`  
**总行数**: ~2248行  
**功能**: 实现上下文感知的边-云协同推理系统，支持在线学习动态阈值调整

---

## 代码结构总览

| 代码范围 | 模块/功能 | 说明 |
|---------|----------|------|
| 1-69 | 文件头注释 | 系统说明、使用方法、示例 |
| 71-81 | 导入依赖 | PyTorch、NumPy、线程等库 |
| 83-1387 | `EdgeCloudCollaborativeInference` 类 | 核心推理系统类 |
| 1390-2168 | `main()` 函数 | 主程序入口 |

---

## 详细代码说明

### 1. 文件头注释 (行 1-69)

```
功能说明、上下文感知机制介绍、框架适配说明、使用方法和示例命令
```

**作用**: 
- 说明系统的三个核心功能：边侧推理、动态路由、云侧推理
- 解释上下文感知机制的原理
- 提供完整的命令行使用示例

---

### 2. 依赖导入 (行 71-81)

```python
import torch, torch.nn, torch.nn.functional
import numpy as np
import time, threading
from concurrent.futures import ThreadPoolExecutor
```

**作用**: 导入深度学习、数值计算、并发处理等必要库

---

### 3. EdgeCloudCollaborativeInference 类 (行 83-1387)

这是系统的核心类，包含以下方法：

#### 3.1 `__init__()` (行 93-185)

```python
def __init__(self, edge_model, cloud_model, device, dataset_type='ads',
             cloud_latency_ms=50.0, bandwidth_mbps=100.0, ...)
```

**作用**: 
- 初始化边侧模型和云侧模型
- 设置网络参数（延迟、带宽）
- 初始化置信度历史、上下文窗口
- 构建可学习阈值网络（如果启用）
- 初始化在线学习相关的优化器和缓冲区

**关键属性**:
| 属性 | 说明 |
|------|------|
| `edge_model` | 边侧轻量模型 (real_resnet20) |
| `cloud_model` | 云侧强模型 (complex_resnet50) |
| `confidence_history` | 置信度历史记录 |
| `context_window_size` | 上下文窗口大小 |
| `threshold_net` | 可学习阈值调整网络 |
| `training_buffer` | 在线学习训练缓冲区 |

---

#### 3.2 `measure_model_latency()` (行 187-221)

```python
def measure_model_latency(self, input_shape, num_warmup=5, num_runs=10)
```

**作用**: 预热模型后，测量边侧和云侧模型的实际推理延迟

---

#### 3.3 `compute_adaptive_threshold()` (行 223-272)

```python
def compute_adaptive_threshold(self, base_threshold=0.9, target_cloud_ratio=0.05)
```

**作用**: 根据模型复杂度和延迟比自动计算初始阈值
- 云侧延迟高 → 提高阈值（增加上传，利用云侧高准确率）
- 边侧准确率低 → 提高阈值（增加上传，提高准确率）

**核心规则**: 阈值越高，上传越多（因为更多样本的置信度会低于阈值）

---

#### 3.4 `compute_confidence()` (行 274-286)

```python
def compute_confidence(self, logits: torch.Tensor) -> torch.Tensor
```

**作用**: 计算置信度 `p_max = max(Softmax(z))`

**公式**: 
$$p_{max} = \max_{i} \frac{e^{z_i}}{\sum_j e^{z_j}}$$

---

#### 3.5 `preprocess_for_edge_model()` (行 288-340)

```python
def preprocess_for_edge_model(self, inputs: torch.Tensor) -> torch.Tensor
```

**作用**: 为边侧模型预处理输入
- 处理复数/实数格式转换
- 适配不同数据集的输入格式

---

#### 3.6 `preprocess_for_cloud_model()` (行 342-513)

```python
def preprocess_for_cloud_model(self, inputs: torch.Tensor) -> torch.Tensor
```

**作用**: 为云侧模型预处理输入
- 转换为1通道复数格式 `[batch, 1, H, W]`
- 必要时进行尺寸插值

---

#### 3.7 `edge_inference()` (行 515-543)

```python
def edge_inference(self, inputs) -> Tuple[logits, predictions, inference_time]
```

**作用**: 
- 执行边侧模型推理
- 返回logits、预测结果和推理时间（毫秒）

---

#### 3.8 `cloud_inference()` (行 545-578)

```python
def cloud_inference(self, inputs) -> Tuple[predictions, total_time]
```

**作用**: 
- 模拟传输延迟
- 执行云侧模型推理
- 返回预测结果和总时间（传输+推理+网络延迟）

---

#### 3.9 `get_adjusted_threshold()` (行 580-622) - 启发式规则

```python
def get_adjusted_threshold(self, base_threshold, context_confidences) -> float
```

**作用**: 基于历史置信度动态调整阈值

**调整策略**:
- 历史置信度高（容易样本多）→ 降低阈值 → 减少上传（边侧表现良好）
- 历史置信度低（困难样本多）→ 提高阈值 → 增加上传（需要云侧辅助）
- 置信度波动大 → 减少调整幅度

**公式**:
$$T_{adj} = T_{base} - (μ_{hist} - T_{base}) × 0.3$$

---

#### 3.10 `_build_threshold_network()` (行 624-671)

```python
def _build_threshold_network(self) -> nn.Module
```

**作用**: 构建可学习的阈值调整网络（三层MLP）

**网络结构**:
```
输入 (context_window_size + 3) 
  → Linear(64) → ReLU 
  → Linear(32) → ReLU 
  → Linear(1)
输出: 阈值调整量
```

**输入特征**:
1. 历史置信度均值 (1维)
2. 历史置信度标准差 (1维)
3. 最近N个置信度序列 (context_window_size维)
4. 当前基础阈值T (1维)

---

#### 3.11 `get_adjusted_threshold_learned()` (行 673-716)

```python
def get_adjusted_threshold_learned(self, base_threshold, context_confidences) -> float
```

**作用**: 使用可学习网络计算调整后的阈值

**流程**:
1. 构建特征向量 `[mean, std, ctx_sequence, base_threshold]`
2. 网络前向传播得到调整量
3. 限制调整范围 `[-0.3, 0.3]`
4. 限制最终阈值范围 `[0.3, 0.95]`

---

#### 3.12 `_collect_training_sample()` (行 718-737)

```python
def _collect_training_sample(self, features, accuracy, cloud_ratio, latency_ms)
```

**作用**: 收集一条在线学习训练样本到缓冲区

**收集数据**:
- 输入特征
- 批次准确率
- 云侧调用率
- 延迟

---

#### 3.13 `_online_update()` (行 739-822)

```python
def _online_update(self, alpha=1.0, beta=0.5, gamma=0.01, min_samples=5) -> float
```

**作用**: 在线更新阈值调整网络

**损失函数**:
$$Loss = -α × Accuracy + β × Cloud\_Ratio + γ × Latency$$

**更新策略**:
1. 计算奖励: `reward = α×acc - β×cr - γ×lat`
2. 标准化奖励
3. 策略梯度更新: `loss = -(adjustment × normalized_reward).mean()`
4. 梯度裁剪 (max_norm=1.0)
5. 清空缓冲区

---

#### 3.14 `enable_online_learning()` (行 824-830)

```python
def enable_online_learning(self, enabled: bool = True)
```

**作用**: 启用/禁用在线学习模式

---

#### 3.15 `save_threshold_network()` / `load_threshold_network()` (行 832-874)

```python
def save_threshold_network(self, path: str)
def load_threshold_network(self, path: str) -> bool
```

**作用**: 保存/加载阈值网络权重

**保存内容**:
- model_state_dict
- optimizer_state_dict
- context_window_size

---

#### 3.16 `context_aware_inference()` (行 876-1010)

```python
def context_aware_inference(self, inputs, targets, threshold) -> Dict
```

**作用**: 上下文感知协同推理（核心函数）

**处理流程**:
```
1. 批量边侧推理 → 获取logits和预测
2. 计算置信度 → p_max = max(softmax(logits))
3. 更新置信度历史
4. 计算调整后阈值（启发式或可学习）
5. 路由决策 → cloud_mask = (confidence < threshold)
6. 处理边侧样本
7. 批量上传云侧样本
8. 收集在线学习数据（如果启用）
9. 触发在线更新（每10批次）
```

**返回结果**:
| 字段 | 说明 |
|------|------|
| predictions | 最终预测 |
| sources | 每个样本来源 ('edge'/'cloud') |
| confidences | 置信度列表 |
| edge_correct/cloud_correct | 正确数 |
| edge_count/cloud_count | 样本数 |
| edge_time/cloud_time | 推理时间 |
| adjusted_threshold | 调整后阈值 |

---

#### 3.17 `_upload_batch()` (行 1000-1012)

```python
def _upload_batch(self, sample_batch, results)
```

**作用**: 批量上传样本到云侧并更新结果

---

#### 3.18 `evaluate()` (行 1014-1029)

```python
def evaluate(self, dataloader, threshold, num_batches, enable_online_learning) -> Dict
```

**作用**: 评估接口，直接调用流水线模式

---

#### 3.19 `evaluate_pipeline()` (行 1031-1387) ⭐核心方法

```python
def evaluate_pipeline(self, dataloader, threshold, num_batches, enable_online_learning) -> Dict
```

**作用**: 流水线模式评估（边侧和云侧并行处理）

**时间线示例**:
```
批次1: [Edge1] → [路由1] → [Cloud1              ]
批次2:           [Edge2 ] → [路由2] → [Cloud2   ]
批次3:                      [Edge3 ] → [路由3] → ...
```

**代码结构**:

| 行范围 | 阶段 | 说明 |
|--------|------|------|
| 1050-1073 | 初始化 | 启用在线学习、重置统计 |
| 1093-1150 | 阶段1 | 当前批次边侧推理 |
| 1150-1178 | 阶段2 | 路由决策 |
| 1150-1220 | 阶段3 | 处理上一批次云侧结果 + 在线学习数据收集 |
| 1220-1250 | 阶段4 | 提交当前批次云侧任务 |
| 1258-1310 | 最后批次处理 | 处理最后一批云侧结果 |
| 1315-1387 | 结果汇总 | 计算指标、最终在线更新、返回结果 |

**在线学习集成点**:
1. 处理上一批次云侧结果时收集训练数据
2. 每10个批次触发一次网络更新
3. 评估结束处理剩余缓冲区

---

### 4. main() 函数 (行 1390-2168)

主程序入口，包含以下子模块：

#### 4.1 参数解析 (行 1400-1480)

```python
parser = argparse.ArgumentParser()
```

**参数分类**:

| 参数组 | 范围 | 主要参数 |
|--------|------|----------|
| 数据集参数 | 1489-1520 | dataset_type, data_path, num_classes |
| 模型路径 | 1522-1530 | edge_model_path, cloud_model_path |
| 推理参数 | 1532-1546 | batch_size, thresholds, num_batches |
| 网络模拟 | 1548-1558 | cloud_latency_ms, bandwidth_mbps |
| 上下文感知 | 1539-1556 | context_window_size, use_temporal_context, use_learned_threshold, enable_online_learning, threshold_net_path |
| 流水线参数 | 1558-1560 | pipeline_workers |

---

#### 4.2 设备检测 (行 1500-1520)

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

**作用**: 检测GPU可用性，设置计算设备

---

#### 4.3 数据集加载 (行 1540-1700)

**支持的数据集**:
| 数据集 | 加载类 | 默认路径 |
|--------|--------|----------|
| radioml | RadioMLDataset | ./data/radioml.pkl |
| rml2016 | RML2016Dataset | ./rml2016_style_*.pkl |
| link11 | Link11Dataset | ./data/link11.pkl |
| reii | REIIDataset | ./data/reii.pkl |
| radar | RadarDataset | ./data/radar.mat |
| ads | subDataset | ./data/ |

---

#### 4.4 模型加载 (行 1700-1800)

**边侧模型**:
```python
edge_model = create_model_by_type('real_resnet20_*', num_classes, dataset_type)
```

**云侧模型**:
```python
cloud_model = create_model_by_type('complex_resnet50_*', num_classes, dataset_type)
```

---

#### 4.5 系统初始化 (行 1940-1980)

```python
collaborative_system = EdgeCloudCollaborativeInference(
    edge_model=edge_model,
    cloud_model=cloud_model,
    device=device,
    ...
)
```

**可选操作**:
- 加载预训练阈值网络权重
- 自动阈值调整

---

#### 4.6 单独模型评估 (行 2000-2060)

**作用**: 分别评估边侧和云侧模型的单独准确率，作为基线对比

---

#### 4.7 协同推理实验 (行 2060-2100)

```python
for threshold in thresholds:
    results = collaborative_system.evaluate(
        test_loader,
        threshold=threshold,
        num_batches=args.num_batches,
        enable_online_learning=args.enable_online_learning
    )
```

**作用**: 遍历不同阈值，评估协同推理性能

---

#### 4.8 结果保存与输出 (行 2100-2168)

**输出内容**:
1. JSON格式实验结果
2. 阈值网络权重文件
3. 终端汇总打印

---

## 核心算法流程图

```
┌─────────────────────────────────────────────────────────────┐
│                    输入批次数据                               │
└─────────────────────────┬───────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              边侧推理 (real_resnet20)                        │
│              → logits, predictions, edge_time                │
└─────────────────────────┬───────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              计算置信度 p_max = max(softmax(logits))         │
└─────────────────────────┬───────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              更新置信度历史                                   │
└─────────────────────────┬───────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              计算调整后阈值 T_adj                             │
│              (启发式规则 或 可学习网络)                        │
└─────────────────────────┬───────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              路由决策                                         │
│              if p_max >= T_adj: → 边侧输出                   │
│              if p_max < T_adj:  → 云侧推理                   │
└──────────┬──────────────────────────────────┬───────────────┘
           ▼                                  ▼
┌──────────────────────┐          ┌─────────────────────────┐
│    边侧直接输出       │          │  云侧推理 (complex_resnet50)│
│    predictions[edge] │          │  predictions[cloud]       │
└──────────┬───────────┘          └────────────┬──────────────┘
           │                                   │
           └──────────────┬────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              合并结果                                         │
└─────────────────────────┬───────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              在线学习（如果启用）                              │
│              - 收集训练样本                                   │
│              - 每10批次更新网络                               │
└─────────────────────────────────────────────────────────────┘
```

---

## 在线学习机制详解

### 训练数据收集

每个批次处理完成后收集：
```python
{
    'features': [hist_mean, hist_std, ctx_sequence..., base_threshold],
    'accuracy': batch_accuracy,      # 0-1
    'cloud_ratio': batch_cloud_ratio, # 0-1
    'latency_ms': batch_latency       # 毫秒
}
```

### 更新策略

```python
# 计算奖励
reward = α × accuracy - β × cloud_ratio - γ × latency_normalized

# 标准化
rewards_normalized = (rewards - mean) / std

# 策略梯度损失
loss = -(adjustments × rewards_normalized).mean()

# 更新
optimizer.zero_grad()
loss.backward()
clip_grad_norm_(parameters, max_norm=1.0)
optimizer.step()
```

### 超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| α (alpha) | 1.0 | 准确率权重 |
| β (beta) | 0.5 | 云侧调用率权重 |
| γ (gamma) | 0.01 | 延迟权重 |
| min_samples | 5 | 最小更新样本数 |
| update_interval | 10 | 更新间隔（批次数） |

---

## 命令行使用示例

### 基础使用
```bash
python edge_cloud_collaborative.py \
    --dataset_type rml2016 \
    --edge_model_path ./models/edge.pth \
    --cloud_model_path ./models/cloud.pth
```

### 启用在线学习
```bash
python edge_cloud_collaborative.py \
    --dataset_type link11 \
    --edge_model_path ./models/edge.pth \
    --cloud_model_path ./models/cloud.pth \
    --use_learned_threshold \
    --enable_online_learning \
    --threshold_net_path ./weights/threshold_net.pth
```

### 禁用在线学习（仅推理）
```bash
python edge_cloud_collaborative.py \
    --dataset_type link11 \
    --edge_model_path ./models/edge.pth \
    --cloud_model_path ./models/cloud.pth \
    --threshold_net_path ./weights/pretrained.pth \
    --disable_online_learning
```

### 使用启发式规则
```bash
python edge_cloud_collaborative.py \
    --dataset_type rml2016 \
    --edge_model_path ./models/edge.pth \
    --cloud_model_path ./models/cloud.pth \
    --disable_learned_threshold
```
