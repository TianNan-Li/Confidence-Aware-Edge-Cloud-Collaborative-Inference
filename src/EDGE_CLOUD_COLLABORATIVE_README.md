# 边-云协同推理系统使用指南

## 概述

`edge_cloud_collaborative.py` 实现了边-云协同推理系统，可以直接运行进行协同推理实验。

## 快速开始

### 基本用法

```bash
python edge_cloud_collaborative.py \
    --dataset_type rml2016 \
    --edge_model_path ./result/xxx/kd_trained_models/client_001_kd_model.pth \
    --cloud_model_path ./result/xxx/pretrained_server_model.pth
```

### 完整参数示例

```bash
python edge_cloud_collaborative.py \
    --dataset_type rml2016 \
    --edge_model_path ./result/xxx/kd_trained_models/client_001_kd_model.pth \
    --cloud_model_path ./result/xxx/pretrained_server_model.pth \
    --data_path E:/BaiduNet_Download/rml2016.pkl \
    --radioml_snr_min 6 \
    --radioml_snr_max 18 \
    --thresholds 0.5,0.6,0.7,0.8,0.9 \
    --batch_size 32 \
    --num_batches None \
    --cloud_latency_ms 50.0 \
    --bandwidth_mbps 100.0 \
    --image_size_mb 0.1 \
    --save_path result_collaborative
```

**注意**：
- 如果训练时使用了SNR过滤，必须添加 `--radioml_snr_min` 和 `--radioml_snr_max` 参数
- 如果不指定SNR参数，脚本会尝试从训练结果目录的 `config.json` 自动读取（如果存在）
- 建议显式指定SNR范围以确保与训练时一致

## 参数说明

### 必需参数

- `--edge_model_path`: 边侧模型路径（real_resnet20学生模型）
  - 例如：`./result/xxx/kd_trained_models/client_001_kd_model.pth`

- `--cloud_model_path`: 云侧模型路径（complex_resnet50教师模型）
  - 例如：`./result/xxx/pretrained_server_model.pth`

### 可选参数

- `--dataset_type`: 数据集类型
  - 可选值：`ads`, `radioml`, `reii`, `radar`, `rml2016`, `link11`
  - 默认值：`ads`

- `--data_path`: 数据集路径
  - 如果不指定，会根据 `dataset_type` 自动使用默认路径
  - 例如：`E:/BaiduNet_Download/rml2016.pkl`

- `--num_classes`: 类别数量
  - 如果不指定，会根据数据集类型自动确定
  - 例如：RML2016为6类，Link11为7类

- `--batch_size`: 批次大小
  - 默认值：`32`

- `--thresholds`: 置信度阈值列表
  - 用逗号分隔，默认：`0.5,0.6,0.7,0.8,0.9`
  - 例如：`--thresholds 0.5,0.7,0.9`

- `--num_batches`: 评估批次数
  - `None` 表示全部（默认）
  - 快速测试可设置为 `50`

- `--cloud_latency_ms`: 云端推理延迟（毫秒）
  - 默认值：`50.0`

- `--bandwidth_mbps`: 带宽（Mbps）
  - 默认值：`100.0`

- `--image_size_mb`: 图像大小（MB）
  - 默认值：`0.1`

- `--save_path`: 结果保存路径
  - 默认值：`result_edge_cloud_collaborative`

- `--radioml_snr_min` / `--radioml_snr_max`: SNR过滤（仅对radioml和rml2016有效）
  - 默认值：`None`（不过滤，使用所有SNR范围）
  - 例如：`--radioml_snr_min 6 --radioml_snr_max 18`
  - ⚠️ **重要**：如果训练时使用了SNR过滤，评估时必须使用相同的SNR范围，否则准确率会严重下降
  - 如果数据集中没有指定SNR范围的数据，测试集将为空，脚本会提示错误

- `--auto_load_config`: 是否自动从训练结果目录的config.json读取SNR过滤等参数
  - 默认值：`True`（自动读取）
  - 设置为 `--no-auto_load_config` 可禁用自动读取
  - ⚠️ **注意**：自动读取的SNR范围可能与当前数据集不匹配，建议手动验证

## 使用示例

### 示例1：RML2016数据集完整实验（使用训练时的数据集路径）

```bash
# 重要：使用与训练时相同的数据集路径和SNR范围
python edge_cloud_collaborative.py \
    --dataset_type rml2016 \
    --data_path E:/BaiduNet_Download/rml2016.pkl \
    --edge_model_path ./result/complex_complex_resnet50_rml2016_20251212_105404/kd_trained_models/client_001_kd_model.pth \
    --cloud_model_path ./result/complex_complex_resnet50_rml2016_20251212_105404/pretrained_server_model.pth \
    --radioml_snr_min 6 \
    --radioml_snr_max 18 \
    --thresholds 0.5,0.6,0.7,0.8,0.9,0.95
```

**注意**：如果训练时使用了SNR过滤（6-18 dB），评估时必须使用相同的SNR范围。如果不指定SNR参数，脚本会尝试自动从训练配置中读取。

### 示例2：Link11数据集快速测试

```bash
python edge_cloud_collaborative.py \
    --dataset_type link11 \
    --edge_model_path ./result/complex_complex_resnet50_link11_20251213_131132/kd_trained_models/client_001_kd_model.pth \
    --cloud_model_path ./result/complex_complex_resnet50_link11_20251213_131132/pretrained_server_model.pth \
    --num_batches 50 \
    --thresholds 0.6,0.7,0.8
```

### 示例3：ADS数据集实验

```bash
python edge_cloud_collaborative.py \
    --dataset_type ads \
    --edge_model_path ./result/xxx/kd_trained_models/client_001_kd_model.pth \
    --cloud_model_path ./result/xxx/pretrained_server_model.pth \
    --data_path E:/ADS-B_6000_100class/ \
    --thresholds 0.5,0.6,0.7,0.8,0.9
```

## 输出结果

运行完成后，会在 `--save_path` 目录下生成：

1. **`edge_cloud_collaborative_results.png`**: 实验结果可视化图表
   - 准确率 vs 云端调用率
   - 边侧和云侧准确率对比
   - 延迟分析
   - 准确率-云端调用率权衡散点图

2. **`collaborative_inference_results.json`**: 详细结果JSON文件
   - 边侧模型单独准确率
   - 云侧模型单独准确率
   - 不同阈值下的协同推理结果
   - 实验配置信息

## 结果解读

### 关键指标

- **整体准确率**: 协同推理系统的最终准确率
- **云端调用率**: 被发送到云端处理的样本比例
- **平均延迟**: 每个样本的平均处理时间（ms）
- **速度提升**: 云边协同相对纯云端的速度提升倍数

### 最佳阈值选择

- **平衡点**: 在准确率和云端调用率之间的最佳平衡
- **最高准确率**: 不考虑云端调用率限制时的最高准确率阈值
- **低云端调用**: 云端调用率最低的阈值（通常准确率也较低）

## 注意事项

### ⚠️ 重要：数据集匹配问题

**必须使用与训练时相同的数据集和参数设置，否则准确率会严重下降！**

1. **数据集路径匹配**: 
   - 评估时使用的数据集路径必须与训练时使用的路径一致
   - 可以从训练结果的 `config.json` 文件中查看训练时使用的 `data_path`
   - 例如：训练时使用 `E:\BaiduNet_Download\rml2016.pkl`，评估时也应使用相同路径

2. **SNR过滤参数匹配**:
   - 如果训练时使用了SNR过滤（`radioml_snr_min` 和 `radioml_snr_max`），评估时必须使用相同的SNR范围
   - 脚本会自动从训练结果目录的 `config.json` 读取SNR范围（如果存在）
   - 如果数据集中没有对应SNR范围的数据，测试集将为空，请检查数据集

3. **数据集验证**:
   - 如果发现准确率异常低（如40-50%而非预期的90%+），可能原因：
     - 数据集路径不匹配（使用了不同的数据集文件）
     - SNR范围不匹配（训练时使用了SNR过滤，但当前数据集没有对应范围的数据）
     - 数据集版本不同（不同的pkl文件）
   - 可以使用 `compare_datasets.py` 脚本比较两个数据集的差异

### 其他注意事项

4. **模型路径**: 确保边侧和云侧模型路径正确，且模型与数据集类型匹配
5. **GPU内存**: 大数据集建议使用较小的 `batch_size`
6. **快速测试**: 如需快速验证，使用 `--num_batches 50` 限制评估批次数
7. **Windows编码**: 脚本已处理Windows控制台的Unicode编码问题，如遇到编码错误请确保使用最新版本

## 故障排查

### 问题1：模型加载失败

**错误**: `KeyError: 'model_state_dict'` 或类似的键错误

**解决**: 检查模型文件格式，脚本会自动处理多种checkpoint格式：
- `{'model_state_dict': ...}`
- `{'state_dict': ...}`
- 直接的state_dict

### 问题2：数据集加载失败

**错误**: `FileNotFoundError` 或数据格式错误

**解决**: 
- 检查 `--data_path` 是否正确
- 确认数据集文件存在且格式正确
- 检查数据集类型是否匹配

### 问题3：类别数不匹配

**错误**: 类别数相关的错误

**解决**: 
- 如果出现警告，脚本会自动使用数据集的实际类别数
- 或者手动指定正确的 `--num_classes`

### 问题4：准确率异常低（40-50%而非预期的90%+）

**现象**: 评估时准确率远低于训练时的准确率

**可能原因**:
1. **数据集路径不匹配**: 使用了与训练时不同的数据集文件
   - 检查训练结果目录的 `config.json` 中的 `data_path`
   - 确保评估时使用相同的路径
   
2. **SNR范围不匹配**: 训练时使用了SNR过滤，但当前数据集没有对应范围的数据
   - 检查训练时使用的SNR范围（从 `config.json` 查看）
   - 使用 `check_rml2016_snr.py` 检查当前数据集的SNR范围
   - 如果数据集不匹配，需要使用训练时相同的数据集，或者不使用SNR过滤

3. **数据集版本不同**: 虽然路径相同，但数据集文件可能已被更新或替换

**解决步骤**:
1. 确认训练时使用的数据集路径（从 `config.json` 查看）
2. 使用该路径重新评估：
   ```bash
   python edge_cloud_collaborative.py \
       --dataset_type rml2016 \
       --data_path <训练时使用的路径> \
       --edge_model_path <模型路径> \
       --cloud_model_path <模型路径> \
       --radioml_snr_min <训练时的最小值> \
       --radioml_snr_max <训练时的最大值>
   ```
3. 如果训练时的数据集路径不存在，需要：
   - 找到训练时使用的数据集文件
   - 或者重新训练模型使用当前可用的数据集

**验证工具**:
- 使用 `compare_datasets.py` 比较两个数据集的差异
- 使用 `check_rml2016_snr.py` 检查数据集的SNR范围

### 问题5：测试集为空（0样本）

**错误**: `[ERROR] 错误: 测试集为空！`

**原因**: SNR过滤范围与数据集不匹配，过滤后没有数据

**解决**:
- 检查数据集的SNR范围：使用 `check_rml2016_snr.py`
- 移除SNR过滤：`--radioml_snr_min None --radioml_snr_max None`
- 或者使用训练时相同的数据集（包含对应SNR范围的数据）

## 技术细节

### 协同推理机制

1. **边侧推理**: 使用 real_resnet20 学生模型进行初步推理
2. **置信度计算**: 计算 softmax 最大概率作为置信度
3. **决策机制**: 
   - 如果 `confidence >= threshold`: 边侧直接输出
   - 如果 `confidence < threshold`: 上传到云端深度推理
4. **云端推理**: 使用 complex_resnet50 教师模型进行深度推理

### 模型兼容性

- 边侧模型：`real_resnet20_*` 系列（自动处理复数输入转2通道实数）
- 云侧模型：`complex_resnet50_*` 系列（需要1通道复数输入）

### 数据集支持

- **ADS**: 文件夹结构，100类
- **RadioML**: pkl文件，11类
- **REII**: 文件夹结构，3类
- **Radar**: mat文件，7类
- **RML2016**: pkl文件，6类
  - 支持SNR过滤：`--radioml_snr_min` 和 `--radioml_snr_max`
  - ⚠️ 注意：RML2016数据集的SNR范围因文件而异，必须使用与训练时相同的数据集和SNR范围
- **Link11**: pkl文件，7类

## 数据集匹配验证

为确保评估结果准确，建议在评估前验证数据集是否匹配：

### 方法1：检查训练配置

查看训练结果目录的 `config.json` 文件，确认：
- `data_path`: 训练时使用的数据集路径
- `radioml_snr_min` / `radioml_snr_max`: 训练时使用的SNR范围（如果存在）

### 方法2：使用诊断脚本

```bash
# 检查数据集的SNR范围
python check_rml2016_snr.py

# 比较两个数据集文件的差异
python compare_datasets.py
```

### 方法3：验证准确率

如果模型单独准确率符合预期（云侧~96%，边侧~90%），则数据集匹配正确。
如果准确率异常低（如40-50%），说明数据集不匹配。
