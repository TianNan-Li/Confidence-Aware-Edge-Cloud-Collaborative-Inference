"""
边-云协同推理系统

Context-Aware Collaborative Inference for Edge-Cloud Systems

功能：
1. 边侧轻量模型（real_resnet20学生模型）进行初步推理
2. 基于置信度阈值和上下文信息动态决定是否上传到云端
3. 云侧强模型（complex_resnet50教师模型）进行深度推理
4. 评估不同置信度阈值下的系统性能

上下文感知机制：
- 样本置信度上下文：通过softmax最大概率感知样本难度
- 上下文感知：利用历史置信度信息动态调整阈值
  * 如果历史置信度高（容易样本多），可适当降低阈值（更倾向于边侧处理）
  * 如果历史置信度低（困难样本多），保持或提高阈值（更倾向于云端处理）

适配 project 框架：
- 支持多种数据集：ads, radioml, reii, radar, rml2016, link11
- 使用 project 中的模型结构：real_resnet20 (边侧) 和 complex_resnet50 (云侧)
- 兼容 project 的输入格式和预处理逻辑

使用方法：
    python edge_cloud_collaborative.py \\
        --dataset_type rml2016 \\
        --edge_model_path ./result/xxx/kd_trained_models/client_001_kd_model.pth \\
        --cloud_model_path ./result/xxx/pretrained_server_model.pth \\
        --data_path ./rml2016_style_individual_modulation_data.pkl \\
        --thresholds 0.5,0.6,0.7,0.8,0.9 \\
        --batch_size 32 \\
        --save_path result_collaborative

必需参数：
    --edge_model_path: 边侧模型路径（real_resnet20学生模型）
    --cloud_model_path: 云侧模型路径（complex_resnet50教师模型）

可选参数：
    --dataset_type: 数据集类型 (ads, radioml, reii, radar, rml2016, link11)，默认 ads
    --data_path: 数据集路径（如果不指定，会根据dataset_type使用默认路径）
    --num_classes: 类别数（如果不指定，会根据数据集类型自动确定）
    --batch_size: 批次大小，默认 32
    --thresholds: 置信度阈值列表，用逗号分隔，默认 '0.5,0.6,0.7,0.8,0.9'
    --num_batches: 评估批次数（None表示全部），默认 None
    --cloud_latency_ms: 云端推理延迟（毫秒），默认 50.0
    --bandwidth_mbps: 带宽（Mbps），默认 1000.0 (1Gbps)
    --image_size_mb: 样本大小（MB），默认 0.005 (5KB，适合信号数据)
    --save_path: 结果保存路径，默认 'result_edge_cloud_collaborative'

示例：
    1. RML2016数据集：
       python edge_cloud_collaborative.py \\
           --dataset_type rml2016 \\
           --edge_model_path ./result/xxx/kd_trained_models/client_001_kd_model.pth \\
           --cloud_model_path ./result/xxx/pretrained_server_model.pth

    2. Link11数据集：
       python edge_cloud_collaborative.py \\
           --dataset_type link11 \\
           --edge_model_path ./result/xxx/kd_trained_models/client_001_kd_model.pth \\
           --cloud_model_path ./result/xxx/pretrained_server_model.pth \\
           --thresholds 0.6,0.7,0.8 \\
           --num_batches 50

    3. 快速测试（只评估50个批次）：
       python edge_cloud_collaborative.py \\
           --dataset_type rml2016 \\
           --edge_model_path ./result/xxx/kd_trained_models/client_001_kd_model.pth \\
           --cloud_model_path ./result/xxx/pretrained_server_model.pth \\
           --num_batches 50
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
import threading


class EdgeCloudCollaborativeInference:
    """
    边-云协同推理系统
    
    核心机制：
    - 边侧模型计算置信度 p_max = max(Softmax(z))
    - 若 p_max >= T：边侧直接输出
    - 若 p_max < T：上传到云端深度推理
    """
    
    def __init__(self, edge_model, cloud_model, device, dataset_type='ads',
                 cloud_latency_ms=50.0, bandwidth_mbps=100.0,
                 image_size_mb=0.1, context_window_size=5, use_temporal_context=True,
                 use_learned_threshold=True,
                 enable_pipeline=False, pipeline_workers=2,
                 cloud_batch_size=32, target_cloud_ratio=0.05,
                 routing_score='confidence', routing_confidence_weight=0.5,
                 routing_margin_weight=0.3, routing_entropy_weight=0.2):
        """
        初始化边-云协同推理系统
        
        Args:
            edge_model: 边侧轻量模型（real_resnet20学生模型）
            cloud_model: 云侧强模型（complex_resnet50教师模型）
            device: 计算设备
            dataset_type: 数据集类型（用于确定输入预处理方式）
            cloud_latency_ms: 云端推理延迟（毫秒），模拟网络延迟+推理时间
            bandwidth_mbps: 带宽（Mbps），用于计算传输时间
            image_size_mb: 图像大小（MB），用于计算传输时间
            context_window_size: 上下文窗口大小（历史置信度数量）
            use_temporal_context: 是否使用上下文信息
            cloud_batch_size: 云端批量累积大小（达到此数量才触发云端推理，提高GPU利用率）
            target_cloud_ratio: 最大云端调用率（0.0-1.0），动态调整确保不超过这个比例
        """
        self.edge_model = edge_model
        self.cloud_model = cloud_model
        self.device = device
        self.dataset_type = dataset_type
        
        # 模拟网络参数
        self.cloud_latency_ms = cloud_latency_ms
        self.bandwidth_mbps = bandwidth_mbps
        self.image_size_mb = image_size_mb
        
        # 上下文参数
        self.context_window_size = context_window_size
        self.use_temporal_context = use_temporal_context
        self.use_learned_threshold = use_learned_threshold
        self.target_cloud_ratio = target_cloud_ratio  # 目标云端调用率
        self.confidence_history = []
        self.history_lock = threading.Lock()  # 线程安全锁，用于保护confidence_history
        self.routing_score = routing_score
        self.routing_weights = self._normalize_routing_weights(
            routing_confidence_weight,
            routing_margin_weight,
            routing_entropy_weight,
        )
        
        # 流水线处理参数
        self.enable_pipeline = enable_pipeline
        self.pipeline_workers = pipeline_workers  # 线程池工作线程数
        self.cloud_batch_size = cloud_batch_size  # 云端批量累积大小
        
        # 模型复杂度信息（用于自动调整阈值）
        self.input_length_map = {
            'ads': 4096,
            'radioml': 128,
            'reii': 2000,
            'radar': 500,
            'rml2016': 600,
            'link11': 1024,
            'lora_rffi': 1024
        }

        self.edge_params = sum(p.numel() for p in edge_model.parameters())
        self.cloud_params = sum(p.numel() for p in cloud_model.parameters())
        self.complexity_ratio = self.cloud_params / max(self.edge_params, 1)  # 云侧/边侧参数量比
        
        # 测量实际推理延迟（用于自动调整阈值）
        self.edge_latency_ms = None
        self.cloud_latency_ms_actual = None
        self._measure_inference_latency()

        # 可学习阈值调整网络
        if self.use_learned_threshold:
            self.threshold_net = self._build_threshold_network()
            self.threshold_net.to(device)
            # 训练相关
            self.threshold_optimizer = torch.optim.Adam(self.threshold_net.parameters(), lr=1e-3)
            self.training_buffer = []  # 存储训练轨迹
            self.training_mode = False  # 是否处于训练模式
        else:
            self.threshold_net = None
            self.threshold_optimizer = None
            self.training_buffer = []
            self.training_mode = False
        
        # 不同数据集的输入长度映射
        self.input_length_map = {
            'ads': 4096,
            'radioml': 128,
            'reii': 2000,
            'radar': 500,
            'rml2016': 600,
            'link11': 1024,
            'lora_rffi': 1024
        }
        
        # 统计信息
        self.stats = {
            'edge_correct': 0,
            'edge_total': 0,
            'cloud_correct': 0,
            'cloud_total': 0,
            'edge_inference_time': [],
            'cloud_inference_time': [],
            'total_time': []
        }
        
        # 设置模型为评估模式
        self.edge_model.eval()
        self.cloud_model.eval()
    
    def _measure_inference_latency(self, num_warmup=5, num_runs=20):
        """
        测量边侧和云侧模型的实际推理延迟
        
        Args:
            num_warmup: 预热轮数
            num_runs: 测量轮数
        """
        # 创建虚拟输入
        if self.dataset_type == 'rml2016':
            dummy_input = torch.randn(1, 600, dtype=torch.complex64, device=self.device)
        elif self.dataset_type in ('link11', 'lora_rffi'):
            dummy_input = torch.randn(1, 1024, dtype=torch.complex64, device=self.device)
        else:
            input_length = self.input_length_map.get(self.dataset_type, 4096)
            dummy_input = torch.randn(1, input_length, dtype=torch.complex64, device=self.device)
        
        # 预热
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = self.edge_model(dummy_input)
                _ = self.cloud_model(dummy_input)
        
        # 测量边侧延迟
        edge_times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start = time.time()
                _ = self.edge_model(dummy_input)
                edge_times.append((time.time() - start) * 1000)
        self.edge_latency_ms = np.mean(edge_times)
        
        # 测量云侧延迟
        cloud_times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start = time.time()
                _ = self.cloud_model(dummy_input)
                cloud_times.append((time.time() - start) * 1000)
        self.cloud_latency_ms_actual = np.mean(cloud_times)
    
    def compute_adaptive_threshold(self, base_threshold=0.9, target_cloud_ratio=0.05):
        """
        根据模型复杂度自动计算初始置信度阈值
        
        策略：
        - 如果云侧延迟高/复杂度高，提高阈值（增加上传，利用云侧提升准确率）
        - 如果边侧准确率低，提高阈值（增加上传，提高准确率）
        - 目标：在保证准确率的同时，平衡延迟开销
        
        注意：阈值越高，上传越多（因为更多样本的置信度会低于阈值）
        
        Args:
            base_threshold: 基础阈值（默认0.9）
            target_cloud_ratio: 目标云端调用率（默认5%）
        
        Returns:
            调整后的阈值
        """
        # 计算延迟比（云侧/边侧）
        if self.edge_latency_ms and self.cloud_latency_ms_actual:
            latency_ratio = (self.cloud_latency_ms_actual + self.cloud_latency_ms) / max(self.edge_latency_ms, 0.1)
        else:
            latency_ratio = self.complexity_ratio  # 使用复杂度比作为近似
        
        # 计算总延迟比（包括传输延迟）
        total_cloud_latency = (self.cloud_latency_ms_actual or 0) + self.cloud_latency_ms
        total_latency_ratio = total_cloud_latency / max(self.edge_latency_ms or 1.0, 0.1)
        
        # 根据延迟比调整阈值
        # 延迟比越高，阈值越高 → 上传越多（更多样本置信度低于阈值）
        # 策略：云侧延迟高但准确率也高，适当增加上传可提升整体准确率
        # 限制在合理范围内 [0.7, 0.98]
        
        if total_latency_ratio > 10:  # 云侧延迟非常高
            adjustment = 0.08  # 提高阈值，增加上传（利用云侧高准确率）
        elif total_latency_ratio > 5:
            adjustment = 0.05
        elif total_latency_ratio > 2:
            adjustment = 0.02
        else:
            adjustment = -0.02  # 云侧延迟不高，降低阈值，减少上传（边侧已足够）
        
        # 根据复杂度比微调
        if self.complexity_ratio > 10:  # 云侧模型非常复杂
            adjustment += 0.03
        elif self.complexity_ratio > 5:
            adjustment += 0.01
        
        adjusted_threshold = base_threshold + adjustment
        adjusted_threshold = max(0.7, min(0.98, adjusted_threshold))
        
        return adjusted_threshold
    
    def compute_confidence(self, logits: torch.Tensor) -> torch.Tensor:
        """
        计算置信度（softmax最大概率）
        
        Args:
            logits: 模型输出的logits [batch_size, num_classes]
        
        Returns:
            最大概率值 [batch_size]
        """
        probs = F.softmax(logits, dim=1)
        p_max, _ = torch.max(probs, dim=1)
        return p_max

    def _normalize_routing_weights(self, confidence_weight: float, margin_weight: float,
                                   entropy_weight: float) -> Tuple[float, float, float]:
        weights = np.array([confidence_weight, margin_weight, entropy_weight], dtype=np.float32)
        weights = np.maximum(weights, 0.0)
        total = float(weights.sum())
        if total <= 0:
            return 1.0, 0.0, 0.0
        weights = weights / total
        return float(weights[0]), float(weights[1]), float(weights[2])

    def compute_routing_score(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Compute the edge reliability score used by the offloading policy.

        The default score is the original max-softmax confidence. The optional
        hybrid score combines max confidence, top-2 margin, and normalized
        entropy certainty; higher scores are kept on the edge.
        """
        probs = F.softmax(logits, dim=1)
        p_max, _ = torch.max(probs, dim=1)
        if self.routing_score == 'confidence':
            return p_max

        if self.routing_score != 'hybrid':
            raise ValueError(f"Unsupported routing_score: {self.routing_score}")

        num_classes = probs.shape[1]
        if num_classes <= 1:
            return p_max

        top2 = torch.topk(probs, k=2, dim=1).values
        margin = top2[:, 0] - top2[:, 1]
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)
        entropy_certainty = 1.0 - entropy / np.log(num_classes)
        w_conf, w_margin, w_entropy = self.routing_weights
        score = (w_conf * p_max) + (w_margin * margin) + (w_entropy * entropy_certainty)
        return torch.clamp(score, 0.0, 1.0)
    
    def preprocess_for_edge_model(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        为边侧模型预处理输入（real_resnet20）
        real_resnet20模型会自动处理复数输入，转换为2通道实数
        
        Args:
            inputs: 输入数据（可能是复数或实数，各种形状）
        
        Returns:
            预处理后的输入（复数张量，shape: [batch_size, length]）
        """
        # RML2016数据集：输入已经是 (batch_size, 600) 复数，直接返回
        if self.dataset_type == 'rml2016':
            # 确保在设备上
            inputs = inputs.to(self.device)
            # 确保是复数格式（RML2016Dataset返回的已经是复数）
            if not torch.is_complex(inputs):
                # 如果是实数，转换为复数（虚部为0）
                if inputs.dim() == 2:
                    inputs_imag = torch.zeros_like(inputs)
                    inputs = torch.view_as_complex(torch.stack([inputs, inputs_imag], dim=-1))
            return inputs
        
        # 其他数据集的预处理逻辑
        # 确保输入是复数格式
        if not torch.is_complex(inputs):
            if inputs.dim() == 2:
                # [batch, length] -> 转为复数
                inputs_real = inputs
                inputs_imag = torch.zeros_like(inputs_real)
                inputs = torch.view_as_complex(torch.stack([inputs_real, inputs_imag], dim=-1))
            elif inputs.dim() == 3:
                # [batch, 2, length] -> 转为复数
                if inputs.shape[1] == 2:
                    inputs = torch.view_as_complex(torch.stack([inputs[:, 0], inputs[:, 1]], dim=-1))
                else:
                    inputs_real = inputs[:, 0, :] if inputs.shape[1] > 0 else inputs.squeeze(1)
                    inputs_imag = torch.zeros_like(inputs_real)
                    inputs = torch.view_as_complex(torch.stack([inputs_real, inputs_imag], dim=-1))
        
        # 确保shape是 [batch_size, length]
        if inputs.dim() == 3:
            batch_size, channels, length = inputs.shape
            if channels == 1:
                inputs = inputs.squeeze(1)
            else:
                # 取第一个通道或合并
                inputs = inputs[:, 0, :] if channels > 0 else inputs.mean(dim=1)
        
        # 移动到设备
        inputs = inputs.to(self.device)
        
        return inputs
    
    def preprocess_for_cloud_model(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        为云侧模型预处理输入（complex_resnet50）
        complex_resnet50模型需要1通道复数输入 [batch, 1, H, W]
        
        Args:
            inputs: 输入数据（可能是复数或实数，各种形状）
        
        Returns:
            预处理后的输入（复数张量，shape: [batch, 1, H, W]）
        """
        # 移动到设备
        inputs = inputs.to(self.device)
        
        # 处理不同数据集的输入格式
        if self.dataset_type == 'rml2016':
            # RML2016: 输入应该是 (batch_size, 600) 复数
            # complex_resnet50_rml2016 期望 (batch_size, 600) 复数，然后内部会 reshape 为 (batch_size, 1, 20, 30)
            if inputs.dim() == 2:
                # 检查是否是复数
                if not torch.is_complex(inputs):
                    # 如果是实数，可能是 (batch_size, 600) 或 (batch_size, 1200)
                    # 需要转换为复数
                    if inputs.shape[1] == 600:
                        # (batch_size, 600) 实数 -> (batch_size, 600) 复数（虚部为0）
                        inputs_imag = torch.zeros_like(inputs)
                        inputs = torch.view_as_complex(torch.stack([inputs, inputs_imag], dim=-1))
                    elif inputs.shape[1] == 1200:
                        # (batch_size, 1200) 可能是 flattened 的 (batch_size, 2, 600)
                        # reshape 为 (batch_size, 2, 600) 然后转换为复数
                        inputs = inputs.view(inputs.shape[0], 2, 600)
                        inputs = torch.view_as_complex(torch.stack([inputs[:, 0], inputs[:, 1]], dim=-1))
                # 确保长度是 600
                if inputs.shape[1] != 600:
                    # 如果长度不对，尝试 reshape 或截断/填充
                    if inputs.shape[1] > 600:
                        inputs = inputs[:, :600]
                    else:
                        # 填充到 600
                        pad_length = 600 - inputs.shape[1]
                        inputs = torch.nn.functional.pad(inputs, (0, pad_length), mode='constant', value=0)
                return inputs
            elif inputs.dim() == 3:
                # 可能是 (batch_size, 2, 600) 实数，需要转换为复数
                if inputs.shape[2] == 600:
                    if inputs.shape[1] == 2:
                        # (batch_size, 2, 600) -> (batch_size, 600) 复数
                        inputs = torch.view_as_complex(torch.stack([inputs[:, 0], inputs[:, 1]], dim=-1))
                    elif inputs.shape[1] == 1:
                        # (batch_size, 1, 600) -> (batch_size, 600) 复数（虚部为0）
                        inputs = inputs.squeeze(1)
                        inputs_imag = torch.zeros_like(inputs)
                        inputs = torch.view_as_complex(torch.stack([inputs, inputs_imag], dim=-1))
                return inputs
            else:
                # 其他维度，尝试 flatten 或 reshape
                inputs = inputs.flatten(start_dim=1)
                if inputs.shape[1] > 600:
                    inputs = inputs[:, :600]
                elif inputs.shape[1] < 600:
                    pad_length = 600 - inputs.shape[1]
                    inputs = torch.nn.functional.pad(inputs, (0, pad_length), mode='constant', value=0)
                # 转换为复数
                if not torch.is_complex(inputs):
                    inputs_imag = torch.zeros_like(inputs)
                    inputs = torch.view_as_complex(torch.stack([inputs, inputs_imag], dim=-1))
                return inputs
        
        # 其他数据集的预处理逻辑
        # 确保输入是复数格式
        if not torch.is_complex(inputs):
            if inputs.dim() == 2:
                inputs_real = inputs
                inputs_imag = torch.zeros_like(inputs_real)
                inputs = torch.view_as_complex(torch.stack([inputs_real, inputs_imag], dim=-1))
            elif inputs.dim() == 3:
                if inputs.shape[1] == 2:
                    inputs = torch.view_as_complex(torch.stack([inputs[:, 0], inputs[:, 1]], dim=-1))

        # Link11 and LoRa RFFI teacher models reshape 1024-point complex
        # vectors internally, so deployment should not convert them to 4D here.
        if self.dataset_type in ('link11', 'lora_rffi') and inputs.dim() == 2:
            if inputs.shape[1] > 1024:
                inputs = inputs[:, :1024]
            elif inputs.shape[1] < 1024:
                inputs = torch.nn.functional.pad(inputs, (0, 1024 - inputs.shape[1]), mode='constant', value=0)
            return inputs
        
        # 确定目标2D尺寸（根据数据集类型）
        target_length = self.input_length_map.get(self.dataset_type, 4096)
        min_size = 32
        
        if inputs.dim() == 2:
            # [batch, length] -> [batch, 1, H, W]
            batch_size = inputs.shape[0]
            length = inputs.shape[1]
            
            # 计算2D尺寸
            if length == 4096:
                h, w = 64, 64
            elif length == 128:
                h, w = 8, 16
            elif length == 2000:
                h, w = 40, 50
            elif length == 500:
                h, w = 20, 25
            elif length == 600:
                h, w = 20, 30
            elif length == 1024:
                h, w = 32, 32
            else:
                # 自动计算
                import math
                sqrt_len = int(math.sqrt(length))
                h, w = sqrt_len, sqrt_len
                for h_candidate in range(sqrt_len, 0, -1):
                    if length % h_candidate == 0:
                        h = h_candidate
                        w = length // h_candidate
                        if h >= min_size and w >= min_size:
                            break
                if h < min_size or w < min_size:
                    h, w = min_size, (length + min_size - 1) // min_size
                    target_size = h * w
                    if target_size > length:
                        pad_length = target_size - length
                        inputs = torch.nn.functional.pad(inputs, (0, pad_length), mode='constant', value=0)
            
            inputs = inputs.view(batch_size, 1, h, w)
            
        elif inputs.dim() == 3:
            # [batch, channels, length] -> [batch, 1, H, W]
            batch_size, channels, length = inputs.shape
            if channels != 1:
                if channels > 1:
                    inputs = inputs[:, 0:1, :]  # 取第一个通道
            
            # 计算2D尺寸（同上逻辑）
            if length == 4096:
                h, w = 64, 64
            elif length == 128:
                h, w = 8, 16
            elif length == 2000:
                h, w = 40, 50
            elif length == 500:
                h, w = 20, 25
            elif length == 600:
                h, w = 20, 30
            elif length == 1024:
                h, w = 32, 32
            else:
                import math
                sqrt_len = int(math.sqrt(length))
                h, w = sqrt_len, sqrt_len
                for h_candidate in range(sqrt_len, 0, -1):
                    if length % h_candidate == 0:
                        h = h_candidate
                        w = length // h_candidate
                        if h >= min_size and w >= min_size:
                            break
                if h < min_size or w < min_size:
                    h, w = min_size, (length + min_size - 1) // min_size
                    target_size = h * w
                    if target_size > length:
                        pad_length = target_size - length
                        inputs = torch.nn.functional.pad(inputs, (0, pad_length), mode='constant', value=0)
            
            inputs = inputs.view(batch_size, h, w).unsqueeze(1)
        
        # 如果尺寸太小，进行插值
        if inputs.shape[2] < min_size or inputs.shape[3] < min_size:
            input_real = torch.cat([inputs.real, inputs.imag], dim=1)
            input_real = torch.nn.functional.interpolate(
                input_real, size=(min_size, min_size), mode='bilinear', align_corners=False
            )
            inputs = torch.view_as_complex(
                torch.stack([input_real[:, 0], input_real[:, 1]], dim=-1)
            )
            inputs = inputs.unsqueeze(1)
        
        return inputs
    
    def edge_inference(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        边侧推理（real_resnet20学生模型）
        使用与训练代码相同的输入处理方式
        
        Args:
            inputs: 输入数据（对于RML2016，应该是 (batch_size, 600) 复数）
        
        Returns:
            logits: 模型输出logits
            predictions: 预测类别
            inference_time: 推理时间（毫秒）
        """
        start_time = time.time()
        
        with torch.no_grad():
            # 对于link11和其他非rml2016数据集，输入已经是复数格式
            # 直接传给模型即可（模型内部会处理real/imag分离）
            logits = self.edge_model(inputs)
            
            # 处理复数输出（如果有）
            if torch.is_complex(logits):
                logits = torch.abs(logits)
            
            predictions = torch.argmax(logits, dim=1)
        
        inference_time = (time.time() - start_time) * 1000  # 转换为毫秒
        
        return logits, predictions, inference_time
    
    def cloud_inference(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """
        云侧推理（complex_resnet50教师模型）
        使用与训练代码相同的输入处理方式
        
        Args:
            inputs: 输入数据（对于RML2016，应该是 (batch_size, 600) 复数）
        
        Returns:
            predictions: 预测类别
            total_time: 总时间（传输+推理，毫秒）
        """
        batch_size = inputs.shape[0]
        
        # 模拟传输时间（批量传输）
        single_sample_transmission_ms = (self.image_size_mb * 8) / self.bandwidth_mbps * 1000
        transmission_time_ms = single_sample_transmission_ms  # 批量传输，时间不累加
        
        # 云端推理时间
        start_time = time.time()
        with torch.no_grad():
            # 直接传给模型（模型内部会处理输入格式）
            logits = self.cloud_model(inputs)
            
            # 处理复数输出
            if torch.is_complex(logits):
                logits = torch.abs(logits)
            
            predictions = torch.argmax(logits, dim=1)
        
        inference_time_ms = (time.time() - start_time) * 1000
        total_time_ms = transmission_time_ms + inference_time_ms + self.cloud_latency_ms
        
        # 调试输出：查看不同批次大小的实际推理时间
        # print(f"  [DEBUG] 云端推理: batch_size={batch_size}, 推理={inference_time_ms:.2f}ms, 传输={transmission_time_ms:.2f}ms, 网络延迟={self.cloud_latency_ms:.2f}ms, 总计={total_time_ms:.2f}ms")
        
        return predictions, total_time_ms
    
    def _build_threshold_network(self) -> nn.Module:
        """
        构建可学习的阈值调整网络
        
        网络结构：三层MLP
        - 输入: 上下文特征向量 (context_window_size + 3 维)
          * 历史置信度均值 (1维)
          * 历史置信度标准差 (1维)
          * 最近 context_window_size 个置信度序列 (context_window_size 维)
          * 当前基础阈值 T (1维)
        - 隐藏层1: 64维, ReLU激活
        - 隐藏层2: 32维, ReLU激活
        - 输出层: 1维 (阈值调整量), 无激活函数
        
        Returns:
            nn.Module: 阈值调整网络
        """
        input_dim = self.context_window_size + 3  # mean, std, context_sequence, base_threshold
        
        threshold_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        # 初始化最后一层权重为较小值，使初始调整量接近0
        nn.init.xavier_uniform_(threshold_net[0].weight)
        nn.init.xavier_uniform_(threshold_net[2].weight)
        nn.init.zeros_(threshold_net[4].weight)
        nn.init.zeros_(threshold_net[4].bias)
        
        return threshold_net
    
    def get_adjusted_threshold_learned(self, base_threshold: float, 
                                       context_confidences: Optional[List[float]] = None) -> float:
        """
        使用可学习神经网络动态调整阈值，并结合目标云端调用率进行显式修正
        
        网络输入特征：
        - 历史置信度均值：反映整体信号环境质量
        - 历史置信度标准差：反映信号环境的稳定性
        - 最近 context_window_size 个置信度序列：保留上下文信息
        - 当前基础阈值 T：作为参考基准
        
        Args:
            base_threshold: 基础阈值 T
            context_confidences: 用于调整的上下文置信度列表
        
        Returns:
            调整后的阈值
        """
        if self.threshold_net is None:
            return base_threshold
        
        # 选择用于统计的置信度来源
        if context_confidences is not None and len(context_confidences) > 0:
            ctx = context_confidences[-self.context_window_size:]
        elif len(self.confidence_history) > 0:
            ctx = self.confidence_history[-self.context_window_size:]
        else:
            # 没有可用的上下文，返回基础阈值
            return base_threshold
        
        # 构建输入特征
        hist_confidences = torch.tensor(ctx, device=self.device, dtype=torch.float32)
        hist_mean = hist_confidences.mean().item()
        hist_std = hist_confidences.std().item() if hist_confidences.numel() > 1 else 0.0
        
        # 填充或截断置信度序列到固定长度
        if len(ctx) < self.context_window_size:
            # 填充：用均值填充缺失的位置
            padded_ctx = [hist_mean] * (self.context_window_size - len(ctx)) + list(ctx)
        else:
            padded_ctx = list(ctx[-self.context_window_size:])
        
        # 构建特征向量: [mean, std, ctx_1, ctx_2, ..., ctx_n, base_threshold]
        features = [hist_mean, hist_std] + padded_ctx + [base_threshold]
        features_tensor = torch.tensor(features, device=self.device, dtype=torch.float32).unsqueeze(0)
        
        # 前向传播获取调整量（网络学习的部分）
        with torch.no_grad():
            net_adjustment = self.threshold_net(features_tensor).item()
        
        # 限制网络调整量范围
        net_adjustment = max(-0.2, min(0.2, net_adjustment))
        
        # 【结合】网络学习的调整 + 云端调用率约束
        # 
        # 第一步：网络预测的调整量（基于历史置信度等特征学习）
        # net_adjustment 已经在上面计算
        
        # 第二步：使用全部累积的历史置信度来估算云端调用率（不只是5个样本）
        # 获取完整的历史置信度
        if context_confidences is not None and len(context_confidences) > 0:
            all_history = context_confidences
        elif len(self.confidence_history) > 0:
            all_history = self.confidence_history
        else:
            all_history = []
        
        # 需要足够的历史数据才能准确估算
        if len(all_history) >= 50:
            all_history_tensor = torch.tensor(all_history, device=self.device, dtype=torch.float32)
            temp_threshold = base_threshold + net_adjustment
            estimated_cloud_ratio = (all_history_tensor < temp_threshold).float().mean().item()
            
            # 第三步：如果云端调用率超过目标，调整到刚好等于目标
            if estimated_cloud_ratio > self.target_cloud_ratio:
                # 超过目标，计算使云端调用率刚好等于目标的阈值
                # 云端调用率 = (置信度 < 阈值) 的比例
                # 找第 target_cloud_ratio * 100 百分位数
                target_percentile = self.target_cloud_ratio * 100
                target_threshold = np.percentile(all_history_tensor.cpu().numpy(), target_percentile)
                # 计算需要的调整量
                adjustment = target_threshold - base_threshold
            else:
                # 未超过目标，只使用网络调整
                adjustment = net_adjustment
        else:
            # 历史数据不足，只使用网络调整
            adjustment = net_adjustment
        
        # 限制总调整量范围
        adjustment = max(-0.5, min(0.5, adjustment))
        
        # 计算调整后的阈值
        adjusted_threshold = base_threshold + adjustment
        adjusted_threshold = max(0.3, min(0.9999, adjusted_threshold))
        
        return adjusted_threshold
    
    def _collect_training_sample(self, features: List[float], accuracy: float, 
                                  cloud_ratio: float, latency_ms: float):
        """
        收集一条训练样本到缓冲区
        
        Args:
            features: 输入特征 [hist_mean, hist_std, ctx_sequence..., base_threshold]
            accuracy: 该批次的准确率 (0-1)
            cloud_ratio: 云侧调用率 (0-1)
            latency_ms: 平均延迟 (毫秒)
        """
        if not self.training_mode or self.threshold_net is None:
            return
        
        self.training_buffer.append({
            'features': features,
            'accuracy': accuracy,
            'cloud_ratio': cloud_ratio,
            'latency_ms': latency_ms
        })
    
    def _online_update(self, alpha: float = 1.0, beta: float = 2.0, gamma: float = 0.01,
                       min_samples: int = 5):
        """
        在线更新阈值调整网络
        
        损失函数: Loss = -α×Accuracy + β×|Cloud_Ratio - Target| + γ×Latency
        目标: 最大化准确率，同时维持云侧调用率在目标值附近
        
        Args:
            alpha: 准确率权重（越大越重视准确率）
            beta: 云侧调用率偏离惩罚权重（越大越严格维持目标调用率）
            gamma: 延迟权重（越大越重视低延迟）
            min_samples: 最小样本数，达到后才开始更新
        
        Returns:
            loss: 本次更新的损失值，如果未更新则返回None
        """
        if (self.threshold_net is None or 
            self.threshold_optimizer is None or
            len(self.training_buffer) < min_samples):
            return None
        
        # 准备训练数据
        features_list = [s['features'] for s in self.training_buffer]
        accuracies = [s['accuracy'] for s in self.training_buffer]
        cloud_ratios = [s['cloud_ratio'] for s in self.training_buffer]
        latencies = [s['latency_ms'] for s in self.training_buffer]
        
        # 转换为张量
        features_tensor = torch.tensor(features_list, device=self.device, dtype=torch.float32)
        
        # 归一化延迟到 [0, 1] 范围（假设最大延迟100ms）
        latencies_normalized = [min(l / 100.0, 1.0) for l in latencies]
        
        # 计算目标：我们希望网络学习输出好的调整量
        # 策略：用结果的"好坏"作为奖励信号
        # 好的结果 = 高准确率 + 云侧调用率不超过目标 + 低延迟
        # 【修改】只有当云端调用率超过目标时才惩罚
        rewards = []
        for acc, cr, lat in zip(accuracies, cloud_ratios, latencies_normalized):
            # 只有超过目标时才惩罚，不超过则不惩罚
            if cr > self.target_cloud_ratio:
                cloud_ratio_penalty = cr - self.target_cloud_ratio  # 超过部分作为惩罚
            else:
                cloud_ratio_penalty = 0.0  # 不超过目标，无惩罚
            reward = alpha * acc - beta * cloud_ratio_penalty - gamma * lat
            rewards.append(reward)
        
        rewards_tensor = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        
        # 前向传播
        self.threshold_net.train()
        adjustments = self.threshold_net(features_tensor).squeeze()
        
        # 损失函数：让调整量与奖励相关
        # 思路：如果某个特征下结果好（奖励高），网络应该记住这个调整方向
        # 使用简单的回归损失，让网络学习预测能带来高奖励的调整量
        # 这里用 reward 的负值作为"期望的调整量"的参考（简化处理）
        
        # 标准化奖励
        rewards_mean = rewards_tensor.mean()
        rewards_std = rewards_tensor.std() + 1e-8
        rewards_normalized = (rewards_tensor - rewards_mean) / rewards_std
        
        # 损失：鼓励在高奖励时保持当前调整，在低奖励时改变调整
        # 使用策略梯度的简化版本
        loss = -(adjustments * rewards_normalized).mean()
        
        # 反向传播和更新
        self.threshold_optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪，防止更新过大
        torch.nn.utils.clip_grad_norm_(self.threshold_net.parameters(), max_norm=1.0)
        
        self.threshold_optimizer.step()
        
        self.threshold_net.eval()
        
        # 清空缓冲区
        self.training_buffer = []
        
        return loss.item()
    
    def enable_online_learning(self, enabled: bool = True):
        """启用/禁用在线学习模式"""
        self.training_mode = enabled
        if enabled and self.threshold_net is not None:
            print("[在线学习] 已启用，网络将边推理边学习")
        else:
            print("[在线学习] 已禁用")
    
    def save_threshold_network(self, path: str):
        """
        保存阈值调整网络的权重
        
        Args:
            path: 保存路径
        """
        if self.threshold_net is None:
            print("[警告] 阈值网络未初始化，无法保存")
            return
        
        torch.save({
            'model_state_dict': self.threshold_net.state_dict(),
            'optimizer_state_dict': self.threshold_optimizer.state_dict() if self.threshold_optimizer else None,
            'context_window_size': self.context_window_size
        }, path)
        print(f"[保存] 阈值网络已保存到: {path}")
    
    def load_threshold_network(self, path: str):
        """
        加载阈值调整网络的权重
        
        Args:
            path: 权重文件路径
        """
        import os
        if not os.path.exists(path):
            print(f"[警告] 权重文件不存在: {path}")
            return False
        
        if self.threshold_net is None:
            print("[警告] 阈值网络未初始化，无法加载")
            return False
        
        checkpoint = torch.load(path, map_location=self.device)
        
        # 检查 context_window_size 是否匹配
        saved_window_size = checkpoint.get('context_window_size', self.context_window_size)
        if saved_window_size != self.context_window_size:
            print(f"[警告] 保存的窗口大小({saved_window_size})与当前({self.context_window_size})不匹配")
            return False
        
        self.threshold_net.load_state_dict(checkpoint['model_state_dict'])
        if self.threshold_optimizer and checkpoint.get('optimizer_state_dict'):
            self.threshold_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"[加载] 阈值网络权重已从 {path} 加载")
        return True
    
    def context_aware_inference(self, inputs: torch.Tensor, targets: torch.Tensor, 
                                threshold: float) -> Dict:
        """
        上下文感知协同推理（核心函数）
        采用批量处理与样本级决策相结合的方式：
        - 批量边侧推理：充分利用GPU并行
        - 样本级动态阈值：每个样本基于历史+前面样本的置信度计算个性化阈值
        
        Args:
            inputs: 输入数据
            targets: 真实标签
            threshold: 基础置信度阈值 T
        
        Returns:
            推理结果字典
        """
        batch_size = inputs.shape[0]
        results = {
            'predictions': torch.zeros(batch_size, dtype=torch.long, device=self.device),
            'sources': [],  # 'edge' 或 'cloud'
            'confidences': [],
            'adjusted_thresholds': [],  # 每个样本的动态阈值
            'edge_correct': 0,
            'cloud_correct': 0,
            'edge_count': 0,
            'cloud_count': 0,
            'edge_time': 0.0,
            'cloud_time': 0.0,
            'total_time': 0.0,
            'adjusted_threshold': threshold  # 记录最后一次使用的阈值（用于分析）
        }
        
        # ========== 第一步：批量边侧推理（GPU并行）==========
        # 充分利用GPU的并行计算能力，一次性完成整个batch的边侧推理
        logits_edge, preds_edge, edge_time = self.edge_inference(inputs)
        confidences = self.compute_confidence(logits_edge)  # [batch_size]
        results['edge_time'] = edge_time
        
        # 转换为列表便于逐样本处理
        batch_confidences = confidences.cpu().tolist()
        routing_scores = self.compute_routing_score(logits_edge)
        batch_routing_scores = routing_scores.cpu().tolist()
        batch_preds = preds_edge.cpu().tolist()
        batch_targets = targets.cpu().tolist()
        
        # 获取历史置信度（批次开始前的历史）
        with self.history_lock:
            history_before_batch = list(self.confidence_history)
        
        # ========== 第二步：样本级动态阈值决策 ==========
        # 对当前批次中的每个样本逐个进行智能路由判断
        edge_indices = []
        cloud_indices = []
        current_batch_confidences = []  # 当前批次中已处理样本的置信度
        
        for i in range(batch_size):
            sample_confidence = batch_confidences[i]
            sample_routing_score = batch_routing_scores[i]
            
            # 构建当前样本的上下文：历史置信度 + 当前批次前面样本的置信度
            context_confidences = history_before_batch + current_batch_confidences
            
            # 计算该样本的个性化动态阈值（使用可学习网络）
            sample_threshold = self.get_adjusted_threshold_learned(
                threshold, 
                context_confidences if len(context_confidences) > 0 else None
            )
            
            results['adjusted_thresholds'].append(sample_threshold)
            results['confidences'].append(sample_confidence)
            
            # 路由决策：比较置信度与动态阈值
            if sample_routing_score >= sample_threshold:
                # 置信度 >= 阈值：边侧处理
                edge_indices.append(i)
                results['sources'].append('edge')
            else:
                # 置信度 < 阈值：云侧处理
                cloud_indices.append(i)
                results['sources'].append('cloud')
            
            # 无论边侧还是云侧，都将置信度加入当前批次历史
            # 为后续样本的阈值调整提供参考
            current_batch_confidences.append(sample_routing_score)
        
        # 记录最后一个样本的阈值（用于统计）
        if results['adjusted_thresholds']:
            results['adjusted_threshold'] = results['adjusted_thresholds'][-1]
        
        # 更新全局历史置信度
        with self.history_lock:
            self.confidence_history.extend(batch_routing_scores)
        
        # ========== 第三步：处理边侧样本 ==========
        if len(edge_indices) > 0:
            edge_indices_tensor = torch.tensor(edge_indices, device=self.device)
            results['predictions'][edge_indices_tensor] = preds_edge[edge_indices_tensor]
            results['edge_count'] = len(edge_indices)
            # 计算正确数
            for idx in edge_indices:
                if batch_preds[idx] == batch_targets[idx]:
                    results['edge_correct'] += 1
        
        # ========== 第四步：批量云侧推理（GPU并行）==========
        if len(cloud_indices) > 0:
            pending_cloud_samples = [(i, inputs[i], targets[i]) for i in cloud_indices]
            self._upload_batch(pending_cloud_samples, results)
        
        # 为防止置信度历史无限增长，这里做一次裁剪（保留最近的若干窗口）
        # 线程安全地裁剪历史
        with self.history_lock:
            if len(self.confidence_history) > self.context_window_size * 10:
                self.confidence_history = self.confidence_history[-self.context_window_size * 10:]

        # 计算总时间（简化为边侧时间 + 云端时间）
        results['total_time'] = results['edge_time'] + results['cloud_time']
        
        # ========== 在线学习：收集训练数据 ==========
        if self.training_mode and self.use_learned_threshold:
            # 计算本批次的性能指标
            total_correct = results['edge_correct'] + results['cloud_correct']
            batch_accuracy = total_correct / batch_size if batch_size > 0 else 0
            batch_cloud_ratio = results['cloud_count'] / batch_size if batch_size > 0 else 0
            batch_latency = results['total_time']  # 毫秒
            
            # 构建特征向量（与 get_adjusted_threshold_learned 一致）
            ctx = history_before_batch[-self.context_window_size:] if history_before_batch else []
            hist_mean = np.mean(ctx) if ctx else 0.5
            hist_std = np.std(ctx) if len(ctx) > 1 else 0.0
            
            if len(ctx) < self.context_window_size:
                padded_ctx = [hist_mean] * (self.context_window_size - len(ctx)) + list(ctx)
            else:
                padded_ctx = list(ctx[-self.context_window_size:])
            
            features = [hist_mean, hist_std] + padded_ctx + [threshold]
            
            # 收集训练样本
            self._collect_training_sample(features, batch_accuracy, batch_cloud_ratio, batch_latency)
            
            # 每10个批次触发一次在线更新
            if len(self.training_buffer) >= 10:
                loss = self._online_update()
                if loss is not None:
                    results['online_learning_loss'] = loss

        return results

    def _upload_batch(self, sample_batch, results):
        """批量上传所有待处理样本到云侧"""
        if len(sample_batch) == 0:
            return

        indices = [info[0] for info in sample_batch]
        inputs = torch.stack([info[1] for info in sample_batch])
        targets = torch.stack([info[2] for info in sample_batch])  # 使用stack保持tensor属性

        preds_cloud, cloud_time = self.cloud_inference(inputs)
        results['cloud_time'] = results.get('cloud_time', 0) + cloud_time

        for idx_in_batch, sample_idx in enumerate(indices):
            pred = preds_cloud[idx_in_batch]
            results['predictions'][sample_idx] = pred
            results['cloud_count'] += 1
            # 使用.item()确保比较的是Python整数
            if pred.item() == targets[idx_in_batch].item():
                results['cloud_correct'] += 1
            results['sources'].append('cloud')
    
    def calibrate_threshold(self, dataloader, target_cloud_ratio: float = 0.05, 
                             calibration_batches: int = 5) -> float:
        """
        根据前几批次的置信度分布自动计算基础阈值
        
        原理：收集前几批次的置信度，找到使云端调用率等于目标值的阈值
        例如：target_cloud_ratio=0.05 表示目标云端调用率5%，
              则找置信度的第95百分位数作为阈值
        
        Args:
            dataloader: 数据加载器
            target_cloud_ratio: 目标云端调用率 (0.0-1.0)，默认0.05即5%
            calibration_batches: 用于校准的批次数，默认5
        
        Returns:
            calibrated_threshold: 校准后的阈值
        """
        print(f"\n[AUTO-THRESHOLD] 正在根据数据分布自动校准阈值...")
        print(f"  目标云端调用率: {target_cloud_ratio:.1%}")
        print(f"  校准批次数: {calibration_batches}")
        
        # 更新目标云端调用率（动态调整时会使用这个值）
        self.target_cloud_ratio = target_cloud_ratio
        
        all_confidences = []
        
        self.edge_model.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if batch_idx >= calibration_batches:
                    break
                
                # 处理batch格式
                if len(batch) == 3:
                    inputs, targets, _ = batch
                elif len(batch) == 2:
                    inputs, targets = batch
                else:
                    continue
                
                inputs = inputs.to(self.device)
                
                # 边侧推理获取置信度
                logits, _, _ = self.edge_inference(inputs)
                confidences = self.compute_routing_score(logits)
                all_confidences.extend(confidences.cpu().tolist())
        
        if len(all_confidences) == 0:
            print(f"  [WARNING] 无法收集置信度，使用默认阈值 0.9")
            return 0.9
        
        # 计算阈值：找到使云端调用率等于目标值的置信度分位数
        # 云端调用率 = (置信度 < 阈值) 的比例
        # 如果目标云端调用率是5%，意味着5%的样本置信度低于阈值
        # 所以阈值应该是置信度的第5百分位数
        percentile = target_cloud_ratio * 100
        calibrated_threshold = np.percentile(all_confidences, percentile)
        
        # 限制阈值范围（上限提高到0.9999以支持低云端调用率目标）
        calibrated_threshold = max(0.3, min(0.9999, calibrated_threshold))
        
        # 统计信息
        conf_array = np.array(all_confidences)
        actual_cloud_ratio = np.mean(conf_array < calibrated_threshold)
        
        print(f"  [统计] 收集了 {len(all_confidences)} 个样本的置信度")
        print(f"  [统计] 置信度分布: min={conf_array.min():.3f}, max={conf_array.max():.3f}, "
              f"mean={conf_array.mean():.3f}, std={conf_array.std():.3f}")
        print(f"  [结果] 校准后阈值: {calibrated_threshold:.4f}")
        print(f"  [预估] 预计云端调用率: {actual_cloud_ratio:.1%}")
        
        return calibrated_threshold
    
    def evaluate(self, dataloader, threshold: float = None, num_batches: Optional[int] = None,
                 enable_online_learning: bool = True, 
                 auto_threshold: bool = False, target_cloud_ratio: float = 0.05) -> Dict:
        """
        评估系统性能（使用流水线模式）
        
        Args:
            dataloader: 数据加载器
            threshold: 基础置信度阈值（如果auto_threshold=True则忽略此参数）
            num_batches: 评估的批次数（None表示全部）
            enable_online_learning: 是否启用在线学习（默认True）
            auto_threshold: 是否自动根据数据分布校准阈值（默认False）
            target_cloud_ratio: 目标云端调用率，仅在auto_threshold=True时有效（默认0.05即5%）
        
        Returns:
            评估结果字典
        """
        # 自动校准阈值
        if auto_threshold:
            threshold = self.calibrate_threshold(dataloader, target_cloud_ratio)
        elif threshold is None:
            threshold = 0.9  # 默认阈值
        
        # 统一使用流水线模式
        return self.evaluate_pipeline(dataloader, threshold, num_batches, enable_online_learning)
    
    def cloud_inference_no_transmission(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """
        云侧推理（不含传输时间，用于异步流水线模式）
        传输时间已经被并行隐藏，只计算推理时间和网络延迟
        """
        batch_size = inputs.shape[0]
        
        # 云端推理时间
        start_time = time.time()
        with torch.no_grad():
            logits = self.cloud_model(inputs)
            if torch.is_complex(logits):
                logits = torch.abs(logits)
            predictions = torch.argmax(logits, dim=1)
        
        inference_time_ms = (time.time() - start_time) * 1000
        # 只计算推理时间 + 网络延迟（传输已并行）
        total_time_ms = inference_time_ms + self.cloud_latency_ms
        
        return predictions, total_time_ms
    
    def evaluate_pipeline(self, dataloader, threshold: float, num_batches: Optional[int] = None,
                          enable_online_learning: bool = True) -> Dict:
        """
        流水线模式评估系统性能（异步传输 + 云端批量累积优化）
        
        优化策略：
        1. 边侧处理完立即异步"传输"样本（传输与边侧推理并行）
        2. 云端累积样本，达到 cloud_batch_size 时触发推理
        3. 传输时间被完全隐藏在边侧处理时间中
        
        Args:
            dataloader: 数据加载器
            threshold: 基础置信度阈值
            num_batches: 评估的批次数（None表示全部）
            enable_online_learning: 是否启用在线学习（默认True）
        
        Returns:
            评估结果字典
        """
        from concurrent.futures import ThreadPoolExecutor, Future
        import queue
        
        # 启用/禁用在线学习
        if self.use_learned_threshold:
            self.training_mode = enable_online_learning
            if enable_online_learning:
                self.training_buffer = []  # 清空训练缓冲区
        
        # 重置统计信息和置信度历史
        self.stats = {
            'edge_correct': 0,
            'edge_total': 0,
            'cloud_correct': 0,
            'cloud_total': 0,
            'edge_inference_time': [],
            'cloud_inference_time': [],
            'total_time': [],
            'confidences': [],
            'pipeline_overlap_time': [],
            'online_learning_updates': 0,
            'cloud_batch_calls': 0,
            'transmission_time_hidden': 0,  # 被隐藏的传输时间
            'routing_scores': []
        }
        self.confidence_history = []
        
        total_correct = 0
        total_samples = 0
        
        context_info = f"，上下文窗口={self.context_window_size}" if self.use_temporal_context else ""
        learning_info = "，在线学习已启用" if (self.use_learned_threshold and enable_online_learning) else ""
        batch_info = f"，云端批量累积={self.cloud_batch_size}"
        print(f"\n[PIPELINE] 评估置信度阈值 T = {threshold:.2f}{context_info}{learning_info}{batch_info}...")
        print(f"  异步流水线: 传输与边侧推理并行，云端批量累积后推理")
        if num_batches is not None:
            print(f"  将评估 {num_batches} 个批次（约 {num_batches * dataloader.batch_size} 样本）")
        
        batch_count = 0
        total_batches = len(dataloader) if num_batches is None else min(num_batches, len(dataloader))
        
        # 计算单次传输时间
        single_transmission_ms = (self.image_size_mb * 8) / self.bandwidth_mbps * 1000
        
        # ========== 云端累积器（模拟云端服务） ==========
        cloud_accumulator = {
            'inputs': [],
            'targets': [],
            'batch_infos': [],
            'total_samples': 0,
            'pending_transmissions': 0  # 正在传输的样本数（用于统计）
        }
        
        # 创建线程池
        with ThreadPoolExecutor(max_workers=self.pipeline_workers + 1) as executor:
            # 云端推理任务
            pending_cloud_future: Optional[Future] = None
            pending_cloud_batch_info = None
            
            # 传输任务队列（模拟异步传输）
            transmission_futures = []
            
            pipeline_start_time = time.time()
            
            def process_cloud_result(cloud_result, batch_info):
                """处理云端推理结果"""
                nonlocal total_correct, total_samples
                
                if cloud_result is None:
                    return
                
                preds_cloud, cloud_time = cloud_result
                self.stats['cloud_inference_time'].append(cloud_time)
                self.stats['cloud_batch_calls'] += 1
                
                preds_cloud_list = preds_cloud.cpu().tolist()
                targets_list = batch_info['targets']
                
                cloud_correct = sum(1 for i, pred in enumerate(preds_cloud_list) if pred == targets_list[i])
                
                self.stats['cloud_correct'] += cloud_correct
                self.stats['cloud_total'] += len(preds_cloud_list)
                total_correct += cloud_correct
            
            def simulate_transmission(samples, targets, edge_info):
                """模拟异步传输（在线程池中执行，与边侧推理并行）"""
                # 实际模拟传输时间（在线程中等待）
                num_samples = samples.shape[0]
                transmission_time = single_transmission_ms * num_samples / 1000  # 转换为秒
                time.sleep(transmission_time)
                return samples, targets, edge_info
            
            for batch_idx, batch in enumerate(dataloader):
                if num_batches is not None and batch_count >= num_batches:
                    break
                
                # 处理batch格式
                if len(batch) == 3:
                    inputs, targets, _ = batch
                elif len(batch) == 2:
                    inputs, targets = batch
                else:
                    continue
                
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                batch_size = inputs.shape[0]
                
                # ========== 阶段1: 边侧推理 ==========
                edge_start = time.time()
                logits_edge, preds_edge, edge_time = self.edge_inference(inputs)
                confidences = self.compute_confidence(logits_edge)
                routing_scores = self.compute_routing_score(logits_edge)
                
                batch_confidences = confidences.cpu().tolist()
                batch_routing_scores = routing_scores.cpu().tolist()
                with self.history_lock:
                    self.confidence_history.extend(batch_routing_scores)
                
                # ========== 阶段2: 路由决策 ==========
                with self.history_lock:
                    history_len_before = len(self.confidence_history) - len(batch_routing_scores)
                    history_confidences = self.confidence_history[:history_len_before]
                
                # 使用可学习网络计算动态阈值
                adjusted_threshold = self.get_adjusted_threshold_learned(threshold, history_confidences if len(history_confidences) > 0 else None)
                
                cloud_mask = routing_scores < adjusted_threshold
                edge_mask = ~cloud_mask
                
                cloud_indices = torch.where(cloud_mask)[0].cpu().tolist()
                edge_indices = torch.where(edge_mask)[0].cpu().tolist()
                
                edge_preds = preds_edge[edge_mask] if len(edge_indices) > 0 else torch.tensor([], device=self.device)
                edge_targets_batch = targets[edge_mask] if len(edge_indices) > 0 else torch.tensor([], device=self.device)
                edge_correct_batch = (edge_preds == edge_targets_batch).sum().item() if len(edge_indices) > 0 else 0
                
                edge_end = time.time()
                
                # ========== 阶段3: 检查已完成的传输和云端结果 ==========
                # 收集已完成的传输
                completed_transmissions = []
                for future in transmission_futures[:]:
                    if future.done():
                        completed_transmissions.append(future.result())
                        transmission_futures.remove(future)
                
                # 将已传输的样本添加到云端累积器
                for samples, sample_targets, edge_info in completed_transmissions:
                    cloud_accumulator['inputs'].append(samples)
                    cloud_accumulator['targets'].extend(sample_targets)
                    cloud_accumulator['total_samples'] += samples.shape[0]
                    cloud_accumulator['batch_infos'].append(edge_info)
                    # 统计被隐藏的传输时间
                    self.stats['transmission_time_hidden'] += single_transmission_ms * samples.shape[0]
                
                # 检查云端推理结果
                if pending_cloud_future is not None and pending_cloud_future.done():
                    cloud_result = pending_cloud_future.result()
                    process_cloud_result(cloud_result, pending_cloud_batch_info)
                    
                    for edge_res in pending_cloud_batch_info.get('edge_results', []):
                        total_correct += edge_res['edge_correct']
                        self.stats['edge_correct'] += edge_res['edge_correct']
                        self.stats['edge_total'] += edge_res['edge_total']
                        total_samples += edge_res['batch_size']
                    
                    pending_cloud_future = None
                    pending_cloud_batch_info = None
                
                # ========== 阶段4: 异步传输云端样本 ==========
                if len(cloud_indices) > 0:
                    cloud_inputs = inputs[cloud_indices].clone()
                    cloud_targets_batch = targets[cloud_indices].cpu().tolist()
                    
                    edge_info = {
                        'batch_idx': batch_idx,
                        'edge_correct': edge_correct_batch,
                        'edge_total': len(edge_indices),
                        'batch_size': batch_size,
                        'edge_time': edge_time,
                        'history_confidences': list(history_confidences)
                    }
                    
                    # 异步提交传输任务（传输与下一批次边侧推理并行）
                    future = executor.submit(simulate_transmission, cloud_inputs, cloud_targets_batch, edge_info)
                    transmission_futures.append(future)
                else:
                    # 没有云侧样本，直接记录边侧结果
                    self.stats['edge_correct'] += edge_correct_batch
                    self.stats['edge_total'] += len(edge_indices)
                    total_correct += edge_correct_batch
                    total_samples += batch_size
                
                # ========== 阶段5: 检查是否触发云端推理 ==========
                if cloud_accumulator['total_samples'] >= self.cloud_batch_size:
                    # 等待之前的云端任务完成
                    if pending_cloud_future is not None:
                        cloud_result = pending_cloud_future.result()
                        process_cloud_result(cloud_result, pending_cloud_batch_info)
                        
                        for edge_res in pending_cloud_batch_info.get('edge_results', []):
                            total_correct += edge_res['edge_correct']
                            self.stats['edge_correct'] += edge_res['edge_correct']
                            self.stats['edge_total'] += edge_res['edge_total']
                            total_samples += edge_res['batch_size']
                    
                    # 提交云端推理（使用不含传输时间的版本）
                    accumulated_inputs = torch.cat(cloud_accumulator['inputs'], dim=0)
                    pending_cloud_future = executor.submit(self.cloud_inference_no_transmission, accumulated_inputs)
                    pending_cloud_batch_info = {
                        'targets': cloud_accumulator['targets'].copy(),
                        'edge_results': cloud_accumulator['batch_infos'].copy()
                    }
                    
                    cloud_accumulator = {
                        'inputs': [],
                        'targets': [],
                        'batch_infos': [],
                        'total_samples': 0,
                        'pending_transmissions': 0
                    }
                
                # 记录时间和置信度
                self.stats['edge_inference_time'].append(edge_time)
                self.stats['confidences'].extend(batch_confidences)
                self.stats['routing_scores'].extend(batch_routing_scores)
                
                batch_count += 1
                
                # 进度显示
                if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches:
                    progress = 100 * (batch_idx + 1) / total_batches if total_batches > 0 else 0
                    current_acc = 100 * total_correct / total_samples if total_samples > 0 else 0
                    acc_info = f", 累积 {cloud_accumulator['total_samples']}" if cloud_accumulator['total_samples'] > 0 else ""
                    trans_info = f", 传输中 {len(transmission_futures)}" if len(transmission_futures) > 0 else ""
                    print(f"  进度: {progress:.1f}% ({batch_idx + 1}/{total_batches} 批次) | "
                          f"准确率 {current_acc:.2f}% | "
                          f"边侧 {self.stats['edge_total']}, 云侧 {self.stats['cloud_total']}{acc_info}{trans_info}")
            
            # ========== 处理剩余的传输和累积样本 ==========
            # 等待所有传输完成
            for future in transmission_futures:
                samples, sample_targets, edge_info = future.result()
                cloud_accumulator['inputs'].append(samples)
                cloud_accumulator['targets'].extend(sample_targets)
                cloud_accumulator['total_samples'] += samples.shape[0]
                cloud_accumulator['batch_infos'].append(edge_info)
                self.stats['transmission_time_hidden'] += single_transmission_ms * samples.shape[0]
            
            # 等待之前的云端任务完成
            if pending_cloud_future is not None:
                cloud_result = pending_cloud_future.result()
                process_cloud_result(cloud_result, pending_cloud_batch_info)
                
                for edge_res in pending_cloud_batch_info.get('edge_results', []):
                    total_correct += edge_res['edge_correct']
                    self.stats['edge_correct'] += edge_res['edge_correct']
                    self.stats['edge_total'] += edge_res['edge_total']
                    total_samples += edge_res['batch_size']
            
            # 处理剩余的累积样本（使用不含传输时间的版本，因为传输已并行完成）
            if cloud_accumulator['total_samples'] > 0:
                accumulated_inputs = torch.cat(cloud_accumulator['inputs'], dim=0)
                cloud_result = self.cloud_inference_no_transmission(accumulated_inputs)
                
                if cloud_result is not None:
                    preds_cloud, cloud_time = cloud_result
                    self.stats['cloud_inference_time'].append(cloud_time)
                    self.stats['cloud_batch_calls'] += 1
                    
                    preds_cloud_list = preds_cloud.cpu().tolist()
                    targets_list = cloud_accumulator['targets']
                    
                    cloud_correct = sum(1 for i, pred in enumerate(preds_cloud_list) if pred == targets_list[i])
                    
                    self.stats['cloud_correct'] += cloud_correct
                    self.stats['cloud_total'] += len(preds_cloud_list)
                    total_correct += cloud_correct
                
                # 处理对应的边侧结果
                for edge_res in cloud_accumulator['batch_infos']:
                    total_correct += edge_res['edge_correct']
                    self.stats['edge_correct'] += edge_res['edge_correct']
                    self.stats['edge_total'] += edge_res['edge_total']
                    total_samples += edge_res['batch_size']
            
            pipeline_end_time = time.time()
            
            # 打印批量累积统计
            if self.stats['cloud_batch_calls'] > 0:
                avg_samples_per_call = self.stats['cloud_total'] / self.stats['cloud_batch_calls']
                total_transmission_time = self.stats.get('transmission_time_hidden', 0)
                print(f"  [异步流水线] 云端调用 {self.stats['cloud_batch_calls']} 次，平均每次 {avg_samples_per_call:.1f} 样本")
                print(f"  [传输统计] 总传输时间: {total_transmission_time:.1f} ms（与边侧推理并行）")
        
        # 裁剪置信度历史
        with self.history_lock:
            if len(self.confidence_history) > self.context_window_size * 10:
                self.confidence_history = self.confidence_history[-self.context_window_size * 10:]
        
        # 计算最终指标
        overall_accuracy = 100 * total_correct / total_samples if total_samples > 0 else 0
        edge_accuracy = 100 * self.stats['edge_correct'] / self.stats['edge_total'] if self.stats['edge_total'] > 0 else 0
        cloud_accuracy = 100 * self.stats['cloud_correct'] / self.stats['cloud_total'] if self.stats['cloud_total'] > 0 else 0
        cloud_ratio = self.stats['cloud_total'] / total_samples if total_samples > 0 else 0
        
        # 计算时间指标
        avg_edge_time_batch = np.mean(self.stats['edge_inference_time']) if self.stats['edge_inference_time'] else 0
        avg_cloud_time_batch = np.mean(self.stats['cloud_inference_time']) if self.stats['cloud_inference_time'] else 0
        avg_overlap_time = np.mean(self.stats['pipeline_overlap_time']) if self.stats['pipeline_overlap_time'] else 0
        avg_routing_score = np.mean(self.stats['routing_scores']) if self.stats.get('routing_scores') else 0
        
        # 实际流水线时间（考虑重叠）
        total_pipeline_time = (pipeline_end_time - pipeline_start_time) * 1000  # ms
        avg_per_sample_latency = total_pipeline_time / total_samples if total_samples > 0 else 0
        
        # 计算非流水线模式的预估时间（用于对比）
        sequential_edge_time = sum(self.stats['edge_inference_time'])
        sequential_cloud_time = sum(self.stats['cloud_inference_time'])
        sequential_total_time = sequential_edge_time + sequential_cloud_time
        
        # 流水线节省的时间
        pipeline_savings = sequential_total_time - total_pipeline_time
        pipeline_speedup = sequential_total_time / total_pipeline_time if total_pipeline_time > 0 else 1.0
        
        # 计算速度提升（相比纯云侧推理）
        # 纯云侧基准延迟 = 实际推理时间 + 网络延迟 + 传输时间
        transmission_time_ms = (self.image_size_mb * 8) / self.bandwidth_mbps * 1000
        cloud_baseline_latency = (self.cloud_latency_ms_actual or 0) + self.cloud_latency_ms + transmission_time_ms
        
        if avg_per_sample_latency > 0:
            estimated_batch_size = total_samples / len(self.stats['edge_inference_time']) if len(self.stats['edge_inference_time']) > 0 else 1
            # 正确的 speedup_ratio：纯云侧基准延迟 / 协同推理延迟
            speedup_ratio = cloud_baseline_latency / avg_per_sample_latency
        else:
            speedup_ratio = 0
            estimated_batch_size = 0
        
        # 处理剩余的训练缓冲区（在线学习最终更新）
        online_learning_updates = self.stats.get('online_learning_updates', 0)
        if self.training_mode and self.use_learned_threshold and len(self.training_buffer) > 0:
            final_loss = self._online_update(min_samples=1)
            if final_loss is not None:
                online_learning_updates += 1
        
        # 关闭训练模式
        self.training_mode = False
        
        results_summary = {
            'threshold': threshold,
            'overall_accuracy': overall_accuracy,
            'edge_accuracy': edge_accuracy,
            'cloud_accuracy': cloud_accuracy,
            'edge_total': self.stats['edge_total'],
            'cloud_total': self.stats['cloud_total'],
            'cloud_ratio': cloud_ratio,
            'avg_edge_time_ms_batch': avg_edge_time_batch,
            'avg_cloud_time_ms_batch': avg_cloud_time_batch,
            'avg_total_time_ms_batch': avg_edge_time_batch + avg_cloud_time_batch,
            'avg_edge_time_ms': avg_edge_time_batch / estimated_batch_size if estimated_batch_size > 0 else 0,
            'avg_cloud_time_ms': avg_cloud_time_batch,
            'avg_total_time_ms': avg_edge_time_batch + avg_cloud_time_batch,
            'avg_total_time_ms_per_sample': avg_per_sample_latency,
            'avg_per_sample_latency_ms': avg_per_sample_latency,
            'estimated_batch_size': estimated_batch_size,
            'speedup_ratio': speedup_ratio,
            'speedup_percentage': (1 - 1/speedup_ratio) * 100 if speedup_ratio > 1 else 0,
            'total_samples': total_samples,
            'routing_score': self.routing_score,
            'avg_routing_score': avg_routing_score,
            # 流水线特有指标
            'pipeline_mode': True,
            'pipeline_total_time_ms': total_pipeline_time,
            'sequential_total_time_ms': sequential_total_time,
            'pipeline_savings_ms': pipeline_savings,
            'pipeline_speedup': pipeline_speedup,
            # 在线学习指标
            'online_learning_updates': online_learning_updates,
            # 批量累积指标
            'cloud_batch_calls': self.stats.get('cloud_batch_calls', 0),
            'cloud_batch_size': self.cloud_batch_size,
            # 传输优化指标
            'transmission_time_hidden_ms': self.stats.get('transmission_time_hidden', 0)
        }
        
        return results_summary


def main():
    """
    边-云协同推理系统主函数
    可以直接运行此脚本进行协同推理实验
    """
    import argparse
    import sys
    import os
    import json
    import platform
    from torch.utils.data import DataLoader
    
    # 导入 project 框架的模型创建函数
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from project import create_model_by_type
    
    parser = argparse.ArgumentParser(description='边-云协同推理系统实验（适配 project 框架）')
    
    # 数据集类型
    parser.add_argument('--dataset_type', type=str, default='ads',
                        choices=['ads', 'radioml', 'reii', 'radar', 'rml2016', 'link11', 'lora_rffi'],
                        help='数据集类型 (default: ads)')
    
    # 模型路径
    parser.add_argument('--edge_model_path', type=str, default='',
                        help='边侧模型路径（real_resnet20学生模型，训练好的模型文件）')
    parser.add_argument('--cloud_model_path', type=str, default='',
                        help='云侧模型路径（complex_resnet50教师模型，训练好的模型文件）')
    
    # 数据集路径（根据数据集类型设置默认路径）
    parser.add_argument('--data_path', type=str, default='',
                        help='数据集路径（根据dataset_type自动设置，也可手动指定）')
    
    # 数据集参数
    parser.add_argument('--num_classes', type=int, default=None,
                        help='类别数量（如果不指定，会根据数据集自动确定）')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小 (default: 32)')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='数据加载器工作线程数 (default: 0，Windows建议使用0)')
    
    # SNR过滤（仅对radioml和rml2016有效）
    def parse_snr_value(value):
        """解析SNR值，支持None字符串"""
        if value is None or value == 'None' or value == 'none' or value == '':
            return None
        try:
            return int(value)
        except ValueError:
            return None
    
    parser.add_argument('--radioml_snr_min', type=str, default=None,
                        help='RadioML/RML2016最小SNR阈值（dB），None或不指定表示不过滤。注意：如果训练时使用了SNR过滤，评估时也应使用相同的过滤')
    parser.add_argument('--radioml_snr_max', type=str, default=None,
                        help='RadioML/RML2016最大SNR阈值（dB），None或不指定表示不过滤。注意：如果训练时使用了SNR过滤，评估时也应使用相同的过滤')
    
    # 自动从训练结果目录读取配置（如果模型路径在result目录下）
    parser.add_argument('--auto_load_config', action='store_true', default=True,
                        help='自动从训练结果目录的config.json读取SNR过滤等参数（默认启用）')
    
    # 实验参数
    parser.add_argument('--thresholds', type=str, default='0.9',
                        help='置信度阈值列表，用逗号分隔（例如：0.5,0.7,0.9），默认 0.9')
    parser.add_argument('--auto_threshold', action='store_true', default=False,
                        help='根据模型复杂度自动调整初始阈值（降低延迟）')
    parser.add_argument('--auto_calibrate', action='store_true', default=True,
                        help='根据第一批次的置信度分布自动校准阈值（默认开启，推荐！自动适应不同数据集）')
    parser.add_argument('--no_auto_calibrate', dest='auto_calibrate', action='store_false',
                        help='禁用自动校准，使用--thresholds指定的固定阈值')
    parser.add_argument('--initial_cloud_ratio', type=float, default=0.01,
                        help='初始云端调用率，用于校准基础阈值 (default: 0.01即1%%)')
    parser.add_argument('--target_cloud_ratio', type=float, default=0.03,
                        help='最大云端调用率，动态调整确保不超过此值 (default: 0.03即3%%)')
    parser.add_argument('--calibration_batches', type=int, default=5,
                        help='用于校准阈值的批次数 (default: 5)')
    parser.add_argument('--threshold_min', type=float, default=0.3,
                        help='自动阈值的最小值 (default: 0.3)')
    parser.add_argument('--threshold_max', type=float, default=0.98,
                        help='自动阈值的最大值 (default: 0.98)')
    parser.add_argument('--num_batches', type=int, default=None,
                        help='评估的批次数（None表示全部，如需快速测试可设置为50）')
    
    # 网络参数（模拟）
    parser.add_argument('--cloud_latency_ms', type=float, default=10.0,
                        help='云端推理延迟（毫秒） (default: 50.0)')
    parser.add_argument('--bandwidth_mbps', type=float, default=1000.0,
                        help='带宽（Mbps） (default: 1000.0, 即 1Gbps)')
    parser.add_argument('--context_window_size', type=int, default=5,
                        help='上下文窗口大小（历史置信度数量） (default: 5)')
    parser.add_argument('--use_temporal_context', action='store_true', default=True,
                        help='是否使用上下文信息进行动态阈值调整 (default: True)')
    parser.add_argument('--disable_temporal_context', dest='use_temporal_context', action='store_false',
                        help='禁用上下文信息')
    parser.add_argument('--image_size_mb', type=float, default=0.005,
                        help='样本大小（MB） (default: 0.005, 即 5KB，适合信号数据)')
    parser.add_argument('--use_learned_threshold', action='store_true', default=True,
                        help='使用可学习的阈值调整网络 (default: True)')
    parser.add_argument('--disable_learned_threshold', dest='use_learned_threshold', action='store_false',
                        help='禁用可学习阈值网络，使用启发式规则')
    parser.add_argument('--enable_online_learning', action='store_true', default=True,
                        help='启用在线学习（边推理边更新网络）(default: True)')
    parser.add_argument('--disable_online_learning', dest='enable_online_learning', action='store_false',
                        help='禁用在线学习')
    parser.add_argument('--threshold_net_path', type=str, default=None,
                        help='阈值网络权重文件路径（用于加载预训练权重或保存训练后权重）')
    
    # 流水线处理参数（始终使用流水线模式）
    parser.add_argument('--pipeline_workers', type=int, default=2,
                        help='流水线线程池工作线程数 (default: 2)')
    parser.add_argument('--cloud_batch_size', type=int, default=32,
                        help='云端批量累积大小，累积到此数量才触发云端推理，提高GPU利用率 (default: 32)')
    parser.add_argument('--routing_score', type=str, default='confidence',
                        choices=['confidence', 'hybrid'],
                        help='Score used for edge/cloud routing. confidence preserves the original max-softmax rule; hybrid combines confidence, margin, and entropy certainty.')
    parser.add_argument('--routing_confidence_weight', type=float, default=0.5,
                        help='Hybrid routing weight for max-softmax confidence.')
    parser.add_argument('--routing_margin_weight', type=float, default=0.3,
                        help='Hybrid routing weight for top-2 probability margin.')
    parser.add_argument('--routing_entropy_weight', type=float, default=0.2,
                        help='Hybrid routing weight for entropy certainty.')
    
    # 保存路径
    parser.add_argument('--save_path', type=str, default='result_edge_cloud_collaborative',
                        help='结果保存路径 (default: result_edge_cloud_collaborative)')
    
    args = parser.parse_args()
    
    # 自动从训练结果目录读取配置（如果模型路径在result目录下）
    if args.auto_load_config and args.edge_model_path:
        # 尝试从模型路径推断训练结果目录
        edge_model_dir = os.path.dirname(os.path.abspath(args.edge_model_path))
        # 如果路径包含 kd_trained_models，则上一级目录是结果目录
        if 'kd_trained_models' in edge_model_dir:
            result_dir = os.path.dirname(edge_model_dir)
            config_path = os.path.join(result_dir, 'config.json')
            
            if os.path.exists(config_path):
                try:
                    with open(config_path, 'r', encoding='utf-8') as f:
                        train_config = json.load(f)
                    
                    print(f"\n[INFO] 从训练配置加载参数: {config_path}")
                    
                    # 读取SNR过滤参数（但需要验证数据集中是否有该范围的SNR）
                    # 注意：如果训练配置中的SNR范围与数据集不匹配，会导致测试集为空
                    if args.radioml_snr_min is None and 'radioml_snr_min' in train_config:
                        config_snr_min = train_config['radioml_snr_min']
                        # 先不自动设置，因为可能不匹配
                        print(f"   训练配置中的SNR范围: [{config_snr_min}, {train_config.get('radioml_snr_max', 'N/A')}] dB")
                        print(f"   [WARNING] 注意：如果数据集中没有该SNR范围的数据，测试集将为空")
                        print(f"   建议：先不使用SNR过滤进行评估，或检查数据集的实际SNR范围")
                        # 暂时不自动设置，让用户手动决定
                        # args.radioml_snr_min = config_snr_min
                    
                    if args.radioml_snr_max is None and 'radioml_snr_max' in train_config:
                        config_snr_max = train_config['radioml_snr_max']
                        # 暂时不自动设置
                        # args.radioml_snr_max = config_snr_max
                    
                    # 注意：训练时可能使用了噪声，但评估时通常不加噪声
                    # 如果需要完全一致，可以添加 --use_training_noise 参数
                    if 'add_noise' in train_config and train_config['add_noise']:
                        print(f"   [WARNING] 训练时使用了噪声 (type={train_config.get('noise_type', 'unknown')}, factor={train_config.get('noise_factor', 'unknown')})")
                        print(f"   评估时默认不加噪声，如需一致请手动设置")
                    
                except Exception as e:
                    print(f"   [WARNING] 读取训练配置失败: {e}")
    
    # 设置默认数据集路径（根据数据集类型）
    if not args.data_path:
        # 获取脚本所在目录（项目根目录）
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        default_paths = {
            'ads': r'E:\ADS-B_6000_100class\\',
            'radioml': r'E:\BaiduNet_Download\augmented_data.pkl',
            'reii': r'E:\BaiduNet_Download\REII\\',
            'radar': r'E:\BaiduNet_Download\Radar Emitter Individual Identification\Radar Emitter Individual Identification\dataGen\RadarDataset_20251124_144839_161000samples_Repeat1.mat',
            'rml2016': os.path.join(script_dir, 'rml2016_style_individual_modulation_data.pkl'),
            'link11': os.path.join(script_dir, 'link11_route_two_receivers_data.pkl')
        }
        args.data_path = default_paths.get(args.dataset_type, '')
        if not args.data_path:
            print(f"错误: 数据集类型 {args.dataset_type} 没有默认路径，请使用 --data_path 指定")
            return
    
    # 设置默认类别数（根据数据集类型）
    if args.num_classes is None:
        class_map = {
            'ads': 100,
            'radioml': 11,
            'reii': 3,
            'radar': 7,
            'rml2016': 6,
            'link11': 7
        }
        args.num_classes = class_map.get(args.dataset_type, 10)
    
    # 检查必需参数
    if not args.edge_model_path:
        print("错误: 请提供 --edge_model_path 参数（边侧模型路径）")
        print("示例: --edge_model_path ./result/xxx/kd_trained_models/client_001_kd_model.pth")
        return
    
    if not args.cloud_model_path:
        print("错误: 请提供 --cloud_model_path 参数（云侧模型路径）")
        print("示例: --cloud_model_path ./result/xxx/pretrained_server_model.pth")
        return
    
    # 创建保存目录
    os.makedirs(args.save_path, exist_ok=True)
    
    # 打印配置信息
    print(f"\n{'='*80}")
    print(f"[CONFIG] 边-云协同推理系统配置（适配 project 框架）")
    print(f"{'='*80}")
    print(f"[INFO] 数据集类型: {args.dataset_type}")
    print(f"[INFO] 数据集路径: {args.data_path}")
    print(f"[INFO] 边侧模型: {args.edge_model_path}")
    print(f"   模型类型: real_resnet20_{args.dataset_type}")
    print(f"[INFO] 云侧模型: {args.cloud_model_path}")
    print(f"   模型类型: complex_resnet50_{args.dataset_type}")
    print(f"[INFO] 类别数: {args.num_classes}")
    print(f"[INFO] 批次大小: {args.batch_size}")
    # 解析SNR参数用于显示
    def parse_snr_display(value):
        if value is None or value == 'None' or value == 'none' or value == '':
            return None
        try:
            return int(value)
        except (ValueError, TypeError):
            return None
    snr_min_display = parse_snr_display(args.radioml_snr_min)
    snr_max_display = parse_snr_display(args.radioml_snr_max)
    if snr_min_display is not None and snr_max_display is not None:
        print(f"[INFO] SNR过滤: [{snr_min_display}, {snr_max_display}] dB")
    else:
        print(f"[INFO] SNR过滤: 无（使用所有SNR范围）")
    print(f"{'='*80}\n")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据集
    print(f"\n{'='*80}")
    print(f"[DATA] 加载数据集")
    print(f"{'='*80}")
    
    # 解析SNR过滤参数
    def parse_snr_value(value):
        """解析SNR值，支持None字符串"""
        if value is None or value == 'None' or value == 'none' or value == '':
            return None
        try:
            return int(value)
        except (ValueError, TypeError):
            return None
    
    snr_min = parse_snr_value(args.radioml_snr_min)
    snr_max = parse_snr_value(args.radioml_snr_max)
    
    snr_filter = None
    if snr_min is not None and snr_max is not None:
        snr_filter = (snr_min, snr_max)
        print(f"   使用SNR过滤: [{snr_min}, {snr_max}] dB")
    else:
        print(f"   不使用SNR过滤（使用所有SNR范围的数据）")
    
    try:
        if args.dataset_type == 'radioml':
            from readdata_radioml import RadioMLDataset
            test_dataset = RadioMLDataset(datapath=args.data_path, split='test', 
                                         transform=None, snr_filter=snr_filter)
        elif args.dataset_type == 'rml2016':
            from readdata_rml2016 import RML2016Dataset
            # 检查是否有训练配置文件，如果有则使用相同的参数
            # 默认不使用SNR过滤和噪声（与训练时可能不一致，但更通用）
            # 如果需要与训练时完全一致，需要从config.json读取参数
            test_dataset = RML2016Dataset(
                pkl_path=args.data_path, 
                split='test',
                snr_range=snr_filter,  # 如果提供了SNR过滤参数则使用
                seed=42,
                add_noise=False,  # 评估时默认不加噪声
                noise_type='awgn',
                noise_snr_db=15,
                noise_factor=0.1
            )
        elif args.dataset_type == 'link11':
            from readdata_link11 import Link11Dataset
            test_dataset = Link11Dataset(pkl_path=args.data_path, split='test',
                                        snr_range=snr_filter, seed=42)
        elif args.dataset_type == 'lora_rffi':
            from readdata_lora_rffi import LoRaRFFIDataset
            test_dataset = LoRaRFFIDataset(args.data_path, split='test', seed=42)
        elif args.dataset_type == 'reii':
            from readdata_reii import REIIDataset
            test_dataset = REIIDataset(datapath=args.data_path, split='test', transform=None)
        elif args.dataset_type == 'radar':
            from readdata_radar import RadarDataset
            test_dataset = RadarDataset(mat_path=args.data_path, split='test', transform=None)
        else:  # ads 或其他
            from readdata_25 import subDataset
            test_dataset = subDataset(datapath=args.data_path, split='test', 
                                    transform=None, allowed_classes=None)
        
        # 获取实际类别数（如果数据集有属性）
        if hasattr(test_dataset, 'num_classes'):
            actual_num_classes = test_dataset.num_classes
            if actual_num_classes != args.num_classes:
                print(f"[WARNING] 警告: 数据集实际类别数 ({actual_num_classes}) 与指定类别数 ({args.num_classes}) 不符")
                print(f"   使用数据集实际类别数: {actual_num_classes}")
                args.num_classes = actual_num_classes
        
        # 创建数据加载器
        num_workers = args.num_workers
        if platform.system() == 'Windows' and num_workers > 0:
            num_workers = 0
            print(f"[WARNING] Windows系统自动设置 num_workers=0 避免多进程问题")
        
        # 注意：如果只评估部分批次(num_batches)，需要shuffle确保样本代表性
        # 如果评估全部数据，shuffle不影响最终结果
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=True,  # 修复：启用shuffle确保评估部分批次时样本分布均匀
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        print(f"[SUCCESS] 测试集加载成功: {len(test_dataset):,} 样本")
        
        # 检查测试集是否为空
        if len(test_dataset) == 0:
            print(f"\n[ERROR] 错误: 测试集为空！")
            if args.dataset_type in ['rml2016', 'radioml'] and (args.radioml_snr_min is not None or args.radioml_snr_max is not None):
                print(f"   可能原因: SNR过滤范围 [{args.radioml_snr_min}, {args.radioml_snr_max}] 与数据集不匹配")
                print(f"   解决方案: 移除SNR过滤，使用所有数据")
                print(f"   命令: 添加 --radioml_snr_min None --radioml_snr_max None")
                print(f"   或者: 不指定SNR参数，使用所有SNR范围的数据")
            return
        
    except Exception as e:
        print(f"[ERROR] 数据集加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 加载边侧模型（real_resnet20）
    print(f"\n{'='*80}")
    print(f"[MODEL] 加载边侧模型（real_resnet20）")
    print(f"{'='*80}")
    
    try:
        edge_model_name = f'real_resnet20_{args.dataset_type}' if args.dataset_type != 'ads' else 'real_resnet20_ads'
        edge_model = create_model_by_type(edge_model_name, args.num_classes, args.dataset_type)
        edge_model = edge_model.to(device)
        
        # 加载权重
        if not os.path.exists(args.edge_model_path):
            print(f"[ERROR] 错误: 边侧模型文件不存在: {args.edge_model_path}")
            return
        
        edge_checkpoint = torch.load(args.edge_model_path, map_location=device, weights_only=False)
        
        # 处理不同的checkpoint格式
        state_dict_to_load = None
        if isinstance(edge_checkpoint, dict):
            if 'model_state_dict' in edge_checkpoint:
                state_dict_to_load = edge_checkpoint['model_state_dict']
                print(f"   检测到checkpoint格式（包含'model_state_dict'键）")
            elif 'state_dict' in edge_checkpoint:
                state_dict_to_load = edge_checkpoint['state_dict']
                print(f"   检测到checkpoint格式（包含'state_dict'键）")
            else:
                # 可能是直接保存的state_dict
                state_dict_to_load = edge_checkpoint
                print(f"   检测到直接保存的state_dict格式")
        else:
            state_dict_to_load = edge_checkpoint
            print(f"   检测到直接保存的state_dict格式")
        
        # 加载权重并检查匹配情况
        missing_keys, unexpected_keys = edge_model.load_state_dict(state_dict_to_load, strict=False)
        
        if missing_keys:
            print(f"[WARNING] 警告: 以下键未加载（{len(missing_keys)}个）:")
            if len(missing_keys) <= 10:
                for key in missing_keys:
                    print(f"     - {key}")
            else:
                for key in missing_keys[:5]:
                    print(f"     - {key}")
                print(f"     ... 还有 {len(missing_keys)-5} 个键未显示")
        
        if unexpected_keys:
            print(f"[WARNING] 警告: 以下键在checkpoint中但不在模型中（{len(unexpected_keys)}个）:")
            if len(unexpected_keys) <= 10:
                for key in unexpected_keys:
                    print(f"     - {key}")
            else:
                for key in unexpected_keys[:5]:
                    print(f"     - {key}")
                print(f"     ... 还有 {len(unexpected_keys)-5} 个键未显示")
        
        if not missing_keys and not unexpected_keys:
            print(f"   [SUCCESS] 所有权重完美匹配")
        elif len(missing_keys) > len(state_dict_to_load) * 0.5:
            print(f"   [WARNING] 严重警告: 超过50%的权重未加载，模型可能无法正常工作！")
        
        print(f"[SUCCESS] 边侧模型加载完成")
        
    except Exception as e:
        print(f"[ERROR] 边侧模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 加载云侧模型（complex_resnet50）
    print(f"\n{'='*80}")
    print(f"[MODEL] 加载云侧模型（complex_resnet50）")
    print(f"{'='*80}")
    
    try:
        cloud_model_name = f'complex_resnet50_{args.dataset_type}' if args.dataset_type != 'ads' else 'complex_resnet50_ads'
        cloud_model = create_model_by_type(cloud_model_name, args.num_classes, args.dataset_type)
        cloud_model = cloud_model.to(device)
        
        # 加载权重
        if not os.path.exists(args.cloud_model_path):
            print(f"[ERROR] 错误: 云侧模型文件不存在: {args.cloud_model_path}")
            return
        
        cloud_checkpoint = torch.load(args.cloud_model_path, map_location=device, weights_only=False)
        
        # 处理不同的checkpoint格式
        state_dict_to_load = None
        if isinstance(cloud_checkpoint, dict):
            if 'model_state_dict' in cloud_checkpoint:
                state_dict_to_load = cloud_checkpoint['model_state_dict']
                print(f"   检测到checkpoint格式（包含'model_state_dict'键）")
            elif 'state_dict' in cloud_checkpoint:
                state_dict_to_load = cloud_checkpoint['state_dict']
                print(f"   检测到checkpoint格式（包含'state_dict'键）")
            else:
                # 可能是直接保存的state_dict
                state_dict_to_load = cloud_checkpoint
                print(f"   检测到直接保存的state_dict格式")
        else:
            state_dict_to_load = cloud_checkpoint
            print(f"   检测到直接保存的state_dict格式")
        
        # 加载权重并检查匹配情况
        missing_keys, unexpected_keys = cloud_model.load_state_dict(state_dict_to_load, strict=False)
        
        if missing_keys:
            print(f"[WARNING] 警告: 以下键未加载（{len(missing_keys)}个）:")
            if len(missing_keys) <= 10:
                for key in missing_keys:
                    print(f"     - {key}")
            else:
                for key in missing_keys[:5]:
                    print(f"     - {key}")
                print(f"     ... 还有 {len(missing_keys)-5} 个键未显示")
        
        if unexpected_keys:
            print(f"[WARNING] 警告: 以下键在checkpoint中但不在模型中（{len(unexpected_keys)}个）:")
            if len(unexpected_keys) <= 10:
                for key in unexpected_keys:
                    print(f"     - {key}")
            else:
                for key in unexpected_keys[:5]:
                    print(f"     - {key}")
                print(f"     ... 还有 {len(unexpected_keys)-5} 个键未显示")
        
        if not missing_keys and not unexpected_keys:
            print(f"   [SUCCESS] 所有权重完美匹配")
        elif len(missing_keys) > len(state_dict_to_load) * 0.5:
            print(f"   [WARNING] 严重警告: 超过50%的权重未加载，模型可能无法正常工作！")
        
        print(f"[SUCCESS] 云侧模型加载完成")
        
    except Exception as e:
        print(f"[ERROR] 云侧模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 评估边侧和云侧模型单独性能
    print(f"\n{'='*80}")
    print(f"[EVAL] 评估模型单独性能")
    print(f"{'='*80}")
    
    # 评估边侧模型（使用与训练代码相同的评估方式）
    print("\n评估边侧模型...")
    edge_model.eval()
    edge_correct = 0
    edge_total = 0
    edge_inference_times = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="边侧模型评估"):
            # 处理batch格式（兼容不同数据集的返回格式）
            if len(batch) == 3:
                inputs, targets, _ = batch
            elif len(batch) == 2:
                inputs, targets = batch
            else:
                continue
            
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # 记录推理时间
            start_time = time.time()
            
            # 直接传给模型（模型内部会处理输入格式）
            outputs = edge_model(inputs)
            
            # 处理输出（模型可能返回复数，需要取模）
            if torch.is_complex(outputs):
                outputs = torch.abs(outputs)
            
            edge_inference_times.append((time.time() - start_time) * 1000)  # ms
            
            # 计算准确率（与训练代码一致）
            _, predicted = outputs.max(1)
            edge_total += targets.size(0)
            edge_correct += predicted.eq(targets).sum().item()
    
    edge_alone_acc = 100. * edge_correct / edge_total if edge_total > 0 else 0
    edge_avg_time_per_sample = sum(edge_inference_times) / edge_total if edge_total > 0 else 0
    edge_total_wall_time = sum(edge_inference_times)  # 总推理时间（不含数据加载）
    print(f"边侧模型准确率: {edge_alone_acc:.2f}% ({edge_correct}/{edge_total})")
    print(f"边侧模型平均推理时间: {edge_avg_time_per_sample:.4f} ms/样本")
    print(f"边侧模型总推理时间: {edge_total_wall_time:.2f} ms")
    
    # 评估云侧模型（使用与训练代码相同的评估方式）
    print("\n评估云侧模型...")
    cloud_model.eval()
    cloud_correct = 0
    cloud_total = 0
    cloud_inference_times = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="云侧模型评估"):
            # 处理batch格式（兼容不同数据集的返回格式）
            if len(batch) == 3:
                inputs, targets, _ = batch
            elif len(batch) == 2:
                inputs, targets = batch
            else:
                continue
            
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # 记录推理时间
            start_time = time.time()
            
            # 直接传给模型（模型内部会处理输入格式）
            outputs = cloud_model(inputs)
            
            # 处理输出（模型可能返回复数，需要取模）
            if torch.is_complex(outputs):
                outputs = torch.abs(outputs)
            
            cloud_inference_times.append((time.time() - start_time) * 1000)  # ms
            
            # 计算准确率（与训练代码一致）
            _, predicted = outputs.max(1)
            cloud_total += targets.size(0)
            cloud_correct += predicted.eq(targets).sum().item()
    
    cloud_alone_acc = 100. * cloud_correct / cloud_total if cloud_total > 0 else 0
    cloud_avg_time_per_sample = sum(cloud_inference_times) / cloud_total if cloud_total > 0 else 0
    
    # 计算传输时延（每批次）
    transmission_time_ms = (args.image_size_mb * 8) / args.bandwidth_mbps * 1000
    
    # 云侧总延迟 = 推理时间 + 网络延迟 + 传输时延（平摊到每样本）
    cloud_total_time_per_sample = cloud_avg_time_per_sample + (args.cloud_latency_ms + transmission_time_ms) / args.batch_size
    
    print(f"云侧模型准确率: {cloud_alone_acc:.2f}% ({cloud_correct}/{cloud_total})")
    print(f"云侧模型平均推理时间: {cloud_avg_time_per_sample:.4f} ms/样本")
    print(f"云侧传输时延: {transmission_time_ms:.2f} ms/批次 ({transmission_time_ms/args.batch_size:.4f} ms/样本)")
    print(f"云侧网络延迟: {args.cloud_latency_ms:.2f} ms/批次 ({args.cloud_latency_ms/args.batch_size:.4f} ms/样本)")
    print(f"云侧模型总延迟（含传输+网络）: {cloud_total_time_per_sample:.4f} ms/样本")
    
    # 计算边侧相对云侧的速度提升
    edge_vs_cloud_speedup = cloud_total_time_per_sample / edge_avg_time_per_sample if edge_avg_time_per_sample > 0 else 0
    print(f"\n纯边侧推理相比纯云侧推理速度提升: {edge_vs_cloud_speedup:.2f}x")
    
    # 创建协同推理系统
    print(f"\n{'='*80}")
    print(f"[INIT] 初始化边-云协同推理系统")
    print(f"{'='*80}")
    
    collaborative_system = EdgeCloudCollaborativeInference(
        edge_model=edge_model,
        cloud_model=cloud_model,
        device=device,
        dataset_type=args.dataset_type,
        cloud_latency_ms=args.cloud_latency_ms,
        bandwidth_mbps=args.bandwidth_mbps,
        image_size_mb=args.image_size_mb,
        context_window_size=args.context_window_size,
        use_temporal_context=args.use_temporal_context,
        use_learned_threshold=args.use_learned_threshold,
        enable_pipeline=True,  # 始终使用流水线模式
        pipeline_workers=args.pipeline_workers,
        cloud_batch_size=args.cloud_batch_size,
        target_cloud_ratio=args.target_cloud_ratio,  # 目标云端调用率
        routing_score=args.routing_score,
        routing_confidence_weight=args.routing_confidence_weight,
        routing_margin_weight=args.routing_margin_weight,
        routing_entropy_weight=args.routing_entropy_weight
    )
    
    # 加载阈值网络权重（如果指定了路径且文件存在）
    if args.threshold_net_path and args.use_learned_threshold:
        if os.path.exists(args.threshold_net_path):
            collaborative_system.load_threshold_network(args.threshold_net_path)
        else:
            print(f"[INFO] 阈值网络权重文件不存在，将使用随机初始化并在线学习")
    
    # 解析阈值列表
    thresholds = [float(t.strip()) for t in args.thresholds.split(',')]
    
    # 如果启用自动阈值调整，根据模型复杂度计算最优阈值
    if args.auto_threshold:
        print(f"\n{'='*80}")
        print(f"[AUTO-THRESHOLD] 根据模型复杂度自动调整阈值")
        print(f"{'='*80}")
        
        # 打印模型复杂度信息
        edge_params = sum(p.numel() for p in edge_model.parameters())
        cloud_params = sum(p.numel() for p in cloud_model.parameters())
        complexity_ratio = cloud_params / max(edge_params, 1)
        
        print(f"边侧模型参数量: {edge_params:,} ({edge_params/1e6:.2f}M)")
        print(f"云侧模型参数量: {cloud_params:,} ({cloud_params/1e6:.2f}M)")
        print(f"复杂度比（云侧/边侧）: {complexity_ratio:.2f}x")
        
        # 测量实际推理延迟
        print(f"\n测量实际推理延迟...")
        if args.dataset_type == 'rml2016':
            dummy_input = torch.randn(1, 600, dtype=torch.complex64, device=device)
        elif args.dataset_type in ('link11', 'lora_rffi'):
            dummy_input = torch.randn(1, 1024, dtype=torch.complex64, device=device)
        else:
            input_length_map = {'ads': 4096, 'radioml': 128, 'reii': 2000, 'radar': 500, 'rml2016': 600, 'lora_rffi': 1024}
            input_length = input_length_map.get(args.dataset_type, 4096)
            dummy_input = torch.randn(1, input_length, dtype=torch.complex64, device=device)
        
        # 预热
        with torch.no_grad():
            for _ in range(5):
                _ = edge_model(dummy_input)
                _ = cloud_model(dummy_input)
        
        # 测量边侧延迟
        edge_times = []
        with torch.no_grad():
            for _ in range(20):
                start = time.time()
                _ = edge_model(dummy_input)
                edge_times.append((time.time() - start) * 1000)
        edge_latency = np.mean(edge_times)
        
        # 测量云侧延迟
        cloud_times = []
        with torch.no_grad():
            for _ in range(20):
                start = time.time()
                _ = cloud_model(dummy_input)
                cloud_times.append((time.time() - start) * 1000)
        cloud_latency = np.mean(cloud_times)
        
        # 计算总云侧延迟（包括网络延迟）
        total_cloud_latency = cloud_latency + args.cloud_latency_ms
        
        print(f"边侧推理延迟: {edge_latency:.2f} ms/样本")
        print(f"云侧推理延迟: {cloud_latency:.2f} ms/样本")
        print(f"云侧总延迟（含网络）: {total_cloud_latency:.2f} ms/样本")
        print(f"延迟比（云侧/边侧）: {total_cloud_latency/max(edge_latency, 0.1):.2f}x")
        
        # 根据延迟比和复杂度比自动计算阈值
        latency_ratio = total_cloud_latency / max(edge_latency, 0.1)
        
        # 策略：延迟比越高，阈值越高 → 上传越多（利用云侧高准确率）
        if latency_ratio > 10:
            adjustment = 0.08  # 云侧延迟高，提高阈值，增加上传
        elif latency_ratio > 5:
            adjustment = 0.05
        elif latency_ratio > 2:
            adjustment = 0.02
        else:
            adjustment = -0.02  # 云侧延迟不高，降低阈值，减少上传
        
        # 根据复杂度比微调
        if complexity_ratio > 10:
            adjustment += 0.03
        elif complexity_ratio > 5:
            adjustment += 0.01
        
        # 使用第一个阈值作为基础
        base_threshold = thresholds[0] if thresholds else 0.9
        auto_threshold = base_threshold + adjustment
        auto_threshold = max(0.7, min(0.98, auto_threshold))
        
        print(f"\n自动计算的阈值: {auto_threshold:.2f} (基础: {base_threshold:.2f}, 调整: {adjustment:+.2f})")
        print(f"预期效果: 在保证准确率的同时，优化延迟性能")
        
        # 使用自动计算的阈值
        thresholds = [auto_threshold]
    
    print(f"\n将测试以下置信度阈值: {thresholds}")
    
    # 评估不同阈值下的性能
    print(f"\n{'='*80}")
    print(f"[EXPERIMENT] 开始协同推理实验")
    print(f"[PIPELINE] 流水线模式（工作线程: {args.pipeline_workers}）")
    print(f"{'='*80}")
    
    all_results = []
    
    # 使用自动校准模式
    if args.auto_calibrate:
        print(f"\n[AUTO-CALIBRATE] 使用自动校准模式")
        print(f"  初始云端调用率: {args.initial_cloud_ratio:.1%}（用于校准基础阈值）")
        print(f"  最大云端调用率: {args.target_cloud_ratio:.1%}（动态调整上限）")
        
        # 使用初始云端调用率校准基础阈值
        calibrated_threshold = collaborative_system.calibrate_threshold(
            test_loader, 
            target_cloud_ratio=args.initial_cloud_ratio,  # 使用初始云端调用率
            calibration_batches=args.calibration_batches
        )
        
        # 设置最大云端调用率（动态调整的约束）
        collaborative_system.target_cloud_ratio = args.target_cloud_ratio
        
        # 使用校准后的阈值进行评估
        results = collaborative_system.evaluate(
            test_loader,
            threshold=calibrated_threshold,
            num_batches=args.num_batches,
            enable_online_learning=args.enable_online_learning if args.use_learned_threshold else False
        )
        all_results.append(results)
        
        print(f"\n自动校准阈值 T = {calibrated_threshold:.4f} 的结果:")
        print(f"  整体准确率: {results['overall_accuracy']:.2f}%")
        print(f"  边侧准确率: {results['edge_accuracy']:.2f}%")
        print(f"  云侧准确率: {results['cloud_accuracy']:.2f}%")
        print(f"  云端调用率: {results['cloud_ratio']:.2%} (目标: ≤{args.target_cloud_ratio:.1%})")
        print(f"  平均延迟: {results['avg_per_sample_latency_ms']:.4f} ms/样本")
        
        # 更新 thresholds 列表用于后续保存
        thresholds = [calibrated_threshold]
    else:
        # 使用手动指定的阈值
        for threshold in thresholds:
            results = collaborative_system.evaluate(
                test_loader,
                threshold=threshold,
                num_batches=args.num_batches,
                enable_online_learning=args.enable_online_learning if args.use_learned_threshold else False
            )
            all_results.append(results)
            
            print(f"\n阈值 T = {threshold:.2f} 的结果:")
            print(f"  整体准确率: {results['overall_accuracy']:.2f}%")
            print(f"  边侧准确率: {results['edge_accuracy']:.2f}%")
            print(f"  云侧准确率: {results['cloud_accuracy']:.2f}%")
            print(f"  云端调用率: {results['cloud_ratio']:.2%}")
            print(f"  平均延迟: {results['avg_per_sample_latency_ms']:.4f} ms/样本")
    
    # 保存结果到JSON
    results_file = os.path.join(args.save_path, 'collaborative_inference_results.json')
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            'edge_alone_accuracy': edge_alone_acc,
            'cloud_alone_accuracy': cloud_alone_acc,
            'threshold_results': all_results,
            'experiment_config': {
                'dataset_type': args.dataset_type,
                'data_path': args.data_path,
                'edge_model_path': args.edge_model_path,
                'cloud_model_path': args.cloud_model_path,
                'num_classes': args.num_classes,
                'batch_size': args.batch_size,
                'confidence_thresholds': thresholds,
                'cloud_latency_ms': args.cloud_latency_ms,
                'bandwidth_mbps': args.bandwidth_mbps,
                'image_size_mb': args.image_size_mb,
                'routing_score': args.routing_score,
                'routing_confidence_weight': args.routing_confidence_weight,
                'routing_margin_weight': args.routing_margin_weight,
                'routing_entropy_weight': args.routing_entropy_weight
            }
        }, f, indent=2, ensure_ascii=False)
    
    print(f"实验结果已保存到: {results_file}")
    
    # 保存阈值网络权重（如果指定了路径且启用了可学习阈值）
    if args.use_learned_threshold:
        if args.threshold_net_path:
            threshold_save_path = args.threshold_net_path
        else:
            threshold_save_path = os.path.join(args.save_path, 'threshold_network.pth')
        collaborative_system.save_threshold_network(threshold_save_path)
    
    # 打印总结
    print(f"\n{'='*80}")
    print(f"[SUMMARY] 实验总结")
    print(f"{'='*80}")
    print(f"边侧模型单独准确率: {edge_alone_acc:.2f}%")
    print(f"云侧模型单独准确率: {cloud_alone_acc:.2f}%")
    
    print(f"\n不同阈值下的协同推理结果:")
    print(f"{'阈值':<8} {'整体准确率':<12} {'云端调用率':<12} {'平均延迟(ms)':<15}")
    print("-" * 50)
    for r in all_results:
        print(f"{r['threshold']:<8.2f} {r['overall_accuracy']:<12.2f} {r['cloud_ratio']:<12.2%} {r['avg_per_sample_latency_ms']:<15.4f}")
    
    # 找到最佳阈值
    if all_results:
        best_result = max(all_results, key=lambda x: x['overall_accuracy'] - 10 * x['cloud_ratio'])
        print(f"\n最佳阈值（平衡点）: T = {best_result['threshold']:.2f}")
        print(f"  整体准确率: {best_result['overall_accuracy']:.2f}%")
        print(f"  云端调用率: {best_result['cloud_ratio']:.2%}")
        
        best_accuracy = max(all_results, key=lambda x: x['overall_accuracy'])
        print(f"\n最高准确率阈值: T = {best_accuracy['threshold']:.2f}")
        print(f"  整体准确率: {best_accuracy['overall_accuracy']:.2f}%")
        print(f"  云端调用率: {best_accuracy['cloud_ratio']:.2%}")
    
    print(f"\n[SAVE] 结果保存路径: {args.save_path}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
