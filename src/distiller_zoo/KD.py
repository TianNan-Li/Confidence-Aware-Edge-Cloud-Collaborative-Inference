"""
Knowledge Distillation Loss (KL Divergence)
支持标量温度和逐样本温度（用于自适应蒸馏）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillKL(nn.Module):
    """
    标准知识蒸馏：KL散度损失
    支持逐样本温度调整（用于自适应蒸馏）
    """
    def __init__(self, temperature=4.0):
        super(DistillKL, self).__init__()
        self.temperature = temperature
    
    def forward(self, y_s, y_t, temperature=None):
        """
        Args:
            y_s: 学生模型输出 [B, num_classes]
            y_t: 教师模型输出 [B, num_classes]
            temperature: 温度参数，可以是：
                - None: 使用self.temperature
                - 标量: 所有样本使用相同温度
                - Tensor [B]: 每个样本使用不同温度（自适应蒸馏）
        
        Returns:
            KL散度损失
        """
        # 确定使用的温度
        if temperature is None:
            temp = self.temperature
        else:
            temp = temperature
        
        # 转换为tensor
        if not torch.is_tensor(temp):
            T = torch.tensor(float(temp), device=y_s.device, dtype=y_s.dtype)
        else:
            T = temp.to(dtype=y_s.dtype, device=y_s.device)
        
        # 形状处理：若为逐样本温度 [B]，则扩展为 [B,1] 以便广播
        if T.dim() == 0:
            pass  # 标量
        elif T.dim() == 1:
            T = T.view(-1, 1)
        else:
            T = T.view(T.size(0), -1)[:, :1]
        
        # 数值稳定性：确保温度为正数
        T = torch.clamp(T, min=1e-3)
        
        # KL散度计算（保留温度梯度）
        p_s = F.log_softmax(y_s / T, dim=1)
        p_t = F.softmax(y_t / T, dim=1)
        kl = F.kl_div(p_s, p_t, reduction='batchmean')
        
        # 温度平方缩放（对温度梯度脱钩，避免通过增大T降低损失）
        T_scale = (T.mean().detach() ** 2)
        loss = kl * T_scale
        
        return loss

