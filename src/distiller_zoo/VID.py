"""
Variational Information Distillation (VID)
变分信息蒸馏：通过最大化互信息迁移知识
论文: Variational Information Distillation for Knowledge Transfer (CVPR 2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class VIDLoss(nn.Module):
    """
    VID损失：通过变分下界估计互信息并最大化
    """
    def __init__(self, num_input_channels, num_mid_channel, num_target_channels, 
                 init_var=5.0, eps=1e-5):
        super(VIDLoss, self).__init__()
        """
        Args:
            num_input_channels: 输入通道数（学生特征）
            num_mid_channel: 中间层通道数
            num_target_channels: 目标通道数（教师特征）
            init_var: 方差初始值
            eps: 数值稳定性常数
        """
        self.regressor = nn.Sequential(
            nn.Conv2d(num_input_channels, num_mid_channel, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_mid_channel, num_mid_channel, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_mid_channel, num_target_channels, kernel_size=3, padding=1),
        )
        
        # 初始化方差
        self.log_var = nn.Parameter(torch.ones(1) * init_var)
        self.eps = eps

    def forward(self, f_s, f_t):
        """
        Args:
            f_s: 学生特征 [B, C_s, H, W]
            f_t: 教师特征 [B, C_t, H, W]
        
        Returns:
            VID损失（负互信息下界）
        """
        # 转换复数特征为实数
        f_s = convert_complex_to_real(f_s)
        f_t = convert_complex_to_real(f_t)
        
        # 预测教师特征的均值
        pred_mean = self.regressor(f_s)  # [B, C_t, H, W]
        
        # 方差（所有位置共享）
        pred_var = torch.exp(self.log_var) + self.eps  # 标量
        
        # 负对数似然损失（变分下界的负数）
        # -log p(f_t | f_s) = 0.5 * [log(2π*var) + (f_t - pred_mean)^2 / var]
        neg_log_prob = 0.5 * (
            torch.log(2 * torch.tensor(3.1415926, device=f_t.device, dtype=pred_var.dtype) * pred_var) +
            (f_t - pred_mean).pow(2) / pred_var
        )
        
        loss = neg_log_prob.mean()
        return loss


