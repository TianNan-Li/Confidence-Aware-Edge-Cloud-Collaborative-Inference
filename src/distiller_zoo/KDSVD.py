"""
Knowledge Distillation via Singular Value Decomposition (KDSVD)
基于奇异值分解的知识蒸馏
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class KDSVD(nn.Module):
    """
    KDSVD损失：通过SVD分解的奇异值匹配迁移知识
    """
    def __init__(self):
        super(KDSVD, self).__init__()

    def forward(self, g_s, g_t):
        """
        Args:
            g_s: 学生模型中间特征列表
            g_t: 教师模型中间特征列表
        
        Returns:
            KDSVD损失列表
        """
        return [self.svd_loss(f_s, f_t) for f_s, f_t in zip(g_s, g_t)]

    def svd_loss(self, f_s, f_t):
        """
        计算单层的SVD损失
        
        Args:
            f_s: 学生特征 [B, C, H, W] 或 [B, C]
            f_t: 教师特征 [B, C, H, W] 或 [B, C]
        """
        # 转换复数特征为实数
        f_s = convert_complex_to_real(f_s)
        f_t = convert_complex_to_real(f_t)
        
        # 处理不同维度的特征
        if f_s.dim() == 4:
            # Reshape为 [B, C, H*W]
            b, c, h, w = f_s.size()
            f_s = f_s.view(b, c, h * w)
            f_t = f_t.view(b, c, h * w)
        elif f_s.dim() == 2:
            # 已经是2D特征 [B, C]，添加一个维度变成 [B, C, 1]
            f_s = f_s.unsqueeze(2)
            f_t = f_t.unsqueeze(2)
        else:
            # 其他情况，flatten后处理
            b = f_s.size(0)
            f_s = f_s.view(b, -1).unsqueeze(2)  # [B, features, 1]
            f_t = f_t.view(b, -1).unsqueeze(2)
        
        # 对每个样本计算SVD并匹配奇异值
        loss = 0
        for i in range(b):
            # 计算SVD
            # U_s @ S_s @ V_s^T = f_s[i]
            try:
                _, S_s, _ = torch.svd(f_s[i])  # S_s: [min(C, H*W)]
                _, S_t, _ = torch.svd(f_t[i])  # S_t: [min(C, H*W)]
                
                # 归一化奇异值
                S_s = F.normalize(S_s, p=1, dim=0)
                S_t = F.normalize(S_t, p=1, dim=0)
                
                # L2损失
                loss += (S_s - S_t).pow(2).sum()
            except:
                # SVD可能失败（数值不稳定），跳过该样本
                continue
        
        loss = loss / b
        return loss


