"""
Attention Transfer
注意力迁移：迁移教师模型的注意力图
论文: Paying More Attention to Attention (ICLR 2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class Attention(nn.Module):
    """
    注意力迁移损失
    通过匹配空间注意力图来迁移知识
    """
    def __init__(self, p=2):
        super(Attention, self).__init__()
        self.p = p  # 注意力图的归一化指数

    def forward(self, g_s, g_t):
        """
        Args:
            g_s: 学生模型中间特征列表 [feat1, feat2, ...]
            g_t: 教师模型中间特征列表 [feat1, feat2, ...]
        
        Returns:
            注意力迁移损失列表
        """
        return [self.at_loss(f_s, f_t) for f_s, f_t in zip(g_s, g_t)]

    def at_loss(self, f_s, f_t):
        """
        计算单层的注意力迁移损失
        
        Args:
            f_s: 学生特征 [B, C, H, W]
            f_t: 教师特征 [B, C, H, W]
        """
        # 转换复数特征为实数
        f_s = convert_complex_to_real(f_s)
        f_t = convert_complex_to_real(f_t)
        
        # 计算注意力图（沿通道维度求和）
        s_attention = F.normalize(f_s.pow(self.p).mean(1).view(f_s.size(0), -1))
        t_attention = F.normalize(f_t.pow(self.p).mean(1).view(f_t.size(0), -1))
        
        # L2距离
        return (s_attention - t_attention).pow(2).mean()

