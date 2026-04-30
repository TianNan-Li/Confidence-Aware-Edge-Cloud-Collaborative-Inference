"""
Similarity-Preserving Knowledge Distillation (SP)
相似性保持知识蒸馏：保持样本间的相似性结构
论文: Similarity-Preserving Knowledge Distillation (ICCV 2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class Similarity(nn.Module):
    """
    相似性保持损失
    通过匹配样本间的相似性矩阵来迁移知识
    """
    def __init__(self):
        super(Similarity, self).__init__()

    def forward(self, g_s, g_t):
        """
        Args:
            g_s: 学生模型中间特征列表
            g_t: 教师模型中间特征列表
        
        Returns:
            相似性损失列表
        """
        return [self.similarity_loss(f_s, f_t) for f_s, f_t in zip(g_s, g_t)]

    def similarity_loss(self, f_s, f_t):
        """
        计算单层的相似性损失
        
        Args:
            f_s: 学生特征 [B, C, H, W]
            f_t: 教师特征 [B, C, H, W]
        """
        # 转换复数特征为实数
        f_s = convert_complex_to_real(f_s)
        f_t = convert_complex_to_real(f_t)
        
        # 展平特征：[B, C*H*W]
        bsz = f_s.size(0)
        f_s = f_s.view(bsz, -1)
        f_t = f_t.view(bsz, -1)
        
        # 归一化
        f_s = F.normalize(f_s, p=2, dim=1)
        f_t = F.normalize(f_t, p=2, dim=1)
        
        # 计算相似性矩阵（Gram矩阵）
        # G_s = f_s @ f_s^T, G_t = f_t @ f_t^T
        G_s = torch.mm(f_s, f_s.t())  # [B, B]
        G_t = torch.mm(f_t, f_t.t())  # [B, B]
        
        # 归一化相似性矩阵
        G_s = F.normalize(G_s, p=2, dim=1)
        G_t = F.normalize(G_t, p=2, dim=1)
        
        # L2损失
        loss = (G_s - G_t).pow(2).mean()
        return loss

