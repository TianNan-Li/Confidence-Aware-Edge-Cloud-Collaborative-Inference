"""
Flow of Solution Procedure (FSP)
流程方案迁移：迁移特征流矩阵
论文: A Gift from Knowledge Distillation: Fast Optimization, Network Minimization and Transfer Learning (CVPR 2017)
"""

import torch
import torch.nn as nn
from ._base import convert_complex_to_real


class FSP(nn.Module):
    """
    FSP矩阵损失
    通过匹配相邻层特征之间的Gram矩阵来迁移知识流
    """
    def __init__(self, s_shapes, t_shapes):
        super(FSP, self).__init__()
        """
        Args:
            s_shapes: 学生模型各层特征形状列表
            t_shapes: 教师模型各层特征形状列表
        """
        # FSP需要计算相邻层之间的Gram矩阵
        # 因此需要n-1对FSP矩阵（n层特征）
        assert len(s_shapes) == len(t_shapes), 'Student and teacher must have same number of feature layers'
        self.s_shapes = s_shapes
        self.t_shapes = t_shapes

    def forward(self, g_s, g_t):
        """
        Args:
            g_s: 学生模型特征列表 [feat1, feat2, ..., featn]
            g_t: 教师模型特征列表 [feat1, feat2, ..., featn]
        
        Returns:
            FSP损失（所有相邻层对的损失和）
        """
        s_fsp = self.compute_fsp(g_s)  # 学生的FSP矩阵列表
        t_fsp = self.compute_fsp(g_t)  # 教师的FSP矩阵列表
        
        loss = 0
        for s, t in zip(s_fsp, t_fsp):
            # 归一化FSP矩阵
            s_norm = s / (s.size(1) * s.size(2) * s.size(3))  # [B, C1*C2]
            t_norm = t / (t.size(1) * t.size(2) * t.size(3))  # [B, C1*C2]
            loss += (s_norm - t_norm).pow(2).mean()
        
        return loss

    def compute_fsp(self, g):
        """
        计算FSP矩阵（相邻层之间的Gram矩阵）
        
        Args:
            g: 特征列表 [feat1, feat2, ..., featn]
                每个feat形状为 [B, C, H, W]
        
        Returns:
            FSP矩阵列表 [fsp1, fsp2, ..., fsp(n-1)]
                每个fsp形状为 [B, C1*C2]
        """
        fsp_list = []
        for i in range(len(g) - 1):
            # 转换复数特征为实数
            f1 = convert_complex_to_real(g[i])      # [B, C1, H1, W1]
            f2 = convert_complex_to_real(g[i + 1])  # [B, C2, H2, W2]
            
            # 调整f2的空间分辨率与f1一致
            if f1.size(2) != f2.size(2) or f1.size(3) != f2.size(3):
                f2 = nn.functional.adaptive_avg_pool2d(f2, (f1.size(2), f1.size(3)))
            
            # 计算Gram矩阵: G = F1^T * F2
            # F1: [B, C1, H*W], F2: [B, C2, H*W]
            b, c1, h, w = f1.size()
            c2 = f2.size(1)
            
            f1 = f1.view(b, c1, h * w)  # [B, C1, H*W]
            f2 = f2.view(b, c2, h * w)  # [B, C2, H*W]
            
            # Gram矩阵: [B, C1, H*W] @ [B, H*W, C2] = [B, C1, C2]
            fsp = torch.bmm(f1, f2.transpose(1, 2))  # [B, C1, C2]
            fsp = fsp.view(b, -1)  # [B, C1*C2]
            
            fsp_list.append(fsp)
        
        return fsp_list

