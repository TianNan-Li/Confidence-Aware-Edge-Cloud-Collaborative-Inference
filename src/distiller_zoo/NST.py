"""
Neural Selective Transfer (NST)
神经选择迁移：迁移归一化特征的分布
论文: Like What You Like: Knowledge Distill via Neuron Selectivity Transfer (ICLR 2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class NSTLoss(nn.Module):
    """
    NST损失：通过MMD（Maximum Mean Discrepancy）匹配特征分布
    """
    def __init__(self):
        super(NSTLoss, self).__init__()

    def forward(self, g_s, g_t):
        """
        Args:
            g_s: 学生模型中间特征列表
            g_t: 教师模型中间特征列表
        
        Returns:
            NST损失列表
        """
        return [self.nst_loss(f_s, f_t) for f_s, f_t in zip(g_s, g_t)]

    def nst_loss(self, f_s, f_t):
        """
        计算单层的NST损失
        
        Args:
            f_s: 学生特征 [B, C, H, W]
            f_t: 教师特征 [B, C, H, W]
        """
        # 转换复数特征为实数
        f_s = convert_complex_to_real(f_s)
        f_t = convert_complex_to_real(f_t)
        
        # 归一化特征
        f_s = self.normalize(f_s)  # [B, C, H, W]
        f_t = self.normalize(f_t)  # [B, C, H, W]
        
        # 计算多项式核MMD
        return self.poly_kernel_mmd(f_s, f_t)

    def normalize(self, f):
        """
        归一化特征（减均值除标准差）
        
        Args:
            f: [B, C, H, W]
        
        Returns:
            归一化后的特征 [B, C, H, W]
        """
        # 沿空间维度归一化
        f = f.view(f.size(0), f.size(1), -1)  # [B, C, H*W]
        f_mean = f.mean(dim=2, keepdim=True)  # [B, C, 1]
        f_std = f.std(dim=2, keepdim=True)    # [B, C, 1]
        f = (f - f_mean) / (f_std + 1e-6)
        return f

    def poly_kernel_mmd(self, f_s, f_t, degree=2):
        """
        多项式核MMD
        
        Args:
            f_s: 学生特征 [B, C, H*W]
            f_t: 教师特征 [B, C, H*W]
            degree: 多项式阶数
        """
        # 将特征reshape为 [B*H*W, C]
        f_s = f_s.permute(0, 2, 1).contiguous().view(-1, f_s.size(1))  # [B*H*W, C]
        f_t = f_t.permute(0, 2, 1).contiguous().view(-1, f_t.size(1))  # [B*H*W, C]
        
        # 计算核矩阵
        def poly_kernel(x, y):
            # (x^T * y + 1)^degree
            return (torch.mm(x, y.t()) + 1).pow(degree)
        
        # MMD = E[k(s,s)] + E[k(t,t)] - 2*E[k(s,t)]
        k_ss = poly_kernel(f_s, f_s).mean()
        k_tt = poly_kernel(f_t, f_t).mean()
        k_st = poly_kernel(f_s, f_t).mean()
        
        loss = k_ss + k_tt - 2 * k_st
        return loss

