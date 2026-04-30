"""
Correlation Congruence (CC)
相关一致性：通过特征相关矩阵匹配迁移知识
论文: Correlation Congruence for Knowledge Distillation (ICCV 2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class Correlation(nn.Module):
    """
    相关一致性损失
    通过匹配样本间的相关矩阵来迁移知识
    """
    def __init__(self):
        super(Correlation, self).__init__()

    def forward(self, f_s, f_t):
        """
        Args:
            f_s: 学生嵌入特征 [B, C]
            f_t: 教师嵌入特征 [B, C]
        
        Returns:
            相关一致性损失
        """
        # 转换复数特征为实数
        f_s = convert_complex_to_real(f_s)
        f_t = convert_complex_to_real(f_t)
        
        # 如果是4D特征，进行全局平均池化
        if f_s.dim() == 4:
            f_s = F.adaptive_avg_pool2d(f_s, (1, 1))
            f_s = f_s.view(f_s.size(0), -1)
        if f_t.dim() == 4:
            f_t = F.adaptive_avg_pool2d(f_t, (1, 1))
            f_t = f_t.view(f_t.size(0), -1)
        
        # 计算相关矩阵
        corr_s = self.get_correlation_matrix(f_s)  # [B, B]
        corr_t = self.get_correlation_matrix(f_t)  # [B, B]
        
        # L2损失
        loss = (corr_s - corr_t).pow(2).mean()
        return loss

    def get_correlation_matrix(self, f):
        """
        计算特征的相关矩阵
        
        Args:
            f: 特征 [B, C]
        
        Returns:
            相关矩阵 [B, B]
        """
        # 中心化特征
        f = f - f.mean(dim=0, keepdim=True)  # [B, C]
        
        # 归一化
        f = F.normalize(f, p=2, dim=1)  # [B, C]
        
        # 相关矩阵 = f @ f^T
        corr = torch.mm(f, f.t())  # [B, B]
        
        return corr


class LinearEmbed(nn.Module):
    """
    线性嵌入层，用于将特征投影到统一维度
    """
    def __init__(self, dim_in, dim_out):
        super(LinearEmbed, self).__init__()
        self.linear = nn.Linear(dim_in, dim_out)
        
        # 初始化
        nn.init.xavier_normal_(self.linear.weight)
        nn.init.constant_(self.linear.bias, 0)

    def forward(self, x):
        """
        Args:
            x: 输入特征 [B, dim_in] 或 [B, C, H, W]
        
        Returns:
            嵌入特征 [B, dim_out]
        """
        # 如果是4D特征，进行全局平均池化
        if x.dim() == 4:
            x = F.adaptive_avg_pool2d(x, (1, 1))
            x = x.view(x.size(0), -1)
        
        x = self.linear(x)
        return x

