"""
FitNet: Hints for Thin Deep Nets
中间层特征匹配（Hint Loss）
论文: FitNets: Hints for Thin Deep Nets (ICLR 2015)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class HintLoss(nn.Module):
    """
    FitNet Hint损失
    通过匹配中间层特征来迁移知识
    """
    def __init__(self):
        super(HintLoss, self).__init__()
        self.crit = nn.MSELoss()

    def forward(self, f_s, f_t):
        """
        Args:
            f_s: 学生模型中间特征 [B, C_s, H, W]
            f_t: 教师模型中间特征 [B, C_t, H, W]
        
        Returns:
            MSE损失
        """
        # 转换复数特征为实数
        f_s = convert_complex_to_real(f_s)
        f_t = convert_complex_to_real(f_t)
        
        # 如果通道数不同，需要使用ConvReg进行对齐（在外部处理）
        # 这里假设特征已经对齐
        return self.crit(f_s, f_t)


class ConvReg(nn.Module):
    """
    卷积回归层，用于对齐学生和教师的特征维度
    """
    def __init__(self, s_shape, t_shape, use_relu=True):
        super(ConvReg, self).__init__()
        """
        Args:
            s_shape: 学生特征形状 [B, C_s, H, W]
            t_shape: 教师特征形状 [B, C_t, H, W]
        """
        # 提取通道数
        self.s_C = s_shape[1]
        self.t_C = t_shape[1]
        
        # 1x1卷积进行通道对齐
        self.conv = nn.Conv2d(self.s_C, self.t_C, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(self.t_C)
        self.relu = nn.ReLU(inplace=True) if use_relu else None
        
        # 初始化
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.bn.weight, 1)
        nn.init.constant_(self.bn.bias, 0)

    def forward(self, x):
        """
        Args:
            x: 学生特征 [B, C_s, H, W]
        
        Returns:
            对齐后的特征 [B, C_t, H, W]
        """
        x = self.conv(x)
        x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

