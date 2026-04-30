"""
Factor Transfer (FT)
因子迁移：通过因子分解迁移知识
论文: Paraphrasing Complex Network: Network Compression via Factor Transfer (NeurIPS 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class FactorTransfer(nn.Module):
    """
    因子迁移损失
    通过SVD因子分解迁移知识
    """
    def __init__(self, p=2):
        super(FactorTransfer, self).__init__()
        self.p = p  # L_p范数

    def forward(self, f_s, f_t):
        """
        Args:
            f_s: 学生因子 [B, C, H, W]
            f_t: 教师因子（已通过paraphraser） [B, C, H, W]
        
        Returns:
            因子迁移损失
        """
        # 转换复数特征为实数
        f_s = convert_complex_to_real(f_s)
        f_t = convert_complex_to_real(f_t)
        
        # L_p范数损失
        return (f_s - f_t).abs().pow(self.p).mean()


class Paraphraser(nn.Module):
    """
    Paraphraser（释义器）：用于提取教师特征的因子表示
    """
    def __init__(self, t_shape, k=0.5):
        super(Paraphraser, self).__init__()
        """
        Args:
            t_shape: 教师特征形状 [B, C, H, W]
            k: 因子降维比例
        """
        in_channel = t_shape[1]
        out_channel = int(in_channel * k)
        
        # 编码器：降维
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(in_channel),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(0.1, inplace=True),
        )
        
        # 解码器：升维
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(0.1, inplace=True),
            nn.ConvTranspose2d(out_channel, in_channel, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(in_channel),
            nn.LeakyReLU(0.1, inplace=True),
        )
        
        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, f_t, is_factor=False):
        """
        Args:
            f_t: 教师特征 [B, C, H, W]
            is_factor: 是否返回因子（编码后的特征）
        
        Returns:
            重构的教师特征或因子
        """
        # 转换复数特征为实数
        f_t = convert_complex_to_real(f_t)
        
        factor = self.encoder(f_t)
        
        if is_factor:
            return factor
        else:
            rec = self.decoder(factor)
            return rec


class Translator(nn.Module):
    """
    Translator（翻译器）：将学生特征映射到因子空间
    """
    def __init__(self, s_shape, t_shape, k=0.5):
        super(Translator, self).__init__()
        """
        Args:
            s_shape: 学生特征形状
            t_shape: 教师特征形状
            k: 因子降维比例
        """
        in_channel = s_shape[1]
        out_channel = int(t_shape[1] * k)
        
        self.translator = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.LeakyReLU(0.1, inplace=True),
        )
        
        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, f_s):
        """
        Args:
            f_s: 学生特征 [B, C_s, H, W]
        
        Returns:
            翻译后的因子 [B, C_factor, H, W]
        """
        # 转换复数特征为实数
        f_s = convert_complex_to_real(f_s)
        
        return self.translator(f_s)

