"""
Activation Boundaries (AB) / Abound
激活边界：通过匹配激活边界迁移知识
论文: Knowledge Transfer via Distillation of Activation Boundaries Formed by Hidden Neurons (AAAI 2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class ABLoss(nn.Module):
    """
    激活边界损失
    通过匹配特征的边缘分布和成对连接器来迁移知识
    """
    def __init__(self, num_layers):
        super(ABLoss, self).__init__()
        """
        Args:
            num_layers: 需要匹配的层数
        """
        self.num_layers = num_layers
        self.criterion = nn.MSELoss()

    def forward(self, g_s, g_t):
        """
        Args:
            g_s: 学生模型中间特征列表（经过connector）
            g_t: 教师模型中间特征列表
        
        Returns:
            AB损失
        """
        loss = 0
        for i in range(self.num_layers):
            # 转换复数特征为实数
            f_s = convert_complex_to_real(g_s[i])
            f_t = convert_complex_to_real(g_t[i])
            
            # 边缘分布匹配（通道维度的均值和方差）
            loss += self.margin_loss(f_s, f_t)
        
        return loss / self.num_layers

    def margin_loss(self, f_s, f_t):
        """
        边缘分布损失：匹配特征的均值和方差
        
        Args:
            f_s: 学生特征 [B, C, H, W]
            f_t: 教师特征 [B, C, H, W]
        """
        # 计算每个通道的均值和方差
        # [B, C]
        s_mean = f_s.mean(dim=[2, 3])
        t_mean = f_t.mean(dim=[2, 3])
        
        s_var = f_s.var(dim=[2, 3])
        t_var = f_t.var(dim=[2, 3])
        
        # 匹配均值和方差
        loss_mean = self.criterion(s_mean, t_mean)
        loss_var = self.criterion(s_var, t_var)
        
        return loss_mean + loss_var


class Connector(nn.Module):
    """
    连接器：用于对齐学生和教师的特征形状
    """
    def __init__(self, s_shapes, t_shapes):
        super(Connector, self).__init__()
        """
        Args:
            s_shapes: 学生特征形状列表
            t_shapes: 教师特征形状列表
        """
        self.s_shapes = s_shapes
        self.t_shapes = t_shapes
        
        # 为每层创建卷积连接器
        self.connectors = nn.ModuleList()
        for s_shape, t_shape in zip(s_shapes, t_shapes):
            s_c = s_shape[1]  # 学生通道数
            t_c = t_shape[1]  # 教师通道数
            
            connector = nn.Sequential(
                nn.Conv2d(s_c, t_c, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(t_c)
            )
            
            # 初始化
            nn.init.kaiming_normal_(connector[0].weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(connector[1].weight, 1)
            nn.init.constant_(connector[1].bias, 0)
            
            self.connectors.append(connector)

    def forward(self, g_s):
        """
        Args:
            g_s: 学生特征列表
        
        Returns:
            对齐后的特征列表
        """
        out = []
        for i, f_s in enumerate(g_s):
            # 转换复数特征为实数
            f_s = convert_complex_to_real(f_s)
            # 使用连接器对齐
            out.append(self.connectors[i](f_s))
        return out

