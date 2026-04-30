"""
Base classes for knowledge distillation
"""

import torch
import torch.nn as nn


class Distiller(nn.Module):
    """Base distillation class"""
    def __init__(self):
        super(Distiller, self).__init__()
    
    def forward(self, *args, **kwargs):
        raise NotImplementedError


def convert_complex_to_real(x):
    """
    将复数张量转换为实数张量（用于特征对齐）
    
    Args:
        x: 复数张量 [B, C, H, W] complex
        
    Returns:
        实数张量 [B, C, H, W] float（使用幅度）
    """
    if torch.is_complex(x):
        return torch.abs(x)
    return x

