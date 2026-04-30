"""
Probabilistic Knowledge Transfer (PKT)
概率知识迁移：通过概率分布匹配迁移知识
论文: Learning Deep Representations with Probabilistic Knowledge Transfer (ECCV 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class PKT(nn.Module):
    """
    PKT损失：通过余弦相似度构建概率分布并匹配
    """
    def __init__(self):
        super(PKT, self).__init__()

    def forward(self, f_s, f_t):
        """
        Args:
            f_s: 学生特征 [B, C] 或 [B, C, H, W]
            f_t: 教师特征 [B, C] 或 [B, C, H, W]
        
        Returns:
            PKT损失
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
        
        # 归一化特征
        f_s = F.normalize(f_s, p=2, dim=1)  # [B, C]
        f_t = F.normalize(f_t, p=2, dim=1)  # [B, C]
        
        # 计算余弦相似度矩阵（概率转移矩阵）
        # P = softmax(f @ f^T / tau)
        with torch.no_grad():
            t_prob = self.cosine_similarity_matrix(f_t)  # [B, B]
        
        s_prob = self.cosine_similarity_matrix(f_s)  # [B, B]
        
        # KL散度损失
        loss = F.kl_div(F.log_softmax(s_prob, dim=1), 
                        F.softmax(t_prob, dim=1), 
                        reduction='batchmean')
        
        return loss

    def cosine_similarity_matrix(self, f, eps=1e-8):
        """
        计算余弦相似度矩阵
        
        Args:
            f: 归一化特征 [B, C]
        
        Returns:
            相似度矩阵 [B, B]
        """
        # f已归一化，所以余弦相似度 = f @ f^T
        sim_matrix = torch.mm(f, f.t())  # [B, B]
        
        # 避免数值不稳定
        sim_matrix = torch.clamp(sim_matrix, -1 + eps, 1 - eps)
        
        return sim_matrix

