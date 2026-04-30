"""
Relational Knowledge Distillation (RKD)
关系知识蒸馏：迁移样本间的关系结构
论文: Relational Knowledge Distillation (CVPR 2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ._base import convert_complex_to_real


class RKDLoss(nn.Module):
    """
    关系知识蒸馏损失
    包括：
    - Distance-wise loss: 样本间距离关系
    - Angle-wise loss: 样本间角度关系
    """
    def __init__(self, w_d=25.0, w_a=50.0):
        super(RKDLoss, self).__init__()
        self.w_d = w_d  # 距离损失权重
        self.w_a = w_a  # 角度损失权重

    def forward(self, f_s, f_t):
        """
        Args:
            f_s: 学生特征 [B, C] 或 [B, C, H, W]
            f_t: 教师特征 [B, C] 或 [B, C, H, W]
        
        Returns:
            RKD损失 = w_d * distance_loss + w_a * angle_loss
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
        
        # 计算距离损失和角度损失
        loss_d = self.rkd_distance_loss(f_s, f_t)
        loss_a = self.rkd_angle_loss(f_s, f_t)
        
        return self.w_d * loss_d + self.w_a * loss_a

    def rkd_distance_loss(self, f_s, f_t):
        """
        距离关系损失：保持样本间的相对距离
        
        Args:
            f_s: 学生特征 [B, C]
            f_t: 教师特征 [B, C]
        """
        # 计算样本间的欧氏距离矩阵
        # [B, B]
        with torch.no_grad():
            t_d = self.pdist(f_t, squared=False)
            mean_td = t_d[t_d > 0].mean()
            t_d = t_d / mean_td  # 归一化
        
        s_d = self.pdist(f_s, squared=False)
        mean_sd = s_d[s_d > 0].mean()
        s_d = s_d / mean_sd  # 归一化
        
        # Huber损失
        loss = F.smooth_l1_loss(s_d, t_d, reduction='mean')
        return loss

    def rkd_angle_loss(self, f_s, f_t):
        """
        角度关系损失：保持样本三元组的角度关系
        
        Args:
            f_s: 学生特征 [B, C]
            f_t: 教师特征 [B, C]
        """
        # 以每个样本为中心，计算与其他样本的角度
        with torch.no_grad():
            td = (f_t.unsqueeze(0) - f_t.unsqueeze(1))  # [B, B, C]
            norm_td = F.normalize(td, p=2, dim=2)  # [B, B, C]
            t_angle = torch.bmm(norm_td, norm_td.transpose(1, 2)).view(-1)  # [B*B*B]

        sd = (f_s.unsqueeze(0) - f_s.unsqueeze(1))  # [B, B, C]
        norm_sd = F.normalize(sd, p=2, dim=2)  # [B, B, C]
        s_angle = torch.bmm(norm_sd, norm_sd.transpose(1, 2)).view(-1)  # [B*B*B]

        loss = F.smooth_l1_loss(s_angle, t_angle, reduction='mean')
        return loss

    def pdist(self, feat, squared=False, eps=1e-12):
        """
        计算成对欧氏距离矩阵
        
        Args:
            feat: [B, C]
            squared: 是否返回平方距离
        
        Returns:
            距离矩阵 [B, B]
        """
        feat_square = feat.pow(2).sum(dim=1)  # [B]
        feat_prod = torch.mm(feat, feat.t())  # [B, B]
        feat_dist = (feat_square.unsqueeze(1) + feat_square.unsqueeze(0) - 2 * feat_prod).clamp(min=eps)  # [B, B]
        
        if not squared:
            feat_dist = feat_dist.sqrt()
        
        # 将对角线设为0
        feat_dist = feat_dist.clone()
        feat_dist[range(len(feat)), range(len(feat))] = 0
        
        return feat_dist

