"""
Decoupled Knowledge Distillation (DKD)
解耦知识蒸馏：TCKD（目标类知识）+ NCKD（非目标类知识）
论文: Decoupled Knowledge Distillation (CVPR 2022)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_gt_mask(logits, target):
    """获取真实标签的mask"""
    target = target.reshape(-1)
    mask = torch.zeros_like(logits).scatter_(1, target.unsqueeze(1), 1).bool()
    return mask


def _get_other_mask(logits, target):
    """获取非真实标签的mask"""
    target = target.reshape(-1)
    mask = torch.ones_like(logits).scatter_(1, target.unsqueeze(1), 0).bool()
    return mask


def cat_mask(t, mask1, mask2):
    """将tensor按mask分为两部分并拼接"""
    t1 = (t * mask1).sum(dim=1, keepdims=True)
    t2 = (t * mask2).sum(1, keepdims=True)
    rt = torch.cat([t1, t2], dim=1)
    return rt


class DKDLoss(nn.Module):
    """
    解耦知识蒸馏损失
    将知识分为：
    - TCKD: 目标类知识（Target Class Knowledge Distillation）
    - NCKD: 非目标类知识（Non-target Class Knowledge Distillation）
    """
    def __init__(self, alpha=1.0, beta=1.0, temperature=4.0):
        super(DKDLoss, self).__init__()
        self.alpha = alpha  # TCKD权重
        self.beta = beta    # NCKD权重
        self.temperature = temperature

    def forward(self, logits_student, logits_teacher, target, temperature=None):
        """
        Args:
            logits_student: 学生模型logits [B, num_classes]
            logits_teacher: 教师模型logits [B, num_classes]
            target: 真实标签 [B]
            temperature: 温度参数（支持标量或逐样本[B]）
        
        Returns:
            DKD损失 = alpha * TCKD + beta * NCKD
        """
        # 使用传入的温度或默认温度
        if temperature is None:
            temp = self.temperature
        else:
            temp = temperature
        
        gt_mask = _get_gt_mask(logits_student, target)
        other_mask = _get_other_mask(logits_student, target)

        # 支持标量温度与按样本温度（形状[B]或[B,1]）
        if isinstance(temp, torch.Tensor):
            temp_vec = temp
            if temp_vec.dim() == 1:
                temp_vec = temp_vec.view(-1, 1)
            elif temp_vec.dim() == 0:
                temp_vec = temp_vec.view(1, 1).expand(logits_student.size(0), 1)
            temp_vec = temp_vec.to(device=logits_student.device, dtype=logits_student.dtype)
            scaled_s = logits_student / temp_vec
            scaled_t = logits_teacher / temp_vec
        else:
            # temperature 为标量
            temp_scalar = float(temp)
            scaled_s = logits_student / temp_scalar
            scaled_t = logits_teacher / temp_scalar

        # TCKD: Target Class Knowledge Distillation
        pred_student = F.softmax(scaled_s, dim=1)
        pred_teacher = F.softmax(scaled_t, dim=1)
        pred_student = cat_mask(pred_student, gt_mask, other_mask)
        pred_teacher = cat_mask(pred_teacher, gt_mask, other_mask)
        log_pred_student = torch.log(pred_student)
        tckd_per = F.kl_div(log_pred_student, pred_teacher, reduction='none').sum(dim=1)  # [B]

        # NCKD: Non-target Class Knowledge Distillation
        pred_teacher_part2 = F.softmax(
            scaled_t - 1000.0 * gt_mask, dim=1
        )
        log_pred_student_part2 = F.log_softmax(
            scaled_s - 1000.0 * gt_mask, dim=1
        )
        nckd_per = F.kl_div(log_pred_student_part2, pred_teacher_part2, reduction='none').sum(dim=1)  # [B]

        # 温度平方缩放
        if isinstance(temp, torch.Tensor):
            t2 = (temp_vec.view(-1) ** 2)  # [B]
        else:
            t2 = torch.tensor(temp_scalar, device=logits_student.device, dtype=logits_student.dtype) ** 2

        tckd_loss = (tckd_per * t2).mean()
        nckd_loss = (nckd_per * t2).mean()

        loss = self.alpha * tckd_loss + self.beta * nckd_loss
        return loss

