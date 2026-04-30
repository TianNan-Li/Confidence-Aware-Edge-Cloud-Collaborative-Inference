#!/usr/bin/env python3
"""
训练可学习阈值调整网络

该脚本通过强化学习训练阈值调整网络，使其学会在不同上下文下选择最优阈值。
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Optional
import random
from edge_cloud_collaborative import EdgeCloudCollaborativeInference

class ThresholdNetworkTrainer:
    """
    阈值调整网络训练器
    """

    def __init__(self, device='cpu'):
        self.device = device
        self.network = self._build_network().to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=1e-3)
        self.criterion = nn.MSELoss()  # 回归损失

        # 经验回放缓冲区
        self.replay_buffer = []
        self.buffer_size = 10000

    def _build_network(self):
        """构建阈值调整网络"""
        return EdgeCloudCollaborativeInference._build_threshold_network(None)

    def collect_experience(self, edge_model, cloud_model, dataloader, num_episodes=100):
        """
        收集训练经验

        Args:
            edge_model: 边侧模型
            cloud_model: 云侧模型
            dataloader: 数据加载器
            num_episodes: 收集经验的轮数
        """
        print(f"[TRAIN] 开始收集训练经验，共 {num_episodes} 轮...")

        for episode in range(num_episodes):
            if episode % 20 == 0:
                print(f"[TRAIN] Episode {episode}/{num_episodes}")

            # 随机选择一个阈值
            base_threshold = random.uniform(0.4, 0.9)

            # 创建协同推理系统（不使用学习网络）
            system = EdgeCloudCollaborativeInference(
                edge_model=edge_model,
                cloud_model=cloud_model,
                device=self.device,
                dataset_type='ads',
                context_window_size=5,
                use_temporal_context=True,
                use_learned_threshold=False  # 不使用学习网络
            )

            # 运行推理，收集结果
            results = []
            for batch_idx, (inputs, targets) in enumerate(dataloader):
                if batch_idx >= 10:  # 限制每个episode的batch数量
                    break

                batch_result = system.context_aware_inference(inputs, targets, base_threshold)
                results.append(batch_result)

                # 为每个样本收集经验
                for i in range(len(system.confidence_history) - 1):
                    if i >= len(batch_result['confidences']):
                        continue

                    # 获取当前样本的上下文
                    context_start = max(0, i - 5)
                    context_confidences = system.confidence_history[context_start:i+1]

                    if len(context_confidences) >= 3:  # 至少需要3个上下文样本
                        # 计算统计特征
                        hist_tensor = torch.tensor(context_confidences, dtype=torch.float32)
                        hist_mean = hist_tensor.mean().item()
                        hist_std = hist_tensor.std().item() if len(context_confidences) > 1 else 0.0
                        hist_min = hist_tensor.min().item()
                        hist_max = hist_tensor.max().item()

                        # 构建特征向量
                        recent_confs = context_confidences[-4:] if len(context_confidences) >= 4 else context_confidences
                        while len(recent_confs) < 4:
                            recent_confs.append(hist_mean)

                        state = [
                            hist_mean, hist_std, hist_min, hist_max,
                            base_threshold, len(context_confidences),
                            recent_confs[0], recent_confs[1], recent_confs[2], recent_confs[3]
                        ]

                        # 计算奖励（基于实际推理结果）
                        current_conf = context_confidences[-1]
                        cloud_indices = [idx for idx, conf in enumerate(batch_result['confidences'][:len(system.confidence_history)])
                                       if conf < base_threshold and idx < len(system.confidence_history)]

                        # 简单奖励函数：高准确率 + 低云端调用率
                        accuracy = batch_result['overall_accuracy']
                        cloud_ratio = len(cloud_indices) / max(1, len(batch_result['confidences']))

                        # 奖励 = 准确率权重 + 云端调用惩罚
                        reward = accuracy * 0.7 - cloud_ratio * 30  # 经验值

                        # 存储经验
                        experience = {
                            'state': state,
                            'threshold': base_threshold,
                            'reward': reward,
                            'next_accuracy': accuracy,
                            'next_cloud_ratio': cloud_ratio
                        }

                        self.replay_buffer.append(experience)
                        if len(self.replay_buffer) > self.buffer_size:
                            self.replay_buffer.pop(0)

        print(f"[TRAIN] 经验收集完成，共收集 {len(self.replay_buffer)} 条经验")

    def train(self, num_epochs=100, batch_size=64):
        """
        训练阈值调整网络

        Args:
            num_epochs: 训练轮数
            batch_size: 批次大小
        """
        print(f"[TRAIN] 开始训练网络，共 {num_epochs} 轮...")

        for epoch in range(num_epochs):
            if len(self.replay_buffer) < batch_size:
                continue

            # 从经验回放中采样
            batch = random.sample(self.replay_buffer, batch_size)

            # 准备训练数据
            states = []
            targets = []

            for experience in batch:
                state = experience['state']
                reward = experience['reward']

                # 简单策略：基于奖励调整阈值
                # 如果奖励高，保持当前阈值；如果奖励低，调整阈值
                if reward > 50:  # 高奖励
                    target_threshold = experience['threshold']  # 保持
                elif reward > 20:  # 中等奖励
                    target_threshold = experience['threshold'] * 0.95  # 稍微降低
                else:  # 低奖励
                    target_threshold = experience['threshold'] * 1.05  # 稍微提高

                # 限制范围
                target_threshold = max(0.3, min(0.95, target_threshold))

                states.append(state)
                targets.append(target_threshold)

            # 转换为tensor
            states_tensor = torch.tensor(states, dtype=torch.float32, device=self.device)
            targets_tensor = torch.tensor(targets, dtype=torch.float32, device=self.device)

            # 前向传播
            self.optimizer.zero_grad()
            predictions = self.network(states_tensor).squeeze()
            loss = self.criterion(predictions, targets_tensor)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            if epoch % 10 == 0:
                print(".4f")

        print("[TRAIN] 训练完成")

    def save_model(self, path):
        """保存训练好的模型"""
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"[SAVE] 模型已保存到 {path}")

    def load_model(self, path):
        """加载训练好的模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"[LOAD] 模型已从 {path} 加载")

def main():
    """主函数：训练阈值调整网络"""
    print("="*80)
    print("阈值调整网络训练器")
    print("="*80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建训练器
    trainer = ThresholdNetworkTrainer(device=device)

    # 这里需要实际的模型和数据加载器
    # 为了演示，我们只创建训练器实例
    print("[INFO] 阈值调整网络训练器已创建")
    print("[INFO] 要实际训练，需要提供边侧模型、云侧模型和数据加载器")
    print("[INFO] 使用方法：")
    print("  trainer.collect_experience(edge_model, cloud_model, dataloader)")
    print("  trainer.train(num_epochs=100)")
    print("  trainer.save_model('threshold_net.pth')")

if __name__ == '__main__':
    main()