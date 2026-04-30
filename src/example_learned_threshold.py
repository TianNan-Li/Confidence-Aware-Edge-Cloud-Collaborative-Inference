#!/usr/bin/env python3
"""
可学习阈值调整网络使用示例

展示如何使用训练好的阈值调整网络进行边侧-云侧协同推理。
"""

import torch
import argparse
from edge_cloud_collaborative import EdgeCloudCollaborativeInference
from train_threshold_network import ThresholdNetworkTrainer

def load_trained_threshold_network(system, model_path):
    """
    加载训练好的阈值调整网络到协同推理系统中

    Args:
        system: EdgeCloudCollaborativeInference实例
        model_path: 训练好的模型路径
    """
    if system.threshold_net is not None:
        checkpoint = torch.load(model_path, map_location=system.device)
        system.threshold_net.load_state_dict(checkpoint['network_state_dict'])
        print(f"[LOAD] 已加载训练好的阈值调整网络: {model_path}")
    else:
        print("[WARNING] 系统未启用可学习阈值功能")

def example_usage():
    """
    使用示例：演示可学习阈值调整网络的使用流程
    """
    print("="*80)
    print("可学习阈值调整网络使用示例")
    print("="*80)

    # 1. 创建协同推理系统（启用可学习阈值）
    print("\n1. 创建协同推理系统（启用可学习阈值）")

    # 这里需要实际的模型路径
    # edge_model_path = "path/to/edge/model.pth"
    # cloud_model_path = "path/to/cloud/model.pth"
    # threshold_model_path = "path/to/trained/threshold_net.pth"

    print("示例代码结构：")
    print("""
    # 加载模型
    edge_model = load_edge_model(edge_model_path)
    cloud_model = load_cloud_model(cloud_model_path)

    # 创建系统（启用可学习阈值）
    system = EdgeCloudCollaborativeInference(
        edge_model=edge_model,
        cloud_model=cloud_model,
        device=device,
        use_learned_threshold=True  # 启用可学习阈值
    )

    # 加载训练好的阈值调整网络
    load_trained_threshold_network(system, threshold_model_path)

    # 运行推理
    results = system.evaluate(dataloader, threshold=0.7)
    """)

    # 2. 训练流程示例
    print("\n2. 阈值调整网络训练流程")

    print("训练步骤：")
    print("1) 收集经验：使用不同阈值运行推理，记录上下文特征和性能表现")
    print("2) 训练网络：通过监督学习优化阈值预测")
    print("3) 保存模型：保存训练好的网络参数")
    print("4) 部署使用：在推理时使用学习到的阈值调整策略")

    print("\n训练代码示例：")
    print("""
    # 创建训练器
    trainer = ThresholdNetworkTrainer(device=device)

    # 收集经验
    trainer.collect_experience(edge_model, cloud_model, dataloader, num_episodes=200)

    # 训练网络
    trainer.train(num_epochs=100, batch_size=64)

    # 保存模型
    trainer.save_model('learned_threshold_net.pth')
    """)

    # 3. 性能对比
    print("\n3. 性能对比")

    print("启发式规则 vs 可学习网络：")
    print("- 启发式规则：固定公式 adjustment = (hist_mean - T) × 0.3")
    print("- 可学习网络：通过训练数据学习最优调整策略")
    print("- 优势：可学习网络可以捕捉更复杂的上下文模式，理论上性能更优")
    print("- 劣势：需要训练数据和计算资源")

    print("\n预期效果：")
    print("- 在简单环境中：两种方法性能相近")
    print("- 在复杂/动态环境中：可学习网络可能表现更好")
    print("- 在数据分布与训练集相似的场景下：可学习网络优势明显")

    # 4. 使用建议
    print("\n4. 使用建议")

    print("何时使用可学习阈值：")
    print("- 数据集较大，有足够训练数据")
    print("- 信号环境复杂多变")
    print("- 对性能有较高要求")
    print("- 有GPU资源进行训练")

    print("\n何时使用启发式规则：")
    print("- 计算资源受限")
    print("- 数据集较小")
    print("- 需要快速部署")
    print("- 对性能要求不是极致")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='可学习阈值调整网络使用示例')
    parser.add_argument('--mode', type=str, default='example',
                        choices=['example', 'train', 'evaluate'],
                        help='运行模式：example(示例)/train(训练)/evaluate(评估)')

    args = parser.parse_args()

    if args.mode == 'example':
        example_usage()
    elif args.mode == 'train':
        print("训练模式：请参考 train_threshold_network.py")
    elif args.mode == 'evaluate':
        print("评估模式：请参考 edge_cloud_collaborative.py 中的 --use_learned_threshold 参数")

if __name__ == '__main__':
    main()