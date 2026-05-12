"""
RadioML 数据集加载模块
模仿 readdata_25.py 的结构，用于加载 pkl 格式的 RadioML 数据集
"""

import torch
from torch.utils.data import Dataset
import pickle
import numpy as np
import random
import os


class RadioMLDataset(Dataset):
    """
    RadioML 数据集类
    模仿 subDataset 的结构
    
    数据格式: {(调制类型, SNR): numpy数组(N, 2, 128)}
    """
    
    def __init__(self, datapath, transform, split, snr_filter=None):
        """
        初始化 RadioML 数据集
        
        Args:
            datapath: pkl 文件路径
            transform: 数据变换（保持接口一致，实际可能不用）
            split: 'train', 'valid', 或 'test'
            snr_filter: SNR 过滤，tuple (min_snr, max_snr) 或 None 表示使用所有
        """
        self.datapath = datapath
        self.split = split
        self.transform = transform
        self.snr_filter = snr_filter
        
        # 加载和处理数据
        self._load_and_split_data()
        
    def _load_and_split_data(self):
        """加载 pkl 文件并划分数据集 - 内存优化版本"""
        
        # 第一步：加载并立即处理，只保留当前 split 需要的数据
        print(f"正在加载 RadioML 数据集: {self.datapath}")
        print(f"   目标 split: {self.split}")
        
        with open(self.datapath, 'rb') as f:
            raw_data = pickle.load(f)
        
        # 提取所有调制类型并创建标签映射
        modulations = sorted(list(set([key[0] for key in raw_data.keys()])))
        modulation_to_label = {mod: idx for idx, mod in enumerate(modulations)}
        self.num_classes = len(modulations)
        
        print("[OK] 数据加载完成")
        print(f"   调制类型: {modulations}")
        print(f"   类别数: {self.num_classes}")
        print(f"   正在划分数据集...")
        
        # 第二步：收集样本索引（不复制数据）
        sample_indices = []  # 存储 (key, sample_idx) 的列表
        
        for key in raw_data.keys():
            modulation, snr = key
            
            # SNR 过滤
            if self.snr_filter is not None:
                min_snr, max_snr = self.snr_filter
                if snr < min_snr or snr > max_snr:
                    continue
            
            num_samples = len(raw_data[key])
            for i in range(num_samples):
                sample_indices.append((key, i))
        
        # 第三步：划分索引
        random.seed(42)
        random.shuffle(sample_indices)
        
        n_total = len(sample_indices)
        n_train = int(n_total * 0.7)
        n_val = int(n_total * 0.15)
        
        if self.split == 'train':
            selected_indices = sample_indices[:n_train]
        elif self.split == 'valid':
            selected_indices = sample_indices[n_train:n_train + n_val]
        elif self.split == 'test':
            selected_indices = sample_indices[n_train + n_val:]
        else:
            raise ValueError(f"Unknown split: {self.split}")
        
        # 第四步：只提取当前 split 需要的数据
        print(f"   正在提取 {self.split} 数据...")
        self.samples = []
        
        for key, idx in selected_indices:
            modulation, snr = key
            label = modulation_to_label[modulation]
            data = raw_data[key][idx].copy()  # 复制单个样本
            
            self.samples.append({
                'data': data,
                'label': label,
                'modulation': modulation,
                'snr': snr
            })
        
        # 第五步：释放原始数据内存
        del raw_data
        import gc
        gc.collect()
        
        # 打印信息
        print(f"[OK] {self.split} 数据集准备完成: {len(self.samples):,} 样本")
        print(f"   (原始数据已释放，节省内存)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        返回格式与 subDataset 保持一致：(复数张量, 标签)
        """
        sample = self.samples[idx]
        data = sample['data']  # (2, 128)
        label = sample['label']
        
        # 转换为 float32
        data = data.astype(np.float32)
        
        # 转换为 PyTorch 张量
        data_real = torch.from_numpy(data[0])  # (128,)
        data_imag = torch.from_numpy(data[1])  # (128,)
        
        # 转换为复数格式，与 subDataset 的输出格式一致
        out = torch.view_as_complex(torch.stack([data_real, data_imag], dim=-1))
        
        return out, label


if __name__ == '__main__':
    # 测试代码
    pkl_path = r'E:\BaiduNet_Download\augmented_data.pkl'
    
    print("测试 RadioML 数据集加载...")
    print("="*70)
    
    # 创建数据集
    train_dataset = RadioMLDataset(datapath=pkl_path, split='train', transform=None, snr_filter=None)
    val_dataset = RadioMLDataset(datapath=pkl_path, split='valid', transform=None, snr_filter=None)
    test_dataset = RadioMLDataset(datapath=pkl_path, split='test', transform=None, snr_filter=None)
    
    print(f"\n数据集大小:")
    print(f"  训练集: {len(train_dataset):,}")
    print(f"  验证集: {len(val_dataset):,}")
    print(f"  测试集: {len(test_dataset):,}")
    print(f"  类别数: {train_dataset.num_classes}")
    
    # 测试读取
    print(f"\n测试读取第一个样本:")
    data, label = train_dataset[0]
    print(f"  数据形状: {data.shape}")
    print(f"  数据类型: {data.dtype}")
    print(f"  标签: {label}")
    
    print("\n[OK] 测试通过！")
