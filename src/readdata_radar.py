import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


class RadarDataset(Dataset):
    """
    Radar Emitter Individual Identification Dataset
    
    Data format:
    - X: (2, 500, num_samples) - IQ signals with 500 time points
    - Y: (1, num_samples) - Class labels (1-7)
    """
    
    def __init__(self, mat_path, split='train', test_size=0.2, val_size=0.1, seed=42, transform=None):
        """
        Args:
            mat_path: Path to the .mat file
            split: 'train', 'val', or 'test'
            test_size: Proportion of test set (default: 0.2)
            val_size: Proportion of validation set from remaining data (default: 0.1)
            seed: Random seed for reproducibility
            transform: Optional transforms to be applied on samples
        """
        self.transform = transform
        self.split = split
        
        # Load data from .mat file
        with h5py.File(mat_path, 'r') as mat:
            X = np.array(mat['X'])  # Shape: (2, 500, num_samples)
            Y = np.array(mat['Y']).flatten()  # Shape: (num_samples,)
        
        # Convert to (num_samples, 2, 500) format for easier indexing
        num_samples = X.shape[2]
        X = np.transpose(X, (2, 0, 1))  # (num_samples, 2, 500)
        
        # Split data: train/val/test
        # First split: separate test set
        train_val_indices, test_indices = train_test_split(
            np.arange(num_samples),
            test_size=test_size,
            random_state=seed,
            stratify=Y
        )
        
        # Second split: separate val from train
        train_val_Y = Y[train_val_indices]
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=val_size / (1 - test_size),
            random_state=seed,
            stratify=train_val_Y
        )
        
        # Select data based on split
        if split == 'train':
            self.indices = train_indices
        elif split == 'val':
            self.indices = val_indices
        elif split == 'test':
            self.indices = test_indices
        else:
            raise ValueError(f"Invalid split: {split}")
        
        self.X = X[self.indices]  # (num_split_samples, 2, 500)
        self.Y = Y[self.indices]  # (num_split_samples,)
        
        # Convert labels to 0-indexed (from 1-7 to 0-6)
        self.Y = self.Y - 1
        
        self.num_classes = len(np.unique(self.Y))
        
        print(f"RadarDataset {split} split: {len(self.Y)} samples, {self.num_classes} classes")

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, idx):
        # Get IQ data: (2, 500)
        iq_data = self.X[idx]  # (2, 500)
        
        # Convert to complex tensor: (500,)
        I = torch.from_numpy(iq_data[0]).float()
        Q = torch.from_numpy(iq_data[1]).float()
        signal = torch.complex(I, Q)
        
        # Get label
        label = torch.tensor(self.Y[idx], dtype=torch.long)
        
        if self.transform:
            signal = self.transform(signal)
        
        return signal, label


def get_radar_dataloaders(mat_path, batch_size=64, num_workers=4, seed=42):
    """
    Create train, validation, and test dataloaders for Radar dataset
    
    Args:
        mat_path: Path to the .mat file
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        seed: Random seed
    
    Returns:
        train_loader, val_loader, test_loader, num_classes
    """
    
    train_dataset = RadarDataset(mat_path, split='train', seed=seed)
    val_dataset = RadarDataset(mat_path, split='val', seed=seed)
    test_dataset = RadarDataset(mat_path, split='test', seed=seed)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                           num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, pin_memory=True)
    
    num_classes = train_dataset.num_classes
    
    return train_loader, val_loader, test_loader, num_classes
