"""
LoRa RF fingerprinting dataset reader for OSU/NetSTAR-style raw I/Q files.

Expected layout:
    root/
      Device1/
        IQ_1.dat
        IQ_2.dat
      Device2/
        IQ_1.dat
        IQ_2.dat
      ...

Each .dat file is assumed to contain float32 interleaved I/Q samples:
    I0, Q0, I1, Q1, ...

The dataset lazily reads fixed-length complex windows with numpy memmap, so no
large intermediate pickle file is required.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class LoRaRFFIDataset(Dataset):
    """
    LoRa RF fingerprinting dataset.

    Labels are device identities. By default, training/validation windows are
    drawn from all files except the last file of each device, while the last
    file is reserved for testing. This gives a simple capture-level split and
    reduces leakage compared with fully random windows.
    """

    def __init__(
        self,
        data_path,
        split="train",
        sample_length=1024,
        stride=1024,
        val_fraction=0.2,
        max_samples_per_file=2000,
        normalize=False,
        seed=42,
    ):
        self.data_path = Path(data_path)
        self.split = "valid" if split == "val" else split
        self.sample_length = int(sample_length)
        self.stride = int(stride)
        self.val_fraction = float(val_fraction)
        self.max_samples_per_file = int(max_samples_per_file) if max_samples_per_file else 0
        self.normalize = normalize
        self.seed = int(seed)

        if self.sample_length <= 0 or self.stride <= 0:
            raise ValueError("sample_length and stride must be positive")
        if self.split not in {"train", "valid", "test"}:
            raise ValueError(f"Unknown split: {split}")

        self._memmaps = {}
        self._build_index()

    def _resolve_root(self):
        if not self.data_path.exists():
            raise FileNotFoundError(f"LoRa RFFI path does not exist: {self.data_path}")

        candidates = [self.data_path]
        raw_path = self.data_path / "raw"
        if raw_path.exists():
            candidates.insert(0, raw_path)

        for candidate in candidates:
            device_dirs = sorted([p for p in candidate.iterdir() if p.is_dir() and p.name.lower().startswith("device")])
            if device_dirs:
                return candidate, device_dirs

        raise ValueError(f"No Device* directories found under {self.data_path}")

    def _file_complex_samples(self, path):
        size = path.stat().st_size
        if size % 8 != 0:
            raise ValueError(f"{path} is not aligned as float32 interleaved I/Q")
        return size // 8

    def _window_starts(self, complex_samples):
        if complex_samples < self.sample_length:
            return np.array([], dtype=np.int64)
        starts = np.arange(0, complex_samples - self.sample_length + 1, self.stride, dtype=np.int64)
        if self.max_samples_per_file and len(starts) > self.max_samples_per_file:
            # Deterministic uniform subsampling keeps each file balanced without
            # loading the raw signal.
            indices = np.linspace(0, len(starts) - 1, self.max_samples_per_file, dtype=np.int64)
            starts = starts[indices]
        return starts

    def _build_index(self):
        root, device_dirs = self._resolve_root()
        self.root = root
        self.device_names = [p.name for p in device_dirs]
        self.device_to_label = {name: idx for idx, name in enumerate(self.device_names)}
        self.num_classes = len(self.device_names)

        samples = []
        per_class_counts = {}

        for device_dir in device_dirs:
            label = self.device_to_label[device_dir.name]
            dat_files = sorted(device_dir.glob("*.dat"))
            if not dat_files:
                raise ValueError(f"No .dat files found in {device_dir}")

            if len(dat_files) == 1:
                train_files = dat_files
                test_files = dat_files
            else:
                train_files = dat_files[:-1]
                test_files = dat_files[-1:]

            selected_files = test_files if self.split == "test" else train_files

            for file_path in selected_files:
                starts = self._window_starts(self._file_complex_samples(file_path))
                if self.split in {"train", "valid"}:
                    split_at = int(len(starts) * (1.0 - self.val_fraction))
                    starts = starts[:split_at] if self.split == "train" else starts[split_at:]

                for start in starts:
                    samples.append({"path": str(file_path), "start": int(start), "label": int(label)})
                    per_class_counts[label] = per_class_counts.get(label, 0) + 1

        if not samples:
            raise ValueError(f"No samples produced for split={self.split} from {self.data_path}")

        self.samples = samples
        self.per_class_counts = per_class_counts

        print(f"Loading LoRa RFFI dataset: {self.data_path}")
        print(f"   root: {self.root}")
        print(f"   split: {self.split}")
        print(f"   devices: {self.device_names}")
        print(f"   classes: {self.num_classes}")
        print(f"   sample_length: {self.sample_length}, stride: {self.stride}")
        print(f"   samples: {len(self.samples):,}")
        print(f"   class distribution: {self.per_class_counts}")

    def __len__(self):
        return len(self.samples)

    def _get_memmap(self, path):
        if path not in self._memmaps:
            self._memmaps[path] = np.memmap(path, dtype=np.float32, mode="r")
        return self._memmaps[path]

    def __getitem__(self, idx):
        sample = self.samples[idx]
        path = sample["path"]
        start = sample["start"]
        label = sample["label"]
        raw = self._get_memmap(path)
        offset = start * 2
        chunk = np.asarray(raw[offset : offset + self.sample_length * 2], dtype=np.float32)
        iq = chunk.reshape(self.sample_length, 2)
        signal = iq[:, 0] + 1j * iq[:, 1]

        if self.normalize:
            power = np.mean(np.abs(signal) ** 2)
            signal = signal / np.sqrt(power + 1e-8)

        return torch.from_numpy(signal.astype(np.complex64)), torch.tensor(label, dtype=torch.long)


def get_lora_rffi_dataloaders(data_path, batch_size=64, num_workers=0, **kwargs):
    from torch.utils.data import DataLoader

    train_dataset = LoRaRFFIDataset(data_path, split="train", **kwargs)
    val_dataset = LoRaRFFIDataset(data_path, split="valid", **kwargs)
    test_dataset = LoRaRFFIDataset(data_path, split="test", **kwargs)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, drop_last=False, **loader_kwargs)
    return train_loader, val_loader, test_loader, train_dataset.num_classes
