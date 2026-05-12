import torch
import torch.nn as nn
import torch.nn.functional as F


def _lora_features(x):
    if torch.is_complex(x):
        real = x.real
        imag = x.imag
    elif x.dim() == 3 and x.shape[1] == 2:
        real = x[:, 0]
        imag = x[:, 1]
    elif x.dim() == 3 and x.shape[-1] == 2:
        real = x[..., 0]
        imag = x[..., 1]
    elif x.dim() == 2:
        real = x
        imag = torch.zeros_like(x)
    else:
        raise ValueError(f"Unsupported LoRa RFFI input shape: {tuple(x.shape)}")

    magnitude = torch.sqrt(real.square() + imag.square() + 1e-8)
    if torch.is_complex(x):
        phase_step = torch.angle(x[:, 1:] * torch.conj(x[:, :-1]))
    else:
        z = torch.complex(real, imag)
        phase_step = torch.angle(z[:, 1:] * torch.conj(z[:, :-1]))
    phase_step = F.pad(phase_step, (1, 0))
    return torch.stack([real, imag, magnitude, phase_step], dim=1).float()


class ResidualBlock1d(nn.Module):
    def __init__(self, channels, kernel_size=7, dilation=1, dropout=0.1):
        super().__init__()
        padding = (kernel_size // 2) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + x, inplace=True)
        return self.dropout(out)


class LoRaRFFICloudCNN(nn.Module):
    """Stronger real-valued 1D CNN for LoRa RF fingerprinting teacher inference."""

    def __init__(self, num_classes=5, base_channels=96, dropout=0.25):
        super().__init__()
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv1d(4, base_channels, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.block1 = ResidualBlock1d(base_channels, kernel_size=9, dilation=1, dropout=dropout * 0.5)
        self.block2 = ResidualBlock1d(base_channels, kernel_size=7, dilation=2, dropout=dropout * 0.5)
        self.down1 = nn.Sequential(
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.block3 = ResidualBlock1d(base_channels * 2, kernel_size=7, dilation=1, dropout=dropout)
        self.block4 = ResidualBlock1d(base_channels * 2, kernel_size=5, dilation=2, dropout=dropout)
        self.down2 = nn.Sequential(
            nn.Conv1d(base_channels * 2, base_channels * 3, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(base_channels * 3),
            nn.ReLU(inplace=True),
        )
        self.block5 = ResidualBlock1d(base_channels * 3, kernel_size=5, dilation=1, dropout=dropout)
        self.block6 = ResidualBlock1d(base_channels * 3, kernel_size=3, dilation=2, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(base_channels * 6, base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(base_channels * 2, num_classes),
        )
        self.fc = self.classifier[-1]

    def forward(self, x, is_feat=False, return_features=False):
        x = _lora_features(x)
        x = self.stem(x)
        f1 = x
        x = self.block1(x)
        x = self.block2(x)
        f2 = x
        x = self.down1(x)
        x = self.block3(x)
        x = self.block4(x)
        f3 = x
        x = self.down2(x)
        x = self.block5(x)
        x = self.block6(x)
        f4 = x

        avg_pool = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        max_pool = F.adaptive_max_pool1d(x, 1).squeeze(-1)
        features = torch.cat([avg_pool, max_pool], dim=1)
        logits = self.classifier(features)

        if is_feat:
            return [f1, f2, f3, f4], logits
        if return_features:
            return logits, features
        return logits


class LoRaRFFITinyCNN(nn.Module):
    """Tiny edge model for resource-constrained LoRa RF fingerprinting inference."""

    def __init__(self, num_classes=5, base_channels=16, dropout=0.15):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Conv1d(4, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels * 2, base_channels * 2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fc = nn.Linear(base_channels * 4, num_classes)

    def forward(self, x, is_feat=False, return_features=False):
        x = _lora_features(x)
        feature_map = self.net(x)
        avg_pool = F.adaptive_avg_pool1d(feature_map, 1).squeeze(-1)
        max_pool = F.adaptive_max_pool1d(feature_map, 1).squeeze(-1)
        features = torch.cat([avg_pool, max_pool], dim=1)
        logits = self.fc(features)

        if is_feat:
            return [feature_map], logits
        if return_features:
            return logits, features
        return logits


def CombinedModel(num_classes=5):
    return LoRaRFFICloudCNN(num_classes=num_classes)


def TinyModel(num_classes=5):
    return LoRaRFFITinyCNN(num_classes=num_classes)
