import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1d(nn.Module):
    def __init__(self, channels, kernel_size=5, dropout=0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + x)
        return self.dropout(out)


class RealCNN1DRadioML(nn.Module):
    def __init__(self, num_classes=11, channels=64, dropout=0.25):
        super().__init__()
        self.conv_in = nn.Conv1d(2, channels, kernel_size=7, padding=3, bias=False)
        self.bn_in = nn.BatchNorm1d(channels)
        self.block1 = ResidualBlock1d(channels, kernel_size=7, dropout=dropout * 0.5)
        self.block2 = ResidualBlock1d(channels, kernel_size=5, dropout=dropout * 0.5)
        self.down1 = nn.Conv1d(channels, channels * 2, kernel_size=5, stride=2, padding=2, bias=False)
        self.bn_down1 = nn.BatchNorm1d(channels * 2)
        self.block3 = ResidualBlock1d(channels * 2, kernel_size=5, dropout=dropout)
        self.down2 = nn.Conv1d(channels * 2, channels * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn_down2 = nn.BatchNorm1d(channels * 2)
        self.block4 = ResidualBlock1d(channels * 2, kernel_size=3, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(channels * 4, num_classes)

    def _to_iq_channels(self, x):
        if torch.is_complex(x):
            return torch.stack([x.real, x.imag], dim=1)
        if x.dim() == 2:
            return torch.stack([x, torch.zeros_like(x)], dim=1)
        if x.dim() == 3 and x.shape[1] == 2:
            return x
        if x.dim() == 3 and x.shape[-1] == 2:
            return x.permute(0, 2, 1).contiguous()
        raise ValueError(f"Unsupported RadioML input shape for RealCNN1DRadioML: {tuple(x.shape)}")

    def forward(self, x, is_feat=False, preact=False, return_features=False):
        x = self._to_iq_channels(x)
        x = F.relu(self.bn_in(self.conv_in(x)))
        f1 = x
        x = self.block1(x)
        x = self.block2(x)
        f2 = x
        x = F.relu(self.bn_down1(self.down1(x)))
        x = self.block3(x)
        f3 = x
        x = F.relu(self.bn_down2(self.down2(x)))
        x = self.block4(x)
        f4 = x

        avg_pool = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        max_pool = F.adaptive_max_pool1d(x, 1).squeeze(-1)
        features = torch.cat([avg_pool, max_pool], dim=1)
        logits = self.fc(self.dropout(features))

        if is_feat:
            return [f1, f2, f3, f4], logits
        if return_features:
            return logits, features
        return logits


def ResNet20Real(num_classes=11):
    return RealCNN1DRadioML(num_classes=num_classes)


def CombinedModel(num_classes=11):
    return RealCNN1DRadioML(num_classes=num_classes)
