import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super().__init__()
        self.real = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.imag = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x):
        xr, xi = x.real, x.imag
        yr = self.real(xr) - self.imag(xi)
        yi = self.real(xi) + self.imag(xr)
        return torch.complex(yr, yi)


class ComplexBatchNorm1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.real = nn.BatchNorm1d(channels)
        self.imag = nn.BatchNorm1d(channels)

    def forward(self, x):
        return torch.complex(self.real(x.real), self.imag(x.imag))


class ComplexResidualBlock1d(nn.Module):
    def __init__(self, channels, kernel_size=5, dropout=0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = ComplexConv1d(channels, channels, kernel_size, padding=padding)
        self.bn1 = ComplexBatchNorm1d(channels)
        self.conv2 = ComplexConv1d(channels, channels, kernel_size, padding=padding)
        self.bn2 = ComplexBatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.conv1(x)
        out = torch.complex(F.relu(out.real), F.relu(out.imag))
        out = self.bn1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + x
        out = torch.complex(F.relu(out.real), F.relu(out.imag))
        out = torch.complex(self.dropout(out.real), self.dropout(out.imag))
        return out


class ComplexCNN1DRadioML(nn.Module):
    def __init__(self, num_classes=11, channels=96, dropout=0.25):
        super().__init__()
        self.stem = nn.Sequential()
        self.conv_in = ComplexConv1d(1, channels, kernel_size=7, padding=3)
        self.bn_in = ComplexBatchNorm1d(channels)
        self.block1 = ComplexResidualBlock1d(channels, kernel_size=7, dropout=dropout * 0.5)
        self.block2 = ComplexResidualBlock1d(channels, kernel_size=5, dropout=dropout * 0.5)
        self.down1 = ComplexConv1d(channels, channels * 2, kernel_size=5, stride=2, padding=2)
        self.bn_down1 = ComplexBatchNorm1d(channels * 2)
        self.block3 = ComplexResidualBlock1d(channels * 2, kernel_size=5, dropout=dropout)
        self.down2 = ComplexConv1d(channels * 2, channels * 2, kernel_size=3, stride=2, padding=1)
        self.bn_down2 = ComplexBatchNorm1d(channels * 2)
        self.block4 = ComplexResidualBlock1d(channels * 2, kernel_size=3, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(channels * 6, num_classes)

    def forward(self, x, is_feat=False, preact=False, return_features=False):
        x = x.unsqueeze(1)
        x = self.conv_in(x)
        x = torch.complex(F.relu(x.real), F.relu(x.imag))
        x = self.bn_in(x)
        f1 = x
        x = self.block1(x)
        x = self.block2(x)
        f2 = x
        x = self.down1(x)
        x = torch.complex(F.relu(x.real), F.relu(x.imag))
        x = self.bn_down1(x)
        x = self.block3(x)
        f3 = x
        x = self.down2(x)
        x = torch.complex(F.relu(x.real), F.relu(x.imag))
        x = self.bn_down2(x)
        x = self.block4(x)
        f4 = x

        real_pool = F.adaptive_avg_pool1d(x.real, 1).squeeze(-1)
        imag_pool = F.adaptive_avg_pool1d(x.imag, 1).squeeze(-1)
        mag_pool = F.adaptive_avg_pool1d(torch.abs(x), 1).squeeze(-1)
        features = torch.cat([real_pool, imag_pool, mag_pool], dim=1)
        features = torch.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4)
        logits = self.fc(self.dropout(features))

        if is_feat:
            return [torch.abs(f1), torch.abs(f2), torch.abs(f3), torch.abs(f4)], logits
        if return_features:
            return logits, features
        return logits


def CombinedModel(num_classes=11):
    return ComplexCNN1DRadioML(num_classes=num_classes)
