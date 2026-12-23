"""Backbone models for RC3: DLinear / TCN / LSTM (lightweight, CPU or GPU).

All models take x of shape [B, L] (normalized load context) and output [B, H].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DLinear(nn.Module):
    """Trend-seasonal decomposition + two linear layers (L -> H)."""

    def __init__(self, L, H, kernel_size=25):
        super().__init__()
        assert kernel_size % 2 == 1
        self.L, self.H, self.k = L, H, kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1)
        self.linear_seasonal = nn.Linear(L, H)
        self.linear_trend = nn.Linear(L, H)

    def forward(self, x):
        pad = (self.k - 1) // 2
        xp = F.pad(x.unsqueeze(1), (pad, pad), mode="replicate")  # [B,1,L+2p]
        trend = self.avg(xp)                                       # [B,1,L]
        seasonal = x.unsqueeze(1) - trend
        out = self.linear_seasonal(seasonal.squeeze(1)) + self.linear_trend(trend.squeeze(1))
        return out


class _CausalConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = F.pad(x, (self.pad, 0))
        return self.drop(F.relu(self.conv(x)))


class TCN(nn.Module):
    """Dilated causal conv stack; last time step -> linear head."""

    def __init__(self, L, H, channels=64, kernel_size=3, dilations=(1, 2, 4, 8, 16), dropout=0.1):
        super().__init__()
        blocks = []
        in_ch = 1
        for d in dilations:
            blocks.append(_CausalConvBlock(in_ch, channels, kernel_size, d, dropout))
            in_ch = channels
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(channels, H)

    def forward(self, x):
        h = self.net(x.unsqueeze(1))  # [B,C,L]
        return self.head(h[:, :, -1])


class LSTM(nn.Module):
    """2-layer LSTM; last hidden state -> linear head."""

    def __init__(self, L, H, hidden=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, H)

    def forward(self, x):
        out, _ = self.lstm(x.unsqueeze(-1))  # [B,L,hidden]
        return self.head(out[:, -1])


def build_model(name, L, H, **kwargs):
    name = name.lower()
    if name == "dlinear":
        return DLinear(L, H, **kwargs)
    if name == "tcn":
        return TCN(L, H, **kwargs)
    if name == "lstm":
        return LSTM(L, H, **kwargs)
    raise ValueError(f"unknown backbone: {name}")


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
