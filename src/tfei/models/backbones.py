"""Candidate backbones for 4 s, 18-channel, 128 Hz windows (input [B, 18, 512]).

Every model is split into `embed(x) -> [B, d]` and a single linear `head` (d -> 1 logit),
so that the last-layer Laplace / Fisher used by QTLA (docs/02) always refers to `head`.
"""
from __future__ import annotations

import torch
from torch import nn

C, T = 18, 512


class Backbone(nn.Module):
    dim: int

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x)).squeeze(-1)


class EEGNet(Backbone):
    """EEGNet-style compact CNN (Lawhern et al., 2018): temporal conv -> depthwise spatial
    conv -> separable conv. F1=8, D=2, F2=16, kernel 64 (0.5 s at 128 Hz)."""

    def __init__(self, F1=8, D=2, F2=16, k=64, p=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(p),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(p),
        )
        with torch.no_grad():
            self.dim = self.net(torch.zeros(1, 1, C, T)).numel()
        self.head = nn.Linear(self.dim, 1)

    def embed(self, x):
        return self.net(x.unsqueeze(1)).flatten(1)


def _conv_block(cin, cout, k=7, pool=2, p=0.1):
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm1d(cout),
                         nn.ReLU(inplace=True), nn.MaxPool1d(pool), nn.Dropout(p))


class CNN1D(Backbone):
    """Plain 1D CNN over time with channels as input features; 4 blocks, global average pool."""

    def __init__(self, widths=(32, 64, 64, 128)):
        super().__init__()
        ch = (C,) + tuple(widths)
        self.net = nn.Sequential(*[_conv_block(a, b) for a, b in zip(ch[:-1], ch[1:])])
        self.dim = widths[-1]
        self.head = nn.Linear(self.dim, 1)

    def embed(self, x):
        return self.net(x).mean(-1)


class CNNBiLSTM(Backbone):
    """3 conv blocks (512 -> 64 steps) followed by a bidirectional LSTM, mean over time."""

    def __init__(self, widths=(32, 64, 64), hidden=32):
        super().__init__()
        ch = (C,) + tuple(widths)
        self.cnn = nn.Sequential(*[_conv_block(a, b) for a, b in zip(ch[:-1], ch[1:])])
        self.lstm = nn.LSTM(widths[-1], hidden, batch_first=True, bidirectional=True)
        self.dim = 2 * hidden
        self.head = nn.Linear(self.dim, 1)

    def embed(self, x):
        h, _ = self.lstm(self.cnn(x).transpose(1, 2))
        return h.mean(1)


class _TCNBlock(nn.Module):
    def __init__(self, ch, k, dil, p=0.1):
        super().__init__()
        pad = (k - 1) * dil // 2
        self.f = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dil, bias=False), nn.BatchNorm1d(ch), nn.ReLU(inplace=True),
            nn.Dropout(p),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dil, bias=False), nn.BatchNorm1d(ch))

    def forward(self, x):
        return torch.relu(x + self.f(x))


class TCN(Backbone):
    """Small non-causal TCN: strided stem (512 -> 128) then residual dilated blocks
    (dilations 1..32, receptive field covers the whole window), global average pool."""

    def __init__(self, ch=48, k=3, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(C, ch, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(ch),
                                  nn.ReLU(inplace=True), nn.MaxPool1d(2))
        self.blocks = nn.Sequential(*[_TCNBlock(ch, k, d) for d in dilations])
        self.dim = ch
        self.head = nn.Linear(self.dim, 1)

    def embed(self, x):
        return self.blocks(self.stem(x)).mean(-1)


BACKBONES = {"eegnet": EEGNet, "cnn1d": CNN1D, "cnn_bilstm": CNNBiLSTM, "tcn": TCN}


def build(name: str) -> Backbone:
    return BACKBONES[name]()


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
