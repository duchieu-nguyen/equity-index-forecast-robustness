"""
Standardized PyTorch neural architectures matching manuscript specifications:
- LSTMRegressor
- VanillaTransformerRegressor (encoder-only adaptation with learned positional embeddings)
- TCNRegressor (dilated causal convolutions with BatchNorm, GELU, elementwise dropout, residual skip)
- TSMixerRegressor (two-layer time-mixing MLP + feature-mixing MLP + temporal mean pool + scalar head)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class LSTMRegressor(nn.Module):
    """
    LSTM regressor matching the manuscript architecture.
    Note on dropout: PyTorch nn.LSTM inter-layer dropout only applies when num_layers > 1.
    The post-LSTM dropout layer self.dropout applies to the final hidden state for all num_layers >= 1.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.lstm = nn.LSTM(
            input_size=int(input_size),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.fc = nn.Linear(int(hidden_size), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out).squeeze(-1)


class VanillaTransformerRegressor(nn.Module):
    """Encoder-only Transformer with learned positional embeddings and last-step linear head."""

    def __init__(
        self,
        input_size: int,
        lookback: int = 20,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if int(d_model) % int(nhead) != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        self.input_proj = nn.Linear(int(input_size), int(d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, int(lookback), int(d_model)) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=int(num_encoder_layers))
        self.fc = nn.Linear(int(d_model), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x) + self.pos_emb
        out = self.transformer(h)
        return self.fc(out[:, -1, :]).squeeze(-1)


class _Chomp1d(nn.Module):
    """Strictly causal right-trimming layer."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class _TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = (int(kernel_size) - 1) * int(dilation)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=padding, dilation=dilation),
            _Chomp1d(padding),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding, dilation=dilation),
            _Chomp1d(padding),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.final_act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.final_act(out + res)


def compute_tcn_receptive_field(num_levels: int, kernel_size: int) -> int:
    """
    Exact receptive field for a TCN with 2 causal Conv1d layers per level and dilation 2^i:
        RF = 1 + 2 * (kernel_size - 1) * (2^num_levels - 1)
    """
    return int(1 + 2 * (int(kernel_size) - 1) * ((2 ** int(num_levels)) - 1))


class TCNRegressor(nn.Module):
    """Causal dilated TCN regressor matching the manuscript architecture."""

    def __init__(
        self,
        input_size: int,
        channels: int = 64,
        num_levels: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers = []
        for i in range(int(num_levels)):
            in_ch = int(input_size) if i == 0 else int(channels)
            layers.append(
                _TemporalBlock(
                    in_channels=in_ch,
                    out_channels=int(channels),
                    kernel_size=int(kernel_size),
                    dilation=2**i,
                    dropout=float(dropout),
                )
            )
        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(int(channels), 1)
        self.receptive_field = compute_tcn_receptive_field(num_levels, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)  # (B, F, L)
        out = self.network(x_t)
        return self.fc(out[:, :, -1]).squeeze(-1)


class _TSMixerBlock(nn.Module):
    def __init__(self, lookback: int, num_features: int, feedforward_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(int(num_features))
        self.time_mlp = nn.Sequential(
            nn.Linear(int(lookback), int(lookback)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(lookback), int(lookback)),
        )
        self.norm2 = nn.LayerNorm(int(num_features))
        self.feature_mlp = nn.Sequential(
            nn.Linear(int(num_features), int(feedforward_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(feedforward_dim), int(num_features)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        h = self.norm1(x).transpose(1, 2)
        h = self.time_mlp(h).transpose(1, 2)
        x = res + h

        res = x
        h = self.feature_mlp(self.norm2(x))
        return res + h


class TSMixerRegressor(nn.Module):
    """All-MLP time- and feature-mixing regressor matching the manuscript variant."""

    def __init__(
        self,
        input_size: int,
        lookback: int = 20,
        num_mixing_blocks: int = 3,
        feedforward_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _TSMixerBlock(
                    lookback=int(lookback),
                    num_features=int(input_size),
                    feedforward_dim=int(feedforward_dim),
                    dropout=float(dropout),
                )
                for _ in range(int(num_mixing_blocks))
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(int(input_size)),
            nn.Linear(int(input_size), 32),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        pooled = x.mean(dim=1)
        return self.head(pooled).squeeze(-1)


def build_neural_model(model_name: str, input_size: int, params: dict[str, Any]) -> nn.Module:
    """Instantiate one of the 4 standardized neural models from a config dict."""
    if model_name == "LSTM":
        return LSTMRegressor(
            input_size=input_size,
            hidden_size=int(params["hidden_size"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
        )
    if model_name == "Transformer":
        return VanillaTransformerRegressor(
            input_size=input_size,
            lookback=int(params["lookback"]),
            d_model=int(params["d_model"]),
            nhead=int(params["nhead"]),
            num_encoder_layers=int(params["num_encoder_layers"]),
            dim_feedforward=int(params["dim_feedforward"]),
            dropout=float(params["dropout"]),
        )
    if model_name == "TCN":
        return TCNRegressor(
            input_size=input_size,
            channels=int(params["channels"]),
            num_levels=int(params["num_levels"]),
            kernel_size=int(params["kernel_size"]),
            dropout=float(params["dropout"]),
        )
    if model_name == "TSMixer":
        return TSMixerRegressor(
            input_size=input_size,
            lookback=int(params["lookback"]),
            num_mixing_blocks=int(params["num_mixing_blocks"]),
            feedforward_dim=int(params["feedforward_dim"]),
            dropout=float(params["dropout"]),
        )
    raise ValueError(f"Unknown neural model: {model_name}")


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))

