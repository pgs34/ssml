from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

TSModelType = Literal["PatchTST", "TimesNet", "NLinear", "TSMixer"]


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.affine_weight = nn.Parameter(torch.ones(1, num_features, 1))
        self.affine_bias = nn.Parameter(torch.zeros(1, num_features, 1))

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        if mode == "norm":
            self.mean = x.mean(dim=-1, keepdim=True)
            self.stdev = torch.sqrt(torch.var(x, dim=-1, keepdim=True, unbiased=False) + self.eps)
            return (x - self.mean) / (self.stdev + self.eps) * self.affine_weight + self.affine_bias
        return (x - self.affine_bias) / (self.affine_weight + self.eps) * self.stdev + self.mean


class MLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TimesNet(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        d_model: int = 64,
        n_kernels: int = 3,
        top_k: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.revin = RevIN(n_vars)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.top_k = top_k
        self.embed = nn.Linear(1, d_model)
        self.conv_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
                )
                for _ in range(n_kernels)
            ]
        )
        self.head = nn.Linear(d_model * seq_len, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, seq_len = x.shape
        x = self.revin(x, "norm")
        xr = x.reshape(batch_size * channels, seq_len, 1)
        z = self.embed(xr).permute(0, 2, 1)

        freq = torch.fft.rfft(z, dim=-1)
        amp = freq.abs().mean(dim=1)
        _, topk_idx = torch.topk(amp, self.top_k, dim=-1)

        out = torch.zeros_like(z)
        for i, conv in enumerate(self.conv_blocks):
            period = (topk_idx[:, i % self.top_k] % (seq_len // 2) + 2).clamp(2, seq_len)
            p = period[0].item()
            length = ((seq_len + p - 1) // p) * p
            zp = F.pad(z, (0, length - seq_len))
            zp = zp.reshape(batch_size * channels, z.size(1), length // p, p)
            zp = conv(zp)
            zp = zp.reshape(batch_size * channels, z.size(1), length)[:, :, :seq_len]
            out = out + zp

        out = self.dropout(out.reshape(batch_size * channels, -1))
        out = self.head(out).reshape(batch_size, channels, self.pred_len)
        return self.revin(out, "denorm")


class NLinear(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, n_vars: int) -> None:
        super().__init__()
        self.revin = RevIN(n_vars)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.proj = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.revin(x, "norm")
        last = x[:, :, -1:]
        x_shift = x - last
        out = self.proj(x_shift) + self.proj(last.expand(-1, -1, self.seq_len))
        return self.revin(out, "denorm")


class MixerBlock(nn.Module):
    def __init__(self, n_vars: int, seq_len: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.time_mixing = nn.Sequential(
            nn.Linear(seq_len, seq_len),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(seq_len)
        self.channel_mixing = nn.Sequential(
            nn.Linear(n_vars, n_vars),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(n_vars)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.time_mixing(x) + residual
        x = self.norm1(x)

        residual = x
        x = x.transpose(1, 2)
        x = self.channel_mixing(x) + residual.transpose(1, 2)
        return self.norm2(x).transpose(1, 2)


class TSMixer(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.revin = RevIN(n_vars)
        self.mixer_blocks = nn.ModuleList(
            [MixerBlock(n_vars, seq_len, dropout) for _ in range(n_layers)]
        )
        self.head = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.revin(x, "norm")
        for block in self.mixer_blocks:
            x = block(x)
        out = self.head(x)
        return self.revin(out, "denorm")


class PatchTST(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.revin = RevIN(n_vars)
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (seq_len - patch_len) // stride + 1
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            d_ff,
            dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = MLP(self.n_patches * d_model, pred_len, hidden_dim=d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.revin(x, "norm")
        batch_size, channels, _ = x.shape
        x_patch = x.unfold(-1, self.patch_len, self.stride)
        x_patch = x_patch.reshape(batch_size * channels, self.n_patches, self.patch_len)
        z = self.patch_embed(x_patch) + self.pos_embed
        z = self.dropout(z)
        z = self.encoder(z)
        z = z.reshape(batch_size * channels, -1)
        out = self.head(z).reshape(batch_size, channels, -1)
        return self.revin(out, "denorm")


def build_ts_model(
    model_type: TSModelType,
    n_vars: int,
    seq_len: int,
    pred_len: int,
) -> nn.Module:
    if model_type == "PatchTST":
        return PatchTST(
            seq_len=seq_len,
            pred_len=pred_len,
            n_vars=n_vars,
            patch_len=16,
            stride=8,
            d_model=128,
            n_heads=8,
            n_layers=3,
        )
    if model_type == "TimesNet":
        return TimesNet(seq_len=seq_len, pred_len=pred_len, n_vars=n_vars)
    if model_type == "NLinear":
        return NLinear(seq_len=seq_len, pred_len=pred_len, n_vars=n_vars)
    if model_type == "TSMixer":
        return TSMixer(seq_len=seq_len, pred_len=pred_len, n_vars=n_vars)

    raise ValueError(f"Unknown model: {model_type}")
