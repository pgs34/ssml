import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class GNOT1D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        width: int = 64,
        latent_dim: int = 64,
        n_latents: int = 64,
        depth: int = 4,
        heads: int = 4,
    ) -> None:
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, n_latents, latent_dim))
        self.in_proj = nn.Linear(in_channels + 1, width)
        self.latent_proj = nn.Linear(latent_dim, width)
        self.enc_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.latent_blocks = nn.ModuleList(
            [TransformerBlock(width, heads) for _ in range(depth)]
        )
        self.dec_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.out_proj = nn.Linear(width, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, n_points = x.shape
        x = x.permute(0, 2, 1)
        grid = torch.linspace(0, 1, n_points, device=x.device)
        grid = grid.view(1, n_points, 1).repeat(batch_size, 1, 1)

        x = self.in_proj(torch.cat([x, grid], dim=-1))
        latents = self.latents.repeat(batch_size, 1, 1)
        latents = self.latent_proj(latents)

        enc, _ = self.enc_attn(latents, x, x)
        latents = latents + enc

        for block in self.latent_blocks:
            latents = block(latents)

        dec, _ = self.dec_attn(x, latents, latents)
        x = x + dec

        out = self.out_proj(x)
        return out.permute(0, 2, 1)


class GNOT2D(nn.Module):
    """
    GNOT 2D (Darcy)
    Input : (B, 1, H, W)
    Output: (B, 1, H, W)
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        width: int = 64,
        latent_dim: int = 64,
        n_latents: int = 64,
        depth: int = 4,
        heads: int = 4,
    ) -> None:
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, n_latents, latent_dim))
        self.in_proj = nn.Linear(in_channels + 2, width)
        self.latent_proj = nn.Linear(latent_dim, width)
        self.enc_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.latent_blocks = nn.ModuleList(
            [TransformerBlock(width, heads) for _ in range(depth)]
        )
        self.dec_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.out_proj = nn.Linear(width, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = x.shape
        n_points = height * width
        x = x.view(batch_size, 1, n_points).permute(0, 2, 1)

        xs = torch.linspace(0, 1, width, device=x.device)
        ys = torch.linspace(0, 1, height, device=x.device)
        grid = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1)
        grid = grid.reshape(1, n_points, 2).repeat(batch_size, 1, 1)

        x = self.in_proj(torch.cat([x, grid], dim=-1))
        latents = self.latents.repeat(batch_size, 1, 1)
        latents = self.latent_proj(latents)

        enc, _ = self.enc_attn(latents, x, x)
        latents = latents + enc

        for block in self.latent_blocks:
            latents = block(latents)

        dec, _ = self.dec_attn(x, latents, latents)
        x = x + dec

        out = self.out_proj(x)
        return out.permute(0, 2, 1).view(batch_size, 1, height, width)
