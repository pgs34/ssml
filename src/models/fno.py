import torch
import torch.fft as fft
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes: int) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes = modes
        self.scale = 1 / (in_ch * out_ch)
        self.weight = nn.Parameter(self.scale * torch.randn(in_ch, out_ch, modes, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ft = fft.rfft(x)
        out_ft = torch.zeros(
            x.size(0),
            self.out_ch,
            x_ft.size(-1),
            device=x.device,
            dtype=torch.cfloat,
        )
        w = torch.view_as_complex(self.weight)
        out_ft[:, :, : self.modes] = torch.einsum(
            "bix,iox->box",
            x_ft[:, :, : self.modes],
            w,
        )
        return fft.irfft(out_ft, n=x.size(-1))


class SpectralConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes: int) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes = modes
        self.scale = 1 / (in_ch * out_ch)
        self.weight = nn.Parameter(
            self.scale * torch.randn(in_ch, out_ch, modes, modes, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = x.shape
        x_ft = fft.rfft2(x)
        out_ft = torch.zeros(
            batch_size,
            self.out_ch,
            height,
            width // 2 + 1,
            device=x.device,
            dtype=torch.cfloat,
        )
        w = torch.view_as_complex(self.weight)
        out_ft[:, :, : self.modes, : self.modes] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, : self.modes, : self.modes],
            w,
        )
        return fft.irfft2(out_ft, s=(height, width))


class FNOBlock2D(nn.Module):
    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.norm = nn.InstanceNorm2d(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spectral(x) + self.pointwise(x)
        y = self.norm(y)
        return F.gelu(y)


class FNO1D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        width: int = 64,
        modes: int = 16,
    ) -> None:
        super().__init__()
        self.fc0 = nn.Conv1d(in_ch, width, 1)
        self.conv1 = SpectralConv1d(width, width, modes)
        self.conv2 = SpectralConv1d(width, width, modes)
        self.w1 = nn.Conv1d(width, width, 1)
        self.w2 = nn.Conv1d(width, width, 1)
        self.fc1 = nn.Conv1d(width, 128, 1)
        self.fc2 = nn.Conv1d(128, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc0(x)
        x = self.conv1(x) + self.w1(x)
        x = F.gelu(x)
        x = self.conv2(x) + self.w2(x)
        x = F.gelu(x)
        return self.fc2(F.gelu(self.fc1(x)))


class FNO2D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        width: int = 96,
        modes: int = 12,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.width = width
        self.fc0 = nn.Conv2d(in_ch + 2, width, 1)
        self.blocks = nn.ModuleList([FNOBlock2D(width, modes) for _ in range(depth)])
        self.fc1 = nn.Conv2d(width, 128, 1)
        self.fc2 = nn.Conv2d(128, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = x.shape
        xs = torch.linspace(0, 1, width, device=x.device)
        ys = torch.linspace(0, 1, height, device=x.device)
        grid = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=0)
        grid = grid.unsqueeze(0).repeat(batch_size, 1, 1, 1)

        x = torch.cat([x, grid], dim=1)
        x = self.fc0(x)

        for block in self.blocks:
            x = block(x)

        x = F.gelu(self.fc1(x))
        return self.fc2(x)
