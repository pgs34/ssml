import torch
import torch.nn as nn


class DeepONetWrapper(nn.Module):
    def __init__(self, deeponet: nn.Module, resolution: int) -> None:
        super().__init__()
        self.model = deeponet
        self.N = resolution

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, n_points = x.shape
        u_branch = x.squeeze(1)
        coord = torch.linspace(0, 1, n_points, device=x.device).view(1, n_points, 1)
        coord = coord.repeat(batch_size, 1, 1)

        return self.model((u_branch, coord))


class DeepONetDarcyWrapper(nn.Module):
    def __init__(self, deeponet: nn.Module, height: int, width: int) -> None:
        super().__init__()
        self.model = deeponet
        self.H = height
        self.W = width

        x = torch.linspace(0, 1, width)
        y = torch.linspace(0, 1, height)
        grid = torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1)
        self.register_buffer("coords", grid.reshape(-1, 2))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        batch_size = a.size(0)
        branch = a.view(batch_size, -1)
        trunk = self.coords.unsqueeze(0).repeat(batch_size, 1, 1)
        out = self.model((branch, trunk))
        return out.view(batch_size, 1, self.H, self.W)
