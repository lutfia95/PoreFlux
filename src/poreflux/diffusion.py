"""Masked conditional 1D U-Net and variance-preserving diffusion."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 5, padding=2)
        self.out = nn.Conv1d(width, width, 5, padding=2)
        self.time = nn.Linear(width, width)

    def forward(self, x, time, mask):
        h = self.conv(x * mask) + self.time(time)[:, :, None]
        return (x + self.out(F.silu(h) * mask)) * mask


class Denoiser(nn.Module):
    def __init__(self, k, width, embedding=128, depth=1, bottleneck_blocks=3):
        super().__init__()
        self.embedding = nn.Embedding(4**k + 2, embedding, padding_idx=0)
        self.context = nn.Conv1d(embedding, embedding, 3, padding=1)
        self.input = nn.Conv1d(embedding + 5, width, 3, padding=1)
        self.register_buffer(
            "frequencies", torch.exp(torch.linspace(0, -math.log(10000), width // 2))
        )
        widths = [width * 2**level for level in range(depth + 1)]
        self.times = nn.ModuleList(nn.Linear(width, channels) for channels in widths)
        self.encoders = nn.ModuleList(Block(channels) for channels in widths[:-1])
        self.down = nn.ModuleList(
            nn.Conv1d(a, b, 4, stride=2, padding=1) for a, b in zip(widths, widths[1:])
        )
        self.middle = nn.ModuleList(Block(widths[-1]) for _ in range(bottleneck_blocks))
        self.up = nn.ModuleList(
            nn.Conv1d(a + b, a, 3, padding=1) for a, b in zip(widths, widths[1:])
        )
        self.decoders = nn.ModuleList(Block(channels) for channels in widths[:-1])
        self.output = nn.Conv1d(width, 1, 1)

    def forward(self, x, t, codes, features, mask):
        theta = t[:, None] * self.frequencies
        time = torch.cat((theta.sin(), theta.cos()), dim=1)
        mask = mask[:, None]
        embedding = self.embedding(codes).transpose(1, 2) * mask
        context = F.silu(self.context(embedding)) * mask
        data = torch.cat([x[:, None], context, features], dim=1) * mask
        h = self.input(data) * mask
        skips = []
        for i, encoder in enumerate(self.encoders):
            h = encoder(h, self.times[i](time), mask)
            skips.append((h, mask))
            right = h.shape[-1] % 2
            mask = F.max_pool1d(F.pad(mask.float(), (0, right)), 2)
            h = self.down[i](F.pad(h, (0, right))) * mask
        bottom_time = self.times[-1](time)
        for block in self.middle:
            h = block(h, bottom_time, mask)
        for i in reversed(range(len(skips))):
            skip, mask = skips[i]
            h = h.repeat_interleave(2, dim=-1)[..., : skip.shape[-1]] * mask
            h = self.up[i](torch.cat((h, skip), dim=1)) * mask
            h = self.decoders[i](h, self.times[i](time), mask)
        return self.output(h).squeeze(1) * mask[:, 0]


class Schedule:
    def __init__(self, steps, kind, device):
        if steps < 2:
            raise ValueError("diffusion requires at least two steps")
        if kind == "cosine":
            curve = (
                torch.cos(
                    (torch.arange(steps + 1, dtype=torch.float64) / steps + 0.008)
                    / 1.008
                    * math.pi
                    / 2
                )
                ** 2
            )
            beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        elif kind == "linear":
            beta = torch.linspace(0.0001, 0.02, steps, dtype=torch.float64)
        else:
            raise ValueError("unknown noise schedule")
        self.alpha_bar = (1 - beta).cumprod(0).to(device=device, dtype=torch.float32)

    def add_noise(self, x, t, noise):
        a = self.alpha_bar[t, None]
        return a.sqrt() * x + (1 - a).sqrt() * noise

    @torch.inference_mode()
    def sample(
        self, net, codes, features, mask, steps, generator, sampler="ddim", prefix=None
    ):
        """A list of generators gives each right-padded row its own noise stream."""
        n = len(self.alpha_bar)
        if (
            not 1 <= steps <= n
            or sampler not in ("ddim", "ddpm")
            or (sampler == "ddpm" and steps != n)
        ):
            raise ValueError(
                "DDPM requires every timestep and DDIM requires 1..T steps"
            )

        if isinstance(generator, torch.Generator):

            def normal():
                return torch.randn(
                    codes.shape, device=codes.device, generator=generator
                )

        else:
            # Draw only the unpadded length so a row's noise ignores its batch.
            lengths = mask.sum(1).tolist()

            def normal():
                noise = torch.zeros(codes.shape, device=codes.device)
                for row, (g, n) in enumerate(zip(generator, lengths)):
                    noise[row, :n] = torch.randn(n, device=codes.device, generator=g)
                return noise

        x = normal() * mask
        times = torch.linspace(n - 1, 0, steps).round().long().tolist()
        prefix_noise = normal()[:, : prefix.shape[1]] if prefix is not None else None
        for i, t in enumerate(times):
            a = self.alpha_bar[t]
            if prefix is not None:
                x[:, : prefix.shape[1]] = (
                    a.sqrt() * prefix + (1 - a).sqrt() * prefix_noise
                )
            eps = net(
                x, torch.full((len(x),), t, device=x.device), codes, features, mask
            )
            clean = (x - (1 - a).sqrt() * eps) / a.sqrt()
            if i + 1 == len(times):
                if prefix is not None:
                    clean[:, : prefix.shape[1]] = prefix
                return clean * mask
            b = self.alpha_bar[times[i + 1]]
            variance = (1 - b) / (1 - a) * (1 - a / b) if sampler == "ddpm" else 0
            x = b.sqrt() * clean + (1 - b - variance).clamp_min(0).sqrt() * eps
            if sampler == "ddpm":
                x = x + variance.sqrt() * normal()
            x = x * mask
