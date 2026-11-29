"""Kinetics-400 VideoMamba-Tiny EF regressor and mergeable projection adapters."""
import hashlib
import math
import os
import tempfile
import urllib.request
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

FILENAME = "videomamba_t16_k400_f32_res224.pth"
URL = "https://huggingface.co/OpenGVLab/VideoMamba/resolve/main/" + FILENAME
DIGEST = "75497b63bfe10850fc2fd879256a2cf4a794c9527ffa472d7b93a3eb85468116"
PLACEMENTS = ("proposed", "content", "gate", "output", "reversed")


def official_weights(path=None):
    path = Path(path) if path else Path(__file__).parent / "weights" / FILENAME
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            tmp = Path(temp.name)
        try:
            urllib.request.urlretrieve(URL, tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != DIGEST:
                raise ValueError("Downloaded checkpoint checksum mismatch")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the official 32-frame VideoMamba-Tiny K400 weights")
    return torch.load(path, weights_only=True, map_location="cpu")


def scan_cpu(x, dt, a, b, c, skip, gate):
    # Reference recurrence, with length last. Kept for CPU verification.
    state = x.new_zeros(x.size(0), x.size(1), a.size(1))
    outputs = []
    for t in range(x.size(-1)):
        step = dt[:, :, t, None]
        state = torch.exp(step * a) * state + step * b[:, None, :, t] * x[:, :, t, None]
        outputs.append((state * c[:, None, :, t]).sum(-1))
    return (torch.stack(outputs, -1) + skip[:, None] * x) * F.silu(gate)


class Mixer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inner = dim * 2
        self.dt_rank = math.ceil(dim / 16)
        self.in_proj = nn.Linear(dim, inner * 2, bias=False)
        self.out_proj = nn.Linear(inner, dim, bias=False)
        for suffix in ("", "_b"):
            setattr(self, "conv1d" + suffix, nn.Conv1d(inner, inner, 4, padding=3, groups=inner))
            setattr(self, "x_proj" + suffix, nn.Linear(inner, self.dt_rank + 32, bias=False))
            setattr(self, "dt_proj" + suffix, nn.Linear(self.dt_rank, inner))
            log_a = nn.Parameter(torch.arange(1, 17).float().log().repeat(inner, 1))
            setattr(self, "A" + suffix + "_log", log_a)
            setattr(self, "D" + suffix, nn.Parameter(torch.ones(inner)))

    def direction(self, xz, suffix):
        x, gate = xz.chunk(2, dim=1)
        x = F.silu(getattr(self, "conv1d" + suffix)(x)[..., :x.size(-1)])
        params = getattr(self, "x_proj" + suffix)(x.transpose(1, 2))
        dt, b, c = params.split((self.dt_rank, 16, 16), dim=-1)
        dt = F.softplus(getattr(self, "dt_proj" + suffix)(dt)).transpose(1, 2)
        a = -getattr(self, "A" + suffix + "_log").float().exp()
        skip = getattr(self, "D" + suffix)
        b, c = b.transpose(1, 2).contiguous(), c.transpose(1, 2).contiguous()
        if x.is_cuda:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
            return selective_scan_fn(x.contiguous(), dt.contiguous(), a, b, c, skip, z=gate.contiguous())
        return scan_cpu(x, dt, a, b, c, skip, gate)

    def forward(self, tokens):
        xz = self.in_proj(tokens).transpose(1, 2)
        y = self.direction(xz, "") + self.direction(xz.flip([-1]), "_b").flip([-1])
        return self.out_proj(y.transpose(1, 2))


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=1e-5)
        self.mixer = Mixer(dim)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class VideoMambaEF(nn.Module):
    def __init__(self, dim=192, depth=24, frames=32, size=112):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(3, dim, (1, 16, 16), stride=(1, 16, 16))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + (size // 16) ** 2, dim))
        self.temporal_pos_embedding = nn.Parameter(torch.zeros(1, frames, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.layers = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm_f = nn.RMSNorm(dim, eps=1e-5)
        self.head = nn.Linear(dim, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.constant_(self.head.bias, 55.)

    def forward(self, video):
        x = self.patch_embed.proj(video).flatten(3).permute(0, 2, 3, 1)
        x = x + self.pos_embed[:, None, 1:] + self.temporal_pos_embedding[:, :, None]
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(len(x), -1, -1)
        x = torch.cat([cls, x.flatten(1, 2)], dim=1)
        for layer in self.layers:
            x = layer(x)
        return self.head(self.norm_f(x[:, 0])).flatten()


def pretrained_model(weights=None):
    model = VideoMambaEF()
    state = official_weights(weights)
    # Preserve class-token position and resize the patch grid to native echo resolution.
    pos = state["pos_embed"]
    grid = pos[:, 1:].transpose(1, 2).reshape(1, 192, 14, 14)
    grid = F.interpolate(grid, size=(7, 7), mode="bicubic", align_corners=False)
    state["pos_embed"] = torch.cat([pos[:, :1], grid.flatten(2).transpose(1, 2)], 1)
    state["head.weight"] = model.head.weight.detach()
    state["head.bias"] = model.head.bias.detach()
    model.load_state_dict(state, strict=True)
    return model


class LowRankRows(nn.Module):
    def __init__(self, linear, first, count, rank):
        super().__init__()
        if not 1 <= rank <= min(linear.in_features, count):
            raise ValueError("Invalid adapter rank")
        self.first = first
        self.last_pad = linear.out_features - first - count
        self.A = nn.Parameter(torch.empty(rank, linear.in_features))
        self.B = nn.Parameter(torch.zeros(count, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, weight):
        # alpha = rank. Only the selected output rows receive a delta.
        return weight + F.pad(self.B @ self.A, (0, 0, self.first, self.last_pad))


def adapt(model, method, placement="proposed", rank=4):
    if method == "full":
        return
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    if method == "head":
        return
    if method != "lora" or placement not in PLACEMENTS:
        raise ValueError("Unknown method or placement")
    for i, layer in enumerate(model.layers):
        part = placement
        if part in ("proposed", "reversed"):
            early = i < len(model.layers) // 2
            part = "content" if early == (placement == "proposed") else "gate"
        linear = layer.mixer.out_proj if part == "output" else layer.mixer.in_proj
        count = linear.out_features if part == "output" else linear.out_features // 2
        start = count if part == "gate" else 0
        parametrize.register_parametrization(linear, "weight", LowRankRows(linear, start, count, rank))


@torch.no_grad()
def merge(model):
    for module in list(model.modules()):
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
