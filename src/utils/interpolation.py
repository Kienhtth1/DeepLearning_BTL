"""Nội suy các cặp vector ẩn và xuất ảnh động."""
from __future__ import annotations

from pathlib import Path

import torch


def _align(z1: torch.Tensor, z2: torch.Tensor, t: float | torch.Tensor):
    t = torch.as_tensor(t, dtype=z1.dtype, device=z1.device)
    if t.ndim == 0:
        return z1, z2, t
    return z1.unsqueeze(-2), z2.unsqueeze(-2), t.reshape(-1, 1)


def lerp(z1: torch.Tensor, z2: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
    return torch.lerp(*_align(z1, z2, t))


def slerp(z1: torch.Tensor, z2: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
    """Nội suy cầu theo hướng, nội suy tuyến tính theo độ dài."""
    a, b, alpha = _align(z1, z2, t)
    n1, n2 = a.norm(dim=-1, keepdim=True), b.norm(dim=-1, keepdim=True)
    u, v = a / n1.clamp_min(1e-7), b / n2.clamp_min(1e-7)
    cosine = (u * v).sum(dim=-1, keepdim=True).clamp(-1, 1)
    fallback = (cosine.abs() >= 1 - 1e-6) | (n1 < 1e-7) | (n2 < 1e-7)
    angle = cosine.masked_fill(fallback, 0).acos()
    direction = (((1 - alpha) * angle).sin() * u + (alpha * angle).sin() * v) / angle.sin()
    curve = direction * torch.lerp(n1, n2, alpha)
    return torch.where(fallback | (alpha == 0) | (alpha == 1), lerp(z1, z2, t), curve)


def interpolate_vectors(z1: torch.Tensor, z2: torch.Tensor, steps: int, method: str) -> torch.Tensor:
    """Mỗi cặp vector tạo một hàng liên tiếp gồm steps mẫu."""
    if steps < 2:
        raise ValueError("Nội suy cần ít nhất 2 bước.")
    if method not in ("lerp", "slerp"):
        raise ValueError("method phải là 'lerp' hoặc 'slerp'.")
    z1, z2 = torch.atleast_2d(z1).flatten(1), torch.atleast_2d(z2).flatten(1)
    t = torch.linspace(0, 1, steps, device=z1.device, dtype=z1.dtype)
    interpolate = slerp if method == "slerp" else lerp
    return interpolate(z1, z2, t).flatten(0, 1)


def save_interpolation_gif(images: torch.Tensor, path: Path, size: int = 256) -> None:
    from PIL import Image
    from torchvision.transforms.functional import to_pil_image

    pixels = ((images.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    frames = [to_pil_image(x).resize((size, size), Image.Resampling.BICUBIC) for x in pixels]
    frames[0].save(path, save_all=True, append_images=frames[1:] + frames[-2:0:-1],
                   duration=70, loop=0)
