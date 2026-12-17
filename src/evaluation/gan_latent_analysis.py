"""Phân tích không gian ẩn cho cả DCGAN và cDCGAN trên Fashion-MNIST.

    python -m src.evaluation.gan_latent_analysis --ckpt checkpoints/dcgan_best.pth
    python -m src.evaluation.gan_latent_analysis --ckpt checkpoints/cdcgan_best.pth
    python -m src.evaluation.gan_latent_analysis --ckpt checkpoints/cdcgan_best.pth --class-id 7 --n 16
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import torch
from torchvision.utils import save_image

from main import _load_model_from_checkpoint
from src.data import PRESETS, denormalize
from src.evaluation.latent_analysis import _grid_with_row_labels, _save, lerp, slerp
from src.utils import ROOT_DIR, get_device, load_config, set_seed

CLASS_NAMES = PRESETS["fashion_mnist"].class_names
DEFAULT_CKPT = ROOT_DIR / "checkpoints" / "cdcgan_best.pth"
DEFAULT_OUT = ROOT_DIR / "outputs" / "latent" / "cdcgan"


def load_cdcgan(ckpt: Path, cfg: dict, device: torch.device):
    if not ckpt.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint cDCGAN tại {ckpt}")
    model = _load_model_from_checkpoint("cdcgan", ckpt, cfg, device)
    if (model.channels, model.image_size, model.num_classes) != (1, 32, len(CLASS_NAMES)):
        raise ValueError("Cần checkpoint cDCGAN Fashion-MNIST 1×32×32, 10 lớp.")
    return model.eval()


def _infer_model_name(model_name: str | None, ckpt: Path | None) -> str:
    if model_name:
        return model_name.lower()
    if ckpt is not None:
        stem = Path(ckpt).stem.lower()
        if "cdcgan" in stem:
            return "cdcgan"
        if "dcgan" in stem:
            return "dcgan"
    return "cdcgan"


@torch.inference_mode()
def run(
    ckpt: Path | None = None,
    out: Path | None = None,
    class_id: int | None = None,
    n: int = 16,
    model_name: str | None = None,
) -> dict | None:
    name = _infer_model_name(model_name, ckpt)
    if name not in ("dcgan", "cdcgan"):
        raise ValueError(f"Chỉ hỗ trợ dcgan hoặc cdcgan, nhận được: {name}")
    is_cond = name == "cdcgan"

    ckpt = Path(ckpt) if ckpt is not None else ROOT_DIR / "checkpoints" / f"{name}_best.pth"
    cfg = load_config(ROOT_DIR / "configs" / f"{name}.yaml")
    device = get_device()

    if is_cond:
        model = load_cdcgan(ckpt, cfg, device)
    else:
        if not ckpt.is_file():
            raise FileNotFoundError(f"Thiếu checkpoint DCGAN tại {ckpt}")
        model = _load_model_from_checkpoint("dcgan", ckpt, cfg, device).eval()

    set_seed(cfg.get("seed", 42))
    out = Path(out) if out is not None else ROOT_DIR / "outputs" / "latent" / name
    out.mkdir(parents=True, exist_ok=True)

    if class_id is not None:
        if not is_cond:
            raise ValueError("--class-id chỉ áp dụng cho cdcgan.")
        if class_id not in range(len(CLASS_NAMES)) or n < 1:
            raise ValueError("Cần class_id từ 0 đến 9 và n > 0.")
        images = model.sample(n=n, y=torch.tensor([class_id]), device=device)
        cls_slug = CLASS_NAMES[class_id].replace("/", "_").replace(" ", "_")
        path = out / f"class_{class_id}_{cls_slug}.png"
        save_image(denormalize(images.cpu()), path, nrow=math.ceil(math.sqrt(n)))
        print(f"[{name.upper()}] Đã lưu {n} ảnh vào {path}")
        return None

    def generate(z: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        imgs = model.generator(z, y) if is_cond else model.generator(z)
        return imgs.clamp(-1, 1).cpu()

    def save_rows(filename: str, imgs: torch.Tensor, row_names: list[str], title: str) -> None:
        rows = list(imgs.chunk(len(row_names)))
        _save(_grid_with_row_labels(rows, row_names, title=title), out / filename)

    steps = 10
    t = torch.linspace(0, 1, steps, device=device)
    labels = torch.arange(len(CLASS_NAMES), device=device)

    if is_cond:
        # Lưới sinh theo từng lớp
        z = torch.randn(len(labels) * steps, model.latent_dim, device=device)
        save_rows(
            "class_grid.png",
            generate(z, labels.repeat_interleave(steps)),
            CLASS_NAMES,
            "cDCGAN: mỗi hàng sinh theo 1 lớp",
        )

        # Cùng một vector z trên cả hàng, đổi nhãn theo cột
        z = torch.randn(6, model.latent_dim, device=device)
        save_rows(
            "class_swap.png",
            generate(z.repeat_interleave(len(labels), dim=0), labels.repeat(6)),
            [f"z #{i + 1}" for i in range(6)],
            "cDCGAN: cùng z (mỗi hàng), đổi lớp (mỗi cột) - " + ", ".join(CLASS_NAMES),
        )

        # So sánh Lerp vs Slerp trên cùng cặp (z1, z2)
        cmp_classes = [0, 5, 7, 9]
        cmp_ep = torch.randn(len(cmp_classes), 2, model.latent_dim, device=device)
        z_cmp, y_cmp, cmp_names = [], [], []
        for cls_id, (z1, z2) in zip(cmp_classes, cmp_ep):
            z_cmp.extend([lerp(z1, z2, t), slerp(z1, z2, t)])
            y_cmp.extend([labels[cls_id].repeat(steps)] * 2)
            cmp_names.extend([f"{CLASS_NAMES[cls_id]} (lerp)", f"{CLASS_NAMES[cls_id]} (slerp)"])
        save_rows(
            "interpolation_lerp_vs_slerp.png",
            generate(torch.cat(z_cmp), torch.cat(y_cmp)),
            cmp_names,
            "cDCGAN: nội suy tuyến tính (lerp) vs cầu (slerp)",
        )

        # Giữ cố định z, nội suy tuyến tính giữa 2 embedding nhãn lớp
        class_pairs = [(0, 2), (0, 4), (2, 4), (5, 7), (7, 9), (3, 4), (6, 0), (1, 3)]
        z_pair = torch.randn(len(class_pairs), model.latent_dim, device=device)
        y1 = torch.tensor([a for a, _ in class_pairs], device=device)
        y2 = torch.tensor([b for _, b in class_pairs], device=device)
        pair_imgs = model.interpolate_class(z_pair, y1, y2, steps=steps).cpu()
        save_rows(
            "class_interpolation.png",
            pair_imgs,
            [f"{CLASS_NAMES[a]} -> {CLASS_NAMES[b]}" for a, b in class_pairs],
            "cDCGAN: cố định z, nội suy tuyến tính giữa 2 embedding nhãn",
        )
    else:
        # So sánh Lerp vs Slerp trên 4 cặp (z1, z2) cho DCGAN
        n_pairs = 4
        endpoints = torch.randn(n_pairs, 2, model.latent_dim, device=device)
        z_cmp, cmp_names = [], []
        for i, (z1, z2) in enumerate(endpoints, start=1):
            z_cmp.extend([lerp(z1, z2, t), slerp(z1, z2, t)])
            cmp_names.extend([f"Pair #{i} (lerp)", f"Pair #{i} (slerp)"])
        save_rows(
            "interpolation_lerp_vs_slerp.png",
            generate(torch.cat(z_cmp)),
            cmp_names,
            "DCGAN: nội suy tuyến tính (lerp) vs cầu (slerp)",
        )

    # Latent traversal dùng chung cho cả DCGAN và cDCGAN: top 8 chiều nhạy nhất, 9 bước [-3, 3]
    trav_steps = 9
    trav_class = 7  # Sneaker (chỉ dùng cho cDCGAN)
    z0 = torch.randn(1, model.latent_dim, device=device)
    eye = torch.eye(model.latent_dim, device=device)
    y_probe = torch.full((model.latent_dim,), trav_class, device=device, dtype=torch.long) if is_cond else None
    sensitivity = (generate(z0 + 3.0 * eye, y_probe) - generate(z0 - 3.0 * eye, y_probe)).abs().mean(dim=(1, 2, 3))
    top_dims = torch.topk(sensitivity, k=min(8, model.latent_dim)).indices.tolist()

    sweep = torch.linspace(-3.0, 3.0, trav_steps, device=device)
    z_trav = z0.repeat(len(top_dims) * trav_steps, 1)
    for row_idx, dim in enumerate(top_dims):
        z_trav[row_idx * trav_steps : (row_idx + 1) * trav_steps, dim] = sweep
    y_trav = torch.full((len(top_dims) * trav_steps,), trav_class, device=device, dtype=torch.long) if is_cond else None
    trav_title = f"{name.upper()}: traversal top 8 chiều nhạy nhất trong [-3, 3]"
    if is_cond:
        trav_title += f" (nhãn {CLASS_NAMES[trav_class]})"
    save_rows(
        "traversal.png",
        generate(z_trav, y_trav),
        [f"z[{d}]  Δ={sensitivity[d]:.3f}" for d in top_dims],
        trav_title,
    )

    stats = {
        "model": name,
        "checkpoint": str(ckpt),
        "latent_dim": int(model.latent_dim),
        "top_sensitive_dims": {int(d): round(float(sensitivity[d]), 4) for d in top_dims},
        "figures": sorted(p.name for p in out.glob("*.png")),
    }
    with open(out / "latent_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(f"[{name.upper()}] Đã lưu {len(stats['figures'])} ảnh + latent_stats.json vào {out}")
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phân tích không gian ẩn DCGAN / cDCGAN")
    parser.add_argument("--model", choices=["dcgan", "cdcgan"], default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--class-id", type=int, choices=range(len(CLASS_NAMES)))
    parser.add_argument("--n", type=int, default=16, help="Số ảnh khi chọn --class-id")
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n phải lớn hơn 0")
    run(args.ckpt, args.out, args.class_id, args.n, args.model)


if __name__ == "__main__":
    main()