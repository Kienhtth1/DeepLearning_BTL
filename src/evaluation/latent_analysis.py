"""[Phase 3 - TV1] Phân tích không gian ẩn của VAE / CVAE (phần mở rộng "nội suy trong không gian ẩn").

    python -m src.evaluation.latent_analysis --ckpt checkpoints/vae_best.pth
    python -m src.evaluation.latent_analysis --ckpt checkpoints/cvae_best.pth

Đầu ra trong outputs/latent/<vae|cvae>/:
- interpolation_lerp_vs_slerp.png : nội suy giữa các cặp ảnh cùng lớp và khác lớp, tuyến tính vs cầu
- traversal.png                   : thay đổi từng chiều latent "hoạt động" nhất, giữ các chiều khác cố định
- latent_pca.png, latent_tsne.png : phân bố mu của tập test (2D), tô màu theo lớp
- kl_per_dim.png                  : KL trung bình mỗi chiều -> số chiều thực sự được dùng (active units)
- class_grid.png, class_swap.png  : (chỉ CVAE) sinh theo lớp; cùng z đổi lớp
- latent_stats.json               : active units, KL mỗi chiều, chiều được chọn để traversal
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid

from src.data import denormalize, get_dataloader
from src.models.vae import VAE
from src.utils import ROOT_DIR, get_device, set_seed

# Cặp lớp mặc định cho Fashion-MNIST: (cùng lớp) và (khác lớp)
DEFAULT_PAIRS = [(0, 0), (7, 7), (0, 7), (1, 8), (5, 9), (2, 3)]


# --------------------------------------------------------------------------- #
# Mã hoá tập dữ liệu
# --------------------------------------------------------------------------- #
@torch.no_grad()
def encode_dataset(model: VAE, loader, device, max_n: int | None = 5000):
    """Trả về (mu, logvar, y) dạng tensor CPU cho tối đa max_n ảnh."""
    model.eval()
    mus, lvs, ys, n = [], [], [], 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        mu, lv = model.encode(x, y if model.conditional else None)
        mus.append(mu.cpu()); lvs.append(lv.cpu()); ys.append(y.cpu())
        n += x.size(0)
        if max_n and n >= max_n:
            break
    mu, lv, y = torch.cat(mus), torch.cat(lvs), torch.cat(ys)
    if max_n:
        mu, lv, y = mu[:max_n], lv[:max_n], y[:max_n]
    return mu, lv, y


def kl_per_dim(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || N(0,1)) trung bình trên tập dữ liệu, tách theo từng chiều -> (D,)."""
    return (0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar)).mean(0)


def active_units(mu: torch.Tensor, threshold: float = 0.01) -> int:
    """Số chiều có Var_x[E_q(z|x)[z]] > threshold (Burda et al., 2016)."""
    return int((mu.var(0) > threshold).sum().item())


# --------------------------------------------------------------------------- #
# Nội suy
# --------------------------------------------------------------------------- #
def slerp(z1: torch.Tensor, z2: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Nội suy cầu giữa 2 vector (D,) tại các giá trị t (S,) -> (S, D).

    Với prior Gaussian nhiều chiều, phần lớn khối xác suất nằm gần mặt cầu bán kính sqrt(D),
    nên slerp giữ chuẩn của z ổn định hơn lerp (lerp đi "xuyên tâm" qua vùng ít dữ liệu).
    """
    t = t[:, None]
    n1, n2 = z1.norm(), z2.norm()
    u1, u2 = z1 / n1, z2 / n2
    omega = torch.arccos((u1 * u2).sum().clamp(-1 + 1e-7, 1 - 1e-7))
    if omega.abs() < 1e-4:
        return (1 - t) * z1 + t * z2
    so = torch.sin(omega)
    direction = (torch.sin((1 - t) * omega) / so) * u1 + (torch.sin(t * omega) / so) * u2
    return direction * ((1 - t) * n1 + t * n2)   # nội suy luôn cả độ dài


def lerp(z1: torch.Tensor, z2: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    t = t[:, None]
    return (1 - t) * z1 + t * z2


@torch.no_grad()
def interpolate_latent(
    model: VAE, x1: torch.Tensor, x2: torch.Tensor, steps: int = 10, mode: str = "lerp",
    y: torch.Tensor | None = None,
) -> torch.Tensor:
    """Nội suy giữa 2 ảnh (C,H,W) -> (steps, C, H, W). CVAE: giữ cố định nhãn `y` (của ảnh đầu)."""
    model.eval()
    yy = None if y is None else y.view(1).expand(2)
    mu, _ = model.encode(torch.stack([x1, x2]), yy)
    t = torch.linspace(0, 1, steps, device=mu.device)
    z = (slerp if mode == "slerp" else lerp)(mu[0], mu[1], t)
    y_rep = None if y is None else y.view(1).expand(steps)
    return model.decode(z, y_rep).clamp(-1, 1)


def pick_examples(dataset, classes: Sequence[int], seed: int = 0) -> dict[int, list[torch.Tensor]]:
    """Lấy 2 ảnh cho mỗi lớp cần dùng (để cặp cùng lớp có 2 ảnh khác nhau)."""
    need = {c: 2 for c in set(classes)}
    out: dict[int, list[torch.Tensor]] = {c: [] for c in need}
    g = torch.Generator().manual_seed(seed)
    for i in torch.randperm(len(dataset), generator=g).tolist():
        x, y = dataset[i]
        y = int(y)
        if y in need and len(out[y]) < need[y]:
            out[y].append(x)
        if all(len(out[c]) >= need[c] for c in need):
            break
    return out


def interpolation_figure(
    model: VAE, dataset, device, pairs: Sequence[tuple[int, int]] = DEFAULT_PAIRS,
    class_names: Sequence[str] | None = None, steps: int = 10, save_path: Path | None = None,
):
    """Mỗi cặp lớp -> 2 hàng (lerp, slerp). Trả về figure matplotlib."""
    ex = pick_examples(dataset, [c for p in pairs for c in p])
    pairs = [(a, b) for a, b in pairs if len(ex.get(a, [])) >= 1 and len(ex.get(b, [])) >= (2 if a == b else 1)]
    rows, labels = [], []
    for a, b in pairs:
        x1 = ex[a][0].to(device)
        x2 = (ex[b][1] if a == b else ex[b][0]).to(device)
        y = torch.tensor(a, device=device) if model.conditional else None
        na = class_names[a] if class_names else str(a)
        nb = class_names[b] if class_names else str(b)
        for mode in ("lerp", "slerp"):
            rows.append(interpolate_latent(model, x1, x2, steps, mode, y).cpu())
            labels.append(f"{na} → {nb}  ({mode})")
    fig = _grid_with_row_labels(rows, labels, title="Nội suy trong không gian ẩn: tuyến tính (lerp) vs cầu (slerp)")
    _save(fig, save_path)
    return fig


# --------------------------------------------------------------------------- #
# Latent traversal
# --------------------------------------------------------------------------- #
@torch.no_grad()
def latent_traversal(
    model: VAE, x: torch.Tensor, dims: Sequence[int], span: float = 3.0, steps: int = 9,
    y: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Với mỗi chiều d: giữ mu(x), cho z_d chạy từ -span đến +span -> list (steps, C, H, W)."""
    model.eval()
    mu, _ = model.encode(x[None], None if y is None else y.view(1))
    vals = torch.linspace(-span, span, steps, device=mu.device)
    out = []
    for d in dims:
        z = mu.repeat(steps, 1)
        z[:, d] = vals
        y_rep = None if y is None else y.view(1).expand(steps)
        out.append(model.decode(z, y_rep).clamp(-1, 1).cpu())
    return out


# --------------------------------------------------------------------------- #
# CVAE
# --------------------------------------------------------------------------- #
@torch.no_grad()
def class_grid(model: VAE, n_per_class: int, device, seed: int = 0) -> torch.Tensor:
    """Hàng i = lớp i, mỗi hàng n_per_class ảnh với z ngẫu nhiên."""
    g = torch.Generator().manual_seed(seed)
    C = model.n_cond
    z = torch.randn(C * n_per_class, model.latent_dim, generator=g).to(device)
    y = torch.arange(C, device=device).repeat_interleave(n_per_class)
    return model.decode(z, y).clamp(-1, 1).cpu()


@torch.no_grad()
def class_swap(model: VAE, n_z: int, device, seed: int = 1) -> torch.Tensor:
    """Hàng = 1 z cố định, cột = lớp: z giữ "phong cách" (độ dày, độ sáng...), y quyết định loại đồ."""
    g = torch.Generator().manual_seed(seed)
    C = model.n_cond
    z = torch.randn(n_z, model.latent_dim, generator=g).to(device).repeat_interleave(C, 0)
    y = torch.arange(C, device=device).repeat(n_z)
    return model.decode(z, y).clamp(-1, 1).cpu()


# --------------------------------------------------------------------------- #
# Biểu đồ
# --------------------------------------------------------------------------- #
def plot_latent_2d(mu: torch.Tensor, y: torch.Tensor, class_names=None, method: str = "pca",
                   save_path: Path | None = None, seed: int = 42):
    X = mu.numpy()
    if method == "tsne":
        from sklearn.manifold import TSNE
        X2 = TSNE(n_components=2, init="pca", perplexity=min(30, max(2, len(X) // 4)), random_state=seed).fit_transform(X)
        title = "t-SNE của mu (tập test)"
    else:
        Xc = X - X.mean(0)
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        X2 = Xc @ Vt[:2].T
        ev = (S[:2] ** 2) / (S**2).sum()
        title = f"PCA của mu (tập test) - 2 thành phần giải thích {ev.sum():.0%} phương sai"
    fig, ax = plt.subplots(figsize=(8, 7))
    yv = y.numpy()
    cmap = plt.get_cmap("tab10")
    for c in np.unique(yv):
        m = yv == c
        ax.scatter(X2[m, 0], X2[m, 1], s=4, alpha=0.6, color=cmap(int(c) % 10),
                   label=class_names[c] if class_names else str(c))
    ax.legend(markerscale=4, fontsize=8, loc="best")
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_kl_per_dim(kl: torch.Tensor, threshold: float = 0.1, save_path: Path | None = None):
    k = kl.numpy()
    order = np.argsort(-k)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(range(len(k)), k[order], color=["#2563eb" if v > threshold else "#cbd5e1" for v in k[order]])
    ax.set_xlabel("Chiều latent (sắp xếp theo KL giảm dần)")
    ax.set_ylabel("KL trung bình (nats)")
    ax.set_title(f"KL theo từng chiều - {(k > threshold).sum()}/{len(k)} chiều có KL > {threshold}")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def _grid_with_row_labels(rows: list[torch.Tensor], labels: list[str], title: str = ""):
    n_rows, n_cols = len(rows), rows[0].size(0)
    fig, axes = plt.subplots(n_rows, 1, figsize=(n_cols * 0.9 + 2.5, n_rows * 0.95 + 0.6))
    axes = np.atleast_1d(axes)
    for ax, r, lab in zip(axes, rows, labels):
        g = make_grid(denormalize(r), nrow=n_cols, padding=1, pad_value=1).permute(1, 2, 0).numpy()
        ax.imshow(g.squeeze(), cmap="gray" if g.shape[-1] in (1, 3) and r.size(1) == 1 else None)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def _save(fig, path: Path | None):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Chạy toàn bộ
# --------------------------------------------------------------------------- #
def run_latent_analysis(
    ckpt_path: str | Path, out_dir: str | Path | None = None, device=None, max_n: int = 5000,
    n_traversal_dims: int = 8, tsne: bool = True, num_workers: int = 2, data_root: str | Path | None = None,
) -> dict:
    from src.training.train_vae import load_vae

    device = torch.device(device) if device is not None else get_device()
    model, ckpt = load_vae(ckpt_path, device)
    name = "cvae" if model.conditional else "vae"
    out = Path(out_dir) if out_dir else ROOT_DIR / "outputs" / "latent" / name
    out.mkdir(parents=True, exist_ok=True)
    set_seed(ckpt.get("seed", 42))

    d = dict(ckpt.get("data_config", {}))
    ds_name = d.pop("name", "fashion_mnist")
    kw = {k: d[k] for k in ("image_size", "custom_subdir", "label_attr") if d.get(k) is not None}
    if data_root:
        kw["data_root"] = data_root
    elif d.get("data_root"):
        kw["data_root"] = d["data_root"]
    loader, info = get_dataloader(ds_name, split="test", batch_size=256, num_workers=num_workers,
                                  shuffle=False, **kw)
    names = info.class_names

    # 1. Thống kê latent
    mu, lv, y = encode_dataset(model, loader, device, max_n=max_n)
    kl = kl_per_dim(mu, lv)
    au = active_units(mu)
    plot_kl_per_dim(kl, save_path=out / "kl_per_dim.png")
    top = torch.argsort(kl, descending=True)[:n_traversal_dims].tolist()

    # 2. Phân bố 2D
    plot_latent_2d(mu, y, names, "pca", out / "latent_pca.png")
    if tsne:
        idx = torch.randperm(len(mu), generator=torch.Generator().manual_seed(0))[:3000]
        plot_latent_2d(mu[idx], y[idx], names, "tsne", out / "latent_tsne.png")

    # 3. Nội suy
    num_classes = info.num_classes or 1
    pairs = [p for p in DEFAULT_PAIRS if max(p) < num_classes] or [(0, 0)]
    interpolation_figure(model, loader.dataset, device, pairs, names, save_path=out / "interpolation_lerp_vs_slerp.png")

    # 4. Traversal trên 1 ảnh test
    x0, y0 = loader.dataset[0]
    y0t = torch.tensor(int(y0), device=device) if model.conditional else None
    rows = latent_traversal(model, x0.to(device), top, y=y0t)
    fig = _grid_with_row_labels(rows, [f"z[{d}]  KL={kl[d]:.2f}" for d in top],
                                title="Latent traversal: z_d chạy từ -3 đến +3 (các chiều khác giữ nguyên)")
    _save(fig, out / "traversal.png")

    # 5. CVAE
    if model.conditional:
        g = class_grid(model, 10, device)
        fig = _grid_with_row_labels(list(g.split(10)), names or [str(i) for i in range(model.n_cond)],
                                    title="CVAE: mỗi hàng sinh theo 1 lớp")
        _save(fig, out / "class_grid.png")
        s = class_swap(model, 6, device)
        fig = _grid_with_row_labels(list(s.split(model.n_cond)), [f"z #{i + 1}" for i in range(6)],
                                    title="CVAE: cùng z (mỗi hàng), đổi lớp (mỗi cột) - " + ", ".join(names or []))
        _save(fig, out / "class_swap.png")

    stats = {
        "model": name,
        "checkpoint": str(ckpt_path),
        "n_images": int(len(mu)),
        "latent_dim": int(model.latent_dim),
        "active_units": au,                                   # Var(mu) > 0.01 (Burda et al.)
        "dims_kl_gt_0.1": int((kl > 0.1).sum()),              # số chiều thực sự mang thông tin
        "total_kl_mean": round(float(kl.sum()), 3),
        "kl_per_dim_top": {int(d): round(float(kl[d]), 4) for d in top},
        "mu_norm_mean": round(float(mu.norm(dim=1).mean()), 3),
        "sqrt_latent_dim": round(float(model.latent_dim**0.5), 3),
        "figures": sorted(p.name for p in out.glob("*.png")),
    }
    with open(out / "latent_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    print(f"[Latent] {name}: active units {au}/{model.latent_dim}, {int((kl > 0.1).sum())} chiều KL>0.1, tổng KL {stats['total_kl_mean']} -> {out}")
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description="Phân tích không gian ẩn VAE/CVAE")
    p.add_argument("--ckpt", default="checkpoints/vae_best.pth")
    p.add_argument("--out", default=None)
    p.add_argument("--max-n", type=int, default=5000)
    p.add_argument("--no-tsne", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    a = p.parse_args(argv)
    run_latent_analysis(a.ckpt, a.out, max_n=a.max_n, tsne=not a.no_tsne, num_workers=a.num_workers)


if __name__ == "__main__":
    main()
