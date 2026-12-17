"""Đo độ khớp nhãn trên Fashion-MNIST với cùng một ResNet-18 cho ảnh thật, cDCGAN và CVAE.

    python -m src.evaluation.eval_conditional_resnet
    python -m src.evaluation.eval_conditional_resnet --n-per-class 500 --epochs 40 --retrain-clf

Accuracy tính theo phần trăm. Ma trận trong JSON lưu số ảnh, hàng là nhãn
thật hoặc nhãn yêu cầu, cột là dự đoán. Heatmap chuẩn hóa từng hàng.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.data import get_dataloader_from_config
from src.evaluation.gan_latent_analysis import CLASS_NAMES, DEFAULT_CKPT, load_cdcgan
from src.evaluation.latent_analysis import _save
from src.training.train_vae import load_vae
from src.utils import ROOT_DIR, get_device, load_config, set_seed

N_CLASSES = len(CLASS_NAMES)
SERIES = {
    "real_test": ("Mốc ảnh thật (Real Test)", "#334155"),
    "cdcgan": ("cDCGAN", "#dc2626"),
    "cvae": ("CVAE", "#2563eb"),
}


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class FashionClassifier(nn.Module):
    """ResNet-18 tinh chỉnh cho ảnh xám 32×32 đã chuẩn hóa về [-1, 1]."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(64, 64, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=2, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, N_CLASSES),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, blocks: int, stride: int):
        layers = [BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.head(x)


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Tăng cường dữ liệu trên GPU cho ảnh xám [-1, 1]: Flip, RandomCrop, Cutout."""
    b, _, h, w = x.shape
    device = x.device

    # 1. Lật ngang ngẫu nhiên (p = 0.5)
    flip = torch.rand(b, 1, 1, 1, device=device) < 0.5
    x = torch.where(flip, x.flip(-1), x)

    # 2. Đệm viền đen (-1.0) và cắt ngẫu nhiên (±3 pixel)
    pad = 3
    padded = F.pad(x, (pad, pad, pad, pad), mode="constant", value=-1.0)
    y_off = torch.randint(0, 2 * pad + 1, (b, 1, 1), device=device)
    x_off = torch.randint(0, 2 * pad + 1, (b, 1, 1), device=device)
    rows = torch.arange(h, device=device).view(1, h, 1) + y_off
    cols = torch.arange(w, device=device).view(1, 1, w) + x_off
    batch_idx = torch.arange(b, device=device).view(b, 1, 1)
    x = padded.permute(0, 2, 3, 1)[batch_idx, rows, cols].permute(0, 3, 1, 2)

    # 3. Cutout / Random Erasing (p = 0.5, mảng che 6..12 px màu nền -1.0)
    do_erase = torch.rand(b, 1, 1, device=device) < 0.5
    eh = torch.randint(6, 13, (b, 1, 1), device=device)
    ew = torch.randint(6, 13, (b, 1, 1), device=device)
    cy = torch.randint(0, h, (b, 1, 1), device=device)
    cx = torch.randint(0, w, (b, 1, 1), device=device)
    y1 = (cy - eh // 2).clamp(min=0)
    y2 = (y1 + eh).clamp(max=h)
    x1 = (cx - ew // 2).clamp(min=0)
    x2 = (x1 + ew).clamp(max=w)
    grid_y = torch.arange(h, device=device).view(1, h, 1)
    grid_x = torch.arange(w, device=device).view(1, 1, w)
    mask = do_erase & (grid_y >= y1) & (grid_y < y2) & (grid_x >= x1) & (grid_x < x2)
    return x.masked_fill(mask.unsqueeze(1), -1.0)


def get_classifier(cfg, path: Path, device, epochs: int, retrain: bool):
    classifier = FashionClassifier().to(device)
    if path.is_file() and not retrain:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        classifier.load_state_dict(checkpoint["model_state_dict"])
        print(f"[ResNet-18] Đã nạp {path}")
        return classifier.eval()

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    loader, _ = get_dataloader_from_config(cfg, split="train")
    optimizer = torch.optim.SGD(
        classifier.parameters(),
        lr=0.1,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )
    warmup_epochs = min(3, epochs // 5)
    if warmup_epochs > 0:
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs - warmup_epochs
                ),
            ],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    classifier.train()
    for epoch in range(1, epochs + 1):
        correct = torch.zeros((), dtype=torch.long, device=device)
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            images = augment_batch(images)
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            correct += (logits.detach().argmax(1) == labels).sum()
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[ResNet-18] Epoch {epoch:02d}/{epochs} | Train {100 * correct.item() / len(loader.dataset):.2f}% | LR {lr_now:.5f}",
            flush=True,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": classifier.state_dict(),
            "class_names": CLASS_NAMES,
            "epochs": epochs,
            "seed": cfg["seed"],
        },
        path,
    )
    print(f"[ResNet-18] Đã lưu {path}")
    return classifier.eval()


def generated_batches(model, n_per_class, batch_size, device):
    labels = torch.arange(N_CLASSES, device=device).repeat_interleave(n_per_class)
    for y in labels.split(batch_size):
        yield model.sample(n=len(y), y=y, device=device), y


@torch.inference_mode()
def score(classifier, batches, device) -> dict:
    counts = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long)
    for images, labels in batches:
        images = images.to(device)
        # Test-Time Augmentation (trung bình logits ảnh gốc + ảnh lật ngang)
        logits = 0.5 * (classifier(images) + classifier(images.flip(-1)))
        predictions = logits.argmax(1).cpu()
        indices = labels.cpu() * N_CLASSES + predictions
        counts += torch.bincount(indices, minlength=N_CLASSES**2).reshape_as(counts)
    support = counts.sum(1)
    if (support == 0).any():
        raise ValueError("Thiếu ảnh đánh giá cho ít nhất một lớp Fashion-MNIST.")
    return {
        "overall_acc": 100 * counts.diag().sum().item() / counts.sum().item(),
        "per_class_acc": (100 * counts.diag().double() / support).tolist(),
        "confusion_matrix": counts.tolist(),
        "class_names": CLASS_NAMES,
        "n_per_class": support[0].item() if support.unique().numel() == 1 else support.tolist(),
    }


def markdown(results: dict) -> str:
    lines = ["# Class Consistency trên Fashion-MNIST", "",
             "| Lớp | Mốc ảnh thật (Real Test) | cDCGAN | CVAE |", "|---|---:|---:|---:|"]
    for i, name in enumerate(["**Tổng thể**", *CLASS_NAMES]):
        values = []
        for key in SERIES:
            if key not in results:
                values.append("—")
                continue
            row = results[key]
            acc = row["overall_acc"] if i == 0 else row["per_class_acc"][i - 1]
            values.append(f"{acc:.2f}%")
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    lines += ["", f"Cùng một ResNet-18 (kèm TTA lật ngang) chấm toàn bộ tập test thật (mốc tham chiếu) và {results['n_per_class']} ảnh sinh mỗi lớp cho mỗi mô hình."]
    if "cvae" not in results:
        lines.append("Chưa có checkpoint CVAE nên bỏ qua mô hình này.")
    return "\n".join(lines) + "\n"


def plot_accuracy(results: dict, path: Path):
    model_keys = [k for k in SERIES if k != "real_test" and k in results]
    if not model_keys:
        raise ValueError("Cần ít nhất một mô hình sinh để vẽ biểu đồ.")

    x = np.arange(N_CLASSES)
    width = min(0.36, 0.72 / len(model_keys))
    fig, ax = plt.subplots(figsize=(12.5, 5.4))

    for i, key in enumerate(model_keys):
        name, color = SERIES[key]
        overall = results[key]["overall_acc"]
        offset = (i - (len(model_keys) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            results[key]["per_class_acc"],
            width=width,
            color=color,
            label=f"{name} (TB: {overall:.1f}%)",
            zorder=2,
        )
        texts = ax.bar_label(bars, fmt="%.1f", fontsize=8.5, padding=3)
        for txt in texts:
            txt.set_zorder(6)
            txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])

    tick_labels = list(CLASS_NAMES)
    handles, labels = ax.get_legend_handles_labels()

    if "real_test" in results:
        real_acc = results["real_test"]["per_class_acc"]
        real_overall = results["real_test"]["overall_acc"]
        ref_name, ref_color = SERIES["real_test"]
        half_span = (len(model_keys) * width) / 2 + 0.05

        ax.hlines(
            real_acc,
            x - half_span,
            x + half_span,
            colors=ref_color,
            linestyles="--",
            linewidth=2.2,
            zorder=3,
            path_effects=[pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()],
        )
        ax.scatter(
            x,
            real_acc,
            color=ref_color,
            edgecolor="white",
            linewidth=1.0,
            s=30,
            zorder=4,
        )
        tick_labels = [f"{cls}\n(Mốc: {acc:.1f}%)" for cls, acc in zip(CLASS_NAMES, real_acc)]

        ref_handle = Line2D(
            [0], [0],
            color=ref_color,
            linestyle="--",
            linewidth=2.2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            label=f"{ref_name} (TB: {real_overall:.1f}%)",
        )
        handles.append(ref_handle)
        labels.append(ref_handle.get_label())

    ax.set_xticks(x, tick_labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Độ chính xác phân loại (%)")
    ax.set_title(
        "Độ khớp nhãn theo lớp trên Fashion-MNIST",
        loc="left",
        pad=30,
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(
        handles,
        labels,
        ncol=len(handles),
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        frameon=False,
        fontsize=9.5,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, path)


def plot_confusion(result: dict, name: str, path: Path):
    counts = np.asarray(result["confusion_matrix"])
    pct = counts * 100 / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(image, ax=ax, label="Tỷ lệ theo hàng (%)", shrink=0.8)
    ax.set_xticks(range(N_CLASSES), CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticks(range(N_CLASSES), CLASS_NAMES)
    ax.set_xlabel("Nhãn ResNet-18 dự đoán")
    ax.set_ylabel("Nhãn yêu cầu")
    ax.set_title(f"Ma trận nhầm lẫn của {name} trên Fashion-MNIST", pad=14)
    for (i, j), value in np.ndenumerate(pct):
        ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=9,
                color="white" if value >= 55 else "#172554")
    fig.tight_layout()
    _save(fig, path)


def run(n_per_class: int = 500, epochs: int = 40, retrain_clf: bool = False,
        cdcgan_ckpt: Path = DEFAULT_CKPT,
        cvae_ckpt: Path = ROOT_DIR / "checkpoints" / "cvae_best.pth",
        clf_ckpt: Path = ROOT_DIR / "checkpoints" / "fmnist_classifier.pth",
        out: Path = ROOT_DIR / "outputs" / "conditional") -> dict:
    if n_per_class < 1 or epochs < 1:
        raise ValueError("Số ảnh mỗi lớp và số epoch phải lớn hơn 0.")
    cdcgan_ckpt, cvae_ckpt, clf_ckpt, out = map(Path, (cdcgan_ckpt, cvae_ckpt, clf_ckpt, out))
    if clf_ckpt.resolve() in {cdcgan_ckpt.resolve(), cvae_ckpt.resolve()}:
        raise ValueError("Checkpoint ResNet-18 phải khác checkpoint của mô hình sinh.")
    cfg = load_config(ROOT_DIR / "configs" / "cdcgan.yaml")
    seed = cfg["seed"]
    cfg["data"].update(subset_size=None, drop_last=False, seed=seed)
    device = get_device()
    print(f"[Class Consistency - ResNet-18] {device} | {n_per_class} ảnh sinh mỗi lớp")
    models = {"cdcgan": load_cdcgan(cdcgan_ckpt, cfg, device)}
    if cvae_ckpt.is_file():
        cvae, _ = load_vae(cvae_ckpt, device)
        if not cvae.conditional or (cvae.channels, cvae.image_size, cvae.n_cond) != (1, 32, N_CLASSES):
            raise ValueError("Cần checkpoint CVAE Fashion-MNIST 1×32×32, 10 lớp.")
        models["cvae"] = cvae
    else:
        print(f"[Cảnh báo] Thiếu {cvae_ckpt}, bỏ qua CVAE.")

    set_seed(seed)
    classifier = get_classifier(cfg, clf_ckpt, device, epochs, retrain_clf)
    test_loader, _ = get_dataloader_from_config(cfg, split="test")
    results = {"class_names": CLASS_NAMES, "n_per_class": n_per_class, "seed": seed,
               "real_test": score(classifier, test_loader, device)}
    for key, model in models.items():
        set_seed(seed)
        batches = generated_batches(model, n_per_class, cfg["data"]["batch_size"], device)
        results[key] = score(classifier, batches, device)

    out.mkdir(parents=True, exist_ok=True)
    report = markdown(results)
    (out / "class_consistency.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "class_consistency.md").write_text(report, encoding="utf-8")
    plot_accuracy(results, out / "per_class_accuracy.png")
    for key in models:
        plot_confusion(results[key], SERIES[key][0], out / f"confusion_matrix_{key}.png")
    print(report)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Đo Class Consistency trên Fashion-MNIST (ResNet-18)",
                                     argument_default=argparse.SUPPRESS)
    parser.add_argument("--n-per-class", type=int, help="Số ảnh sinh mỗi lớp (mặc định 500)")
    parser.add_argument("--epochs", type=int, help="Số epoch cho ResNet-18 (mặc định 40)")
    parser.add_argument("--retrain-clf", action="store_true", help="Huấn luyện lại ResNet-18 dù đã có checkpoint")
    parser.add_argument("--cdcgan-ckpt", type=Path)
    parser.add_argument("--cvae-ckpt", type=Path)
    parser.add_argument("--clf-ckpt", type=Path)
    parser.add_argument("--out", type=Path)
    run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()