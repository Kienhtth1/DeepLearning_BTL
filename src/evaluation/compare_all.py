"""[Phase 4] Đánh giá trực diện 5 mô hình từ các file kết quả đã có - không cần GPU, không cần checkpoint.

    python -m src.evaluation.compare_all

Đọc outputs/<model>_eval.json (VAE, CVAE, DDPM, DCGAN, CDCGAN), các benchmark
và outputs/<model>_train_log.json, rồi xuất vào outputs/comparison/:
- summary.csv, summary.md        : bảng tổng hợp (ô thiếu ghi "-")
- fid_bar.png                    : FID 10k của 5 mô hình
- quality_vs_speed.png           : FID vs tốc độ sinh (trục log) - đánh đổi chính của đề tài
- quality_vs_diversity.png       : FID vs LPIPS
- cost.png                       : số tham số & thời gian train
- samples_side_by_side.png       : ảnh sinh epoch cuối của 3 mô hình cơ sở
- conditional_side_by_side.png   : CVAE vs CDCGAN (sinh theo lớp)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.utils import ROOT_DIR

MODELS = [
    # key, nhãn hiển thị, họ mô hình, có điều kiện, người phụ trách
    ("vae", "VAE", "VAE", False, "TV1"),
    ("cvae", "CVAE", "VAE", True, "TV1"),
    ("dcgan", "DCGAN", "GAN", False, "TV2"),
    ("cdcgan", "CDCGAN", "GAN", True, "TV2"),
    ("ddpm", "DDPM", "Diffusion", False, "TV3"),
]
FAMILY_COLOR = {"VAE": "#2563eb", "GAN": "#dc2626", "Diffusion": "#16a34a"}

COLUMNS = [
    ("model", "Mô hình"), ("family", "Họ"), ("conditional", "Có điều kiện"),
    ("fid", "FID ↓"), ("fid_n_images", "Số ảnh FID"), ("lpips_diversity", "LPIPS ↑"),
    ("images_per_sec", "Ảnh/giây ↑"), ("sec_per_image", "Giây/ảnh ↓"),
    ("num_params", "Tham số"), ("generator_params", "Tham số khi sinh"),
    ("checkpoint_size_mb", "Checkpoint (MB)"), ("total_time_sec", "Train (giây)"),
    ("train_device", "Thiết bị train"), ("eval_device", "Thiết bị đo"),
]


def _load(path: Path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def collect(out_dir: Path) -> list[dict]:
    rows = []
    for key, label, family, cond, owner in MODELS:
        ev = _load(out_dir / f"{key}_eval.json") or {}
        bench = _load(out_dir / f"{key}_benchmark.json") or {}
        log = _load(out_dir / f"{key}_train_log.json") or {}
        r = {"key": key, "model": label, "family": family, "conditional": "Có" if cond else "Không", "owner": owner}
        for src in (log, bench, ev):  # ưu tiên eval > benchmark > train_log
            for k, v in src.items():
                if k != "history" and v is not None:
                    r[k] = v
        if "sec_per_image" not in r and r.get("images_per_sec"):
            r["sec_per_image"] = 1.0 / r["images_per_sec"]
        if r.get("generator_params") is None and key == "ddpm":
            r["generator_params"] = r.get("num_params")
        r["train_device"] = log.get("device", "-")
        r["eval_device"] = ev.get("device", bench.get("device", "-"))
        r["model"], r["family"] = label, family
        rows.append(r)
    return rows


def report_table(rows: list[dict]) -> str:
    """Dựng Bảng 2 từ kết quả chuẩn. Từ chối gắn nhãn FID 10k cho lần chạy thử."""
    def fmt(value, digits=2):
        return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))

    columns = ("epoch", "fid", "lpips_diversity", "images_per_sec", "generator_params",
               "num_params", "peak_vram_mb", "total_time_sec")
    lines = [
        "| Mô hình | Epoch | FID ↓ | LPIPS ↑ | Ảnh/s ↑ | Khi sinh | Tổng | VRAM (MiB) | Train (phút) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        r = dict(row, epoch=row.get("epoch") or row.get("best_epoch"))
        missing = [k for k in columns if r.get(k) is None]
        if missing:
            raise ValueError(f"{r['model']} thiếu {', '.join(missing)}")
        if r.get("fid_n_images") != 10_000 or r.get("dataset") != "fashion_mnist":
            raise ValueError(f"{r['model']}: Bảng 2 yêu cầu FID trên 10.000 ảnh Fashion-MNIST.")
        if (r.get("lpips_net"), r.get("lpips_n_images"), r.get("lpips_n_pairs")) != ("alex", 1000, 2000):
            raise ValueError(f"{r['model']}: Bảng 2 yêu cầu LPIPS AlexNet, 1.000 ảnh và 2.000 cặp.")
        name = "cDCGAN" if r["key"] == "cdcgan" else r["model"]
        cells = [name, str(r["epoch"]), fmt(r["fid"]), fmt(r["lpips_diversity"], 3),
                 fmt(r["images_per_sec"]), fmt(r["generator_params"], 0), fmt(r["num_params"], 0),
                 fmt(r["peak_vram_mb"]), fmt(r["total_time_sec"] / 60)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fmt(k, v):
    if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if k in ("num_params", "generator_params"):
        return f"{v / 1e6:.2f}M"
    if k == "images_per_sec":
        return f"{v:,.0f}" if v >= 10 else f"{v:.2f}"
    if k == "sec_per_image":
        return f"{v:.2e}" if v < 0.01 else f"{v:.2f}"
    if k == "total_time_sec":
        return f"{v / 60:.1f} phút"
    if k == "fid_n_images":
        return f"{int(v):,}"
    if isinstance(v, float):
        return f"{v:.3f}" if k == "lpips_diversity" else f"{v:.2f}"
    return str(v)


def write_tables(rows: list[dict], out: Path) -> None:
    import csv

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([h for _, h in COLUMNS])
        for r in rows:
            w.writerow([r.get(k, "") for k, _ in COLUMNS])
    scores = _load(out.parent / "conditional" / "class_consistency.json")

    def class_acc(key):
        entry = scores.get(key) if isinstance(scores, dict) else None
        acc = entry.get("overall_acc") if isinstance(entry, dict) else None
        return f"{acc:.2f}%" if isinstance(acc, (float, int)) and 0 <= acc <= 100 else "—"

    headers = [h for _, h in COLUMNS] + ["Class Acc (%)"]
    md = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        cells = [_fmt(k, r.get(k)) for k, _ in COLUMNS]
        cells.append(class_acc(r["key"]) if r["key"] in ("cvae", "cdcgan") else "—")
        md.append("| " + " | ".join(cells) + " |")
    reference = class_acc("real_test")
    if reference != "—":
        md += ["", f"Cùng bộ phân loại CNN đạt **{reference}** trên ảnh thật (Real Test)."]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _has(rows, *keys):
    return [r for r in rows if all(r.get(k) is not None for k in keys)]


def plot_fid(rows, out):
    rs = sorted(_has(rows, "fid"), key=lambda r: r["fid"])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh([r["model"] for r in rs], [r["fid"] for r in rs],
                   color=[FAMILY_COLOR[r["family"]] for r in rs])
    for b, r in zip(bars, rs):
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{r['fid']:.2f}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("FID (10.000 ảnh, thấp hơn là tốt hơn)")
    ax.set_title("Chất lượng ảnh sinh trên Fashion-MNIST 32×32")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "fid_bar.png", dpi=150); plt.close(fig)


def _scatter(rows, xk, yk, xlabel, ylabel, title, path, logx=False, note=None):
    rs = _has(rows, xk, yk)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in rs:
        ax.scatter(r[xk], r[yk], s=120, color=FAMILY_COLOR[r["family"]],
                   marker="s" if r["conditional"] == "Có" else "o", zorder=3)
        ax.annotate(r["model"], (r[xk], r[yk]), textcoords="offset points", xytext=(8, 6), fontsize=9)
    if logx:
        ax.set_xscale("log")
        ax.margins(x=0.11, y=0.09)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.6)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAMILY_COLOR.items()]
    handles += [plt.Line2D([], [], marker="s", ls="", color="gray", label="có điều kiện")]
    ax.legend(handles=handles, fontsize=8, loc="best")
    missing = [r["model"] for r in rows if r not in rs]
    if missing or note:
        ax.text(0.01, -0.18, (note or "") + (f"  Chưa có số: {', '.join(missing)}" if missing else ""),
                transform=ax.transAxes, fontsize=8, color="#6b7280")
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_speed(rows, out):
    _scatter(rows, "images_per_sec", "fid", "Tốc độ sinh (ảnh/giây, GPU RTX 4060, thang log)", "FID ↓",
             "Đánh đổi chất lượng - tốc độ", out / "quality_vs_speed.png", logx=True)


def plot_cost(rows, out):
    rs = _has(rows, "num_params")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, k, lab, f in ((axes[0], "num_params", "Số tham số (triệu)", 1e6),
                          (axes[1], "total_time_sec", "Thời gian train 30 epoch (phút)", 60)):
        sub = [r for r in rs if r.get(k) is not None]
        bars = ax.bar([r["model"] for r in sub], [r[k] / f for r in sub],
                      color=[FAMILY_COLOR[r["family"]] for r in sub])
        for b, r in zip(bars, sub):
            txt = f"{r[k] / f:.2f}" if k == "num_params" else f"{r[k] / f:.0f}\n({r.get('train_device', '-')})"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), txt, ha="center", va="bottom", fontsize=8)
        ax.set_title(lab); ax.spines[["top", "right"]].set_visible(False)
    axes[1].text(0, -0.2, "Lưu ý: thời gian train đo trên các thiết bị khác nhau, chỉ so sánh tương đối.",
                 transform=axes[1].transAxes, fontsize=8, color="#6b7280")
    fig.tight_layout(); fig.savefig(out / "cost.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def _last_sample(out_dir: Path, key: str) -> Path | None:
    files = sorted((out_dir / "samples" / key).glob("sample_epoch_*.png"))
    return files[-1] if files else None


def side_by_side(items: list[tuple[str, Path]], path: Path, title: str, height: int = 360):
    items = [(t, p) for t, p in items if p and p.exists()]
    if not items:
        return
    fig, axes = plt.subplots(1, len(items), figsize=(4.2 * len(items), 4.6))
    for ax, (t, p) in zip(axes if len(items) > 1 else [axes], items):
        im = Image.open(p).convert("RGB")
        im = im.resize((round(im.width * height / im.height), height), Image.NEAREST)
        ax.imshow(im); ax.set_title(t, fontsize=11); ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def run(out_dir: str | Path | None = None) -> list[dict]:
    out_dir = Path(out_dir) if out_dir else ROOT_DIR / "outputs"
    cmp_dir = out_dir / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    rows = collect(out_dir)
    write_tables(rows, cmp_dir)
    plot_fid(rows, cmp_dir)
    plot_speed(rows, cmp_dir)
    _scatter(rows, "lpips_diversity", "fid", "LPIPS giữa các cặp ảnh sinh (cao = đa dạng hơn)", "FID ↓",
             "Chất lượng - độ đa dạng", cmp_dir / "quality_vs_diversity.png")
    plot_cost(rows, cmp_dir)
    side_by_side([(r["model"] + (f"  (FID {r['fid']:.1f})" if r.get("fid") else ""), _last_sample(out_dir, r["key"]))
                  for r in rows if r["conditional"] == "Không"],
                 cmp_dir / "samples_side_by_side.png", "Ảnh sinh ở epoch cuối - 3 mô hình cơ sở")
    by = {r["key"]: r for r in rows}
    cdcgan_grid = out_dir / "latent" / "cdcgan" / "class_grid.png"
    if not cdcgan_grid.is_file():
        cdcgan_grid = _last_sample(out_dir, "cdcgan")
    side_by_side([(f"CVAE  (FID {by['cvae'].get('fid', float('nan')):.1f})", out_dir / "latent" / "cvae" / "class_grid.png"),
                  (f"CDCGAN  (FID {by['cdcgan'].get('fid', float('nan')):.1f})", cdcgan_grid)],
                 cmp_dir / "conditional_side_by_side.png", "Sinh có điều kiện theo nhãn lớp: CVAE vs CDCGAN")
    with open(cmp_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump([{k: r.get(k) for k, _ in COLUMNS} for r in rows], fh, indent=2, ensure_ascii=False)
    missing = {r["model"]: [h for k, h in COLUMNS[3:10] if r.get(k) is None] for r in rows}
    missing = {m: v for m, v in missing.items() if v}
    print((cmp_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"[Compare] Đã lưu bảng và hình vào {cmp_dir}")
    if missing:
        print(f"[Compare] Còn thiếu: {missing}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Tổng hợp & so sánh 5 mô hình (Phase 4)")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--report", action="store_true", help="In Bảng 2 của báo cáo, không ghi file")
    args = p.parse_args(argv)
    if args.report:
        print(report_table(collect(Path(args.out_dir) if args.out_dir else ROOT_DIR / "outputs")))
    else:
        run(args.out_dir)


if __name__ == "__main__":
    main()
