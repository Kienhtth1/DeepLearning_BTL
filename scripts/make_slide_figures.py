"""Tạo ảnh minh họa Fashion-MNIST cho slide từ checkpoint hoặc PNG có sẵn."""
from __future__ import annotations

import argparse
import sys
from pickle import UnpicklingError
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"
FIG = OUT / "slide_figures"
SEED = 42
CLASSES = (0, 1, 4, 8, 9)
NAMES = ("T-shirt/top", "Trouser", "Coat", "Bag", "Ankle boot")
BLUE, RED, INK = "#2563eb", "#dc2626", "#17263c"
NEAREST = Image.Resampling.NEAREST


def font(size):
    for path in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    from matplotlib.font_manager import FontProperties, findfont
    return ImageFont.truetype(findfont(FontProperties(weight="bold")), size)


def label(draw, x, y, s, size, width, color=INK):
    face = font(size)
    while draw.textlength(s, font=face) > width:
        size -= 1
        face = font(size)
    draw.text((x, y), s, font=face, fill=color, anchor="mm")


def grid(name, tiles, cols, rows=(), headers=(), colors=(), arrow=None):
    side, gap, pad = 192, 20, 12
    stride = side + gap
    left = pad + (280 if rows else 0)
    top = pad + (100 if arrow else 74 if headers else 0)
    assert len(tiles) % cols == 0
    n = len(tiles) // cols
    assert not rows or len(rows) == n
    width = left + cols * stride - gap + pad
    canvas = Image.new("RGB", (width, top + n * stride - gap + pad), "white")
    draw = ImageDraw.Draw(canvas)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        x, y = left + c * stride, top + r * stride
        canvas.paste(tile.resize((side, side), NEAREST), (x, y))
        if rows and c == 0:
            color = colors[r] if colors else INK
            label(draw, left // 2, y + side // 2, rows[r], 43, left - 44, color)
        if headers and r == 0:
            label(draw, x + side // 2, 39, headers[c], 37, stride - 4)
    if arrow:
        end = width - pad
        label(draw, left + 150, 49, arrow[0], 42, 295)
        label(draw, end - 150, 49, arrow[1], 42, 295)
        mid = (left + end) // 2
        label(draw, mid, 31, "α: 0 → 1", 42, 300, BLUE)
        draw.line((left + 340, 75, end - 345, 75), fill=BLUE, width=6)
        draw.polygon([(end - 330, 75), (end - 362, 59), (end - 362, 91)], fill=BLUE)
    canvas.save(FIG / name)
    print(name, canvas.size, flush=True)


def tiles(x):
    pixels = ((x.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    return [Image.fromarray(img[0].numpy()) for img in pixels]


def sample_png(path, rows, cols):
    with Image.open(OUT / "samples" / path) as im:
        return [im.crop((x, y, x + 32, y + 32))
                for r in rows for c in cols
                for x, y in [(2 + 34 * c, 2 + 34 * r)]]


def latent_png(path, rows, cols):
    # Vùng ảnh của các lưới matplotlib trong outputs/latent, bỏ tiêu đề và nhãn.
    layouts = {
        "cvae/class_grid.png": (1318, 1492, 118, 56, 118.6, 144.7),
        "cvae/class_swap.png": (1358, 933, 81, 67, 120, 146.1),
        "cdcgan/class_swap.png": (1374, 933, 90, 68, 119.9, 146),
        "vae/interpolation_lerp_vs_slerp.png": (1489, 1771, 292, 50, 118.25, 144.35),
    }
    w, h, x0, y0, dx, dy = layouts[path]
    with Image.open(OUT / "latent" / path) as im:
        sx, sy = im.width / w, im.height / h
        result = []
        for r in rows:
            for c in cols:
                x, y = x0 + c * dx, y0 + r * dy
                crop = im.crop((round((x + 1) * sx), round((y + 1) * sy),
                                round((x + 114) * sx), round((y + 114) * sy)))
                result.append(crop.convert("L").resize((32, 32), NEAREST))
        return result


def fallback(key):
    if key in ("vae", "dcgan", "ddpm"):
        return sample_png(f"{key}/sample_epoch_030.png", range(4), range(4))
    if key == "cvae":
        return latent_png("cvae/class_grid.png", CLASSES, range(5))
    if key == "cdcgan":
        return sample_png("cdcgan_sampled_grid.png", CLASSES, range(5))
    if key == "recon":
        return sample_png("vae/recon_epoch_030.png", range(2), range(5))
    if key == "lerp_vae":
        return latent_png("vae/interpolation_lerp_vs_slerp.png", [4], (0, 1, 3, 4, 5, 6, 8, 9))
    if key == "lerp_dcgan":
        return sample_png("dcgan_interpolation_lerp.png", [1], (9, 8, 6, 5, 4, 3, 1, 0))
    return latent_png(f"{key.removeprefix('swap_')}/class_swap.png", (0, 1), CLASSES)


def vae_examples(model, results):
    import torch
    from src.data import get_dataset

    dataset, _ = get_dataset("fashion_mnist", split="test", download=False)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(SEED))
    examples = {}
    for cls in (*CLASSES, 7):
        ids = order[dataset.targets[order] == cls][:12]
        options = torch.stack([dataset[int(i)][0] for i in ids])
        examples[cls] = options[options.flatten(1).std(1).argmax()]
    batch = torch.stack([examples[i] for i in CLASSES])
    results["recon"] = tiles(batch) + tiles(model.reconstruct(batch))
    results["lerp_vae"] = tiles(model.interpolate(examples[0], examples[7], steps=8))


def gan_lerp(model):
    import torch
    from src.evaluation.eval_conditional import FashionClassifier

    classifier = FashionClassifier()
    ckpt = torch.load(ROOT / "checkpoints/fmnist_classifier.pth", map_location="cpu", weights_only=True)
    classifier.load_state_dict(ckpt["model_state_dict"])
    classifier.eval()
    z = torch.randn(128, model.latent_dim, generator=torch.Generator().manual_seed(SEED))
    images = model.generator(z)
    prob = ((classifier(images) + classifier(images.flip(-1))) / 2).softmax(1)
    a, b = (z[prob[:, c].topk(5).indices] for c in (0, 7))
    paths = model.interpolate(a.repeat_interleave(5, 0), b.repeat(5, 1), steps=8, method="lerp")
    paths = paths.view(25, 8, 1, 32, 32)
    contrast = paths.flatten(2).std(2).amin(1)
    jump = paths.diff(dim=1).abs().flatten(2).mean(2).amax(1)
    return tiles(paths[(contrast - jump).argmax()])


def generate(device):
    import torch
    from main import _load_model_from_checkpoint
    from src.utils import load_config, set_seed

    torch.set_num_threads(min(6, torch.get_num_threads()))
    results = {}
    with torch.inference_mode():
        for key in ("vae", "dcgan", "cvae", "cdcgan", "ddpm"):
            try:
                dev = torch.device(device if key == "ddpm" else "cpu")
                path = ROOT / "checkpoints" / f"{key}_best.pth"
                print(f"{path.name} ({dev})", flush=True)
                model = _load_model_from_checkpoint(key, path, load_config(ROOT / f"configs/{key}.yaml"), dev)
                set_seed(SEED)
                if key in ("cvae", "cdcgan"):
                    labels = torch.tensor(CLASSES)
                    results[key] = tiles(model.sample(25, y=labels.repeat_interleave(5)))
                    z = torch.randn(24, model.latent_dim).repeat_interleave(5, 0)
                    decode = model.decode if key == "cvae" else model.generator
                    samples = decode(z, labels.repeat(24)).view(24, 5, 1, 32, 32)
                    contrast = samples.flatten(2).std(2).amin(1)
                    candidates = samples[contrast.topk(12).indices]
                    brightness = candidates.flatten(1).mean(1)
                    pair = candidates[[brightness.argmax().item(), brightness.argmin().item()]]
                    results[f"swap_{key}"] = tiles(pair.flatten(0, 1))
                else:
                    results[key] = tiles(model.sample(16, device=dev))
                    if key == "vae":
                        vae_examples(model, results)
                    elif key == "dcgan":
                        results["lerp_dcgan"] = gan_lerp(model)
            except (OSError, RuntimeError, ValueError, KeyError, ImportError, TypeError, UnpicklingError, EOFError) as exc:
                print(f"{key}: {exc}", file=sys.stderr)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png-only", action="store_true", help="Chỉ dùng ảnh đã xuất")
    parser.add_argument("--device", default="cpu", help="Thiết bị sinh DDPM (cpu hoặc cuda)")
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    results = {}
    if not args.png_only:
        try:
            results = generate(args.device)
        except (ImportError, OSError, RuntimeError) as exc:
            print(exc, file=sys.stderr)

    def get(key):
        if key in results:
            return results[key]
        print(f"{key}: PNG", flush=True)
        return fallback(key)

    for key in ("vae", "dcgan", "ddpm"):
        grid(f"grid_{key}_4x4.png", get(key), 4)
    for key, color in (("cvae", BLUE), ("cdcgan", RED)):
        grid(f"cond_{key}_5x5.png", get(key), 5, NAMES, colors=[color] * 5)
    grid("vae_recon_5pairs.png", get("recon"), 5, ("Ảnh thật", "Tái tạo"), colors=(INK, BLUE))
    ends = ("T-shirt/top", "Sneaker") if "lerp_dcgan" in results else ("A", "B")
    grid("interp_vae_vs_gan_1row.png", get("lerp_vae") + get("lerp_dcgan"), 8,
         ("VAE", "DCGAN"), colors=(BLUE, RED), arrow=ends)
    grid("latent_z_vs_y_compare.png", get("swap_cvae") + get("swap_cdcgan"), 5,
         ("CVAE   z1", "CVAE   z2", "CDCGAN   z1", "CDCGAN   z2"), NAMES, (BLUE, BLUE, RED, RED))


if __name__ == "__main__":
    main()
