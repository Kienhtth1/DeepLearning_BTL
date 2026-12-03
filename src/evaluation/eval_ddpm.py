"""[Phase 3/4 - TV3] Đánh giá toàn diện DDPM: FID (10.000 ảnh), tốc độ, chi phí & độ đa dạng LPIPS.

    python -m src.evaluation.eval_ddpm --config configs/ddpm.yaml --ckpt checkpoints/ddpm_best.pth

Tái sử dụng hoàn toàn các module dùng chung của nhóm:
- FID: `src.evaluation.fid_score` (TV2)
- Tốc độ, chi phí, LPIPS diversity: `src.evaluation.benchmark` (TV3)

Tối ưu cho DDPM (1000 timesteps): chỉ sinh 10.000 ảnh đúng 1 lần để trích xuất
đặc trưng Inception-v3 cho FID, đồng thời giữ lại `n_diversity` ảnh đầu tiên
để tính LPIPS diversity trong `benchmark_model`, tránh phải sinh lặp lại.
Kết quả lưu tại `outputs/ddpm_eval.json` và `outputs/ddpm_benchmark.json`
(khớp schema với `outputs/vae_eval.json` và `outputs/cvae_eval.json`).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.evaluation.benchmark import _load_ddpm_model, _load_torch_checkpoint, benchmark_model
from src.evaluation.fid_score import (
    InceptionV3FeatureExtractor,
    calculate_frechet_distance,
    extract_features_from_folder,
    preprocess_tensor_for_inception,
)
from src.utils import ROOT_DIR, get_device, load_config, set_seed


def evaluate_ddpm(
    config_path: str | Path = "configs/ddpm.yaml",
    ckpt_path: str | Path = "checkpoints/ddpm_best.pth",
    real_dir: str | Path | None = None,
    n_fid: int = 10_000,
    batch_size: int = 128,
    num_workers: int = 2,
    n_speed_images: int = 128,
    n_diversity: int = 1000,
    n_pairs: int = 2000,
    device: str | torch.device | None = None,
    skip_fid: bool = False,
    skip_benchmark: bool = False,
    lpips_fn: Any | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Đánh giá DDPM theo chuẩn chung giống `eval_vae.py` (FID + Benchmark)."""
    cfg = load_config(ROOT_DIR / config_path if not Path(config_path).is_absolute() else Path(config_path))
    resolved_device = torch.device(device) if device is not None else get_device()
    resolved_ckpt = ROOT_DIR / ckpt_path if not Path(ckpt_path).is_absolute() else Path(ckpt_path)
    if not resolved_ckpt.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint tại {resolved_ckpt}")

    ckpt_meta = _load_torch_checkpoint(resolved_ckpt, map_location="cpu")
    seed = int(ckpt_meta.get("seed", cfg.get("seed", 42)))
    set_seed(seed)

    data_cfg = cfg.get("data", {})
    ds_name = str(data_cfg.get("name", "fashion_mnist"))
    image_size = int(data_cfg.get("image_size", 32))
    if real_dir is None:
        tag = f"{ds_name}{'_' + data_cfg['custom_subdir'] if ds_name == 'custom' and data_cfg.get('custom_subdir') else ''}_{image_size}"
        resolved_real = ROOT_DIR / "data" / "processed" / tag / "fid_real"
    else:
        resolved_real = Path(real_dir)

    resolved_out = Path(out_dir) if out_dir is not None else ROOT_DIR / "outputs"
    resolved_out.mkdir(parents=True, exist_ok=True)

    model = _load_ddpm_model(cfg, resolved_ckpt, resolved_device)

    result: dict[str, Any] = {
        "model": "ddpm",
        "checkpoint": str(ckpt_path),
        "epoch": ckpt_meta.get("epoch"),
        "dataset": ds_name,
        "device": str(resolved_device),
    }
    if ckpt_meta.get("best_val_loss") is not None:
        result["best_val_loss"] = round(float(ckpt_meta["best_val_loss"]), 6)

    print(
        f"[Eval ddpm] {ckpt_path} | epoch {ckpt_meta.get('epoch')} | device={resolved_device} | batch_size={batch_size}",
        flush=True,
    )

    cached_diversity_imgs: torch.Tensor | None = None

    if not skip_fid:
        if not resolved_real.exists():
            raise FileNotFoundError(f"Chưa có ảnh thật cho FID tại {resolved_real}. Chạy: python main.py data")
        n_real = len(list(resolved_real.glob("*.png")))
        n_eval = min(n_fid, n_real)

        t0 = time.perf_counter()
        extractor = InceptionV3FeatureExtractor().to(resolved_device)
        extractor.eval()

        cache_file = resolved_real.parent / f"{resolved_real.name}_stats_{n_eval}.npz"
        if cache_file.exists():
            cached = np.load(cache_file)
            mu_real, sigma_real = cached["mu"], cached["sigma"]
        else:
            mu_real, sigma_real = extract_features_from_folder(
                resolved_real,
                extractor=extractor,
                device=resolved_device,
                batch_size=batch_size,
                num_workers=num_workers,
                max_images=n_eval,
                desc="FID - Ảnh thật",
            )
            np.savez(cache_file, mu=mu_real, sigma=sigma_real)

        feats_list: list[np.ndarray] = []
        diversity_chunks: list[torch.Tensor] = []
        collected_div = 0
        generated = 0
        total_batches = (n_eval + batch_size - 1) // batch_size

        with torch.inference_mode():
            for batch_idx in range(total_batches):
                cur_b = min(batch_size, n_eval - generated)
                fake_imgs = model.sample(n=cur_b, device=resolved_device)
                inp = preprocess_tensor_for_inception(fake_imgs)
                feats = extractor(inp)
                feats_list.append(feats.cpu().numpy())

                if collected_div < n_diversity:
                    take = min(cur_b, n_diversity - collected_div)
                    diversity_chunks.append(fake_imgs[:take].detach().cpu())
                    collected_div += take

                generated += cur_b
                if (batch_idx + 1) % 5 == 0 or generated == n_eval:
                    elapsed = time.perf_counter() - t0
                    rate = generated / max(elapsed, 1e-6)
                    eta_min = (n_eval - generated) / max(rate, 1e-6) / 60.0
                    print(
                        f"[Eval ddpm] FID sampling {generated}/{n_eval} "
                        f"({100.0 * generated / n_eval:.1f}%) | elapsed={elapsed / 60:.1f}m | ETA={eta_min:.1f}m",
                        flush=True,
                    )

        all_fake_feats = np.concatenate(feats_list, axis=0)
        mu_fake = np.mean(all_fake_feats, axis=0)
        sigma_fake = np.cov(all_fake_feats, rowvar=False)
        fid_val = calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
        fid_time = round(time.perf_counter() - t0, 1)

        if diversity_chunks:
            cached_diversity_imgs = torch.cat(diversity_chunks, dim=0)

        # Giải phóng Inception-v3 trước khi đo peak VRAM ở benchmark_model
        del extractor
        if resolved_device.type == "cuda":
            torch.cuda.empty_cache()

        result["fid"] = round(float(fid_val), 3)
        result["fid_n_images"] = int(n_eval)
        result["fid_time_sec"] = fid_time
        print(f"[Eval ddpm] FID={result['fid']} | n={n_eval} | time={fid_time}s", flush=True)

    if not skip_benchmark:
        bench = benchmark_model(
            model=model,
            model_name="ddpm",
            checkpoint_path=resolved_ckpt,
            train_log_path=ROOT_DIR / "outputs" / "ddpm_train_log.json",
            generated_images=cached_diversity_imgs,
            n_speed_images=n_speed_images,
            n_diversity_images=n_diversity,
            n_lpips_pairs=n_pairs,
            batch_size=batch_size,
            warmup_batches=1,
            seed=seed,
            device=resolved_device,
            lpips_fn=lpips_fn,
            output_path=resolved_out / "ddpm_benchmark.json",
            save_json=True,
        )
        result.update({k: v for k, v in bench.items() if k not in result})
        print(
            f"[Eval ddpm] {bench.get('num_params'):,} params | "
            f"{bench.get('images_per_sec')} img/s | LPIPS={bench.get('lpips_diversity')}",
            flush=True,
        )

    eval_path = resolved_out / "ddpm_eval.json"
    with eval_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(f"[Eval ddpm] Đã lưu {eval_path}", flush=True)
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Đánh giá DDPM: FID, tốc độ, chi phí & LPIPS diversity")
    p.add_argument("--config", default="configs/ddpm.yaml")
    p.add_argument("--ckpt", default="checkpoints/ddpm_best.pth")
    p.add_argument("--real-dir", default=None)
    p.add_argument("--n-fid", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--n-speed", type=int, default=128)
    p.add_argument("--n-diversity", type=int, default=1000)
    p.add_argument("--n-pairs", type=int, default=2000)
    p.add_argument("--skip-fid", action="store_true")
    p.add_argument("--skip-benchmark", action="store_true")
    a = p.parse_args(argv)

    res = evaluate_ddpm(
        config_path=a.config,
        ckpt_path=a.ckpt,
        real_dir=a.real_dir,
        n_fid=a.n_fid,
        batch_size=a.batch_size,
        num_workers=a.num_workers,
        n_speed_images=a.n_speed,
        n_diversity=a.n_diversity,
        n_pairs=a.n_pairs,
        skip_fid=a.skip_fid,
        skip_benchmark=a.skip_benchmark,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
