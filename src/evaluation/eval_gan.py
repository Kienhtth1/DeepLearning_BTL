"""[Phase 4] Benchmark DCGAN / CDCGAN theo cùng chuẩn với eval_vae.py và eval_ddpm.py.

    python -m src.evaluation.eval_gan --model dcgan
    python -m src.evaluation.eval_gan --model cdcgan

- Tốc độ sinh, chi phí, độ đa dạng LPIPS: `benchmark_model` (TV3), cùng tham số đo với VAE/DDPM
  (1.000 ảnh, 2.000 cặp LPIPS AlexNet, batch 128).
- FID: mặc định lấy lại từ outputs/fid_results.json (TV2 đã tính 10.000 ảnh), thêm `--fid` để tính lại.

Kết quả: outputs/<model>_benchmark.json và outputs/<model>_eval.json (cùng định dạng với VAE/DDPM).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.utils import ROOT_DIR, get_device, load_config, set_seed


def evaluate_gan(
    model_name: str,
    ckpt_path: str | Path | None = None,
    n_fid: int = 10_000,
    recompute_fid: bool = False,
    batch_size: int = 128,
    n_speed: int = 1024,
    n_diversity: int = 1000,
    n_pairs: int = 2000,
    device=None,
    lpips_fn=None,
    out_dir: str | Path | None = None,
) -> dict:
    from main import _load_model_from_checkpoint
    from src.evaluation.benchmark import benchmark_model

    model_name = model_name.lower()
    cfg = load_config(ROOT_DIR / "configs" / f"{model_name}.yaml")
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device(device) if device is not None else get_device()
    ckpt = Path(ckpt_path) if ckpt_path else ROOT_DIR / "checkpoints" / f"{model_name}_best.pth"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint {ckpt}")
    out_dir = Path(out_dir) if out_dir else ROOT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = _load_model_from_checkpoint(model_name, ckpt, cfg, device)
    gen_params = sum(p.numel() for p in model.generator.parameters()) if hasattr(model, "generator") else None
    print(f"[Eval {model_name}] {ckpt} | {device} | generator {gen_params:,} tham số")

    result: dict = {"model": model_name, "checkpoint": str(ckpt), "dataset": cfg["data"]["name"],
                    "device": str(device), "generator_params": gen_params}

    # ---- FID ----
    fid_file = ROOT_DIR / "outputs" / "fid_results.json"
    if recompute_fid or not fid_file.exists():
        from src.evaluation.fid_score import evaluate_model_fid

        real = ROOT_DIR / "data" / "processed" / f"{cfg['data']['name']}_{cfg['data']['image_size']}" / "fid_real"
        t0 = time.time()
        result["fid"] = round(float(evaluate_model_fid(model, real, n_samples=n_fid, batch_size=batch_size,
                                                       device=device)), 3)
        result.update({"fid_n_images": n_fid, "fid_time_sec": round(time.time() - t0, 1)})
    else:
        rows = {r["model"]: r for r in json.load(open(fid_file, encoding="utf-8"))}
        if model_name in rows:
            result.update({"fid": rows[model_name]["fid"], "fid_n_images": rows[model_name]["n_samples"],
                           "fid_source": "outputs/fid_results.json"})
    print(f"[Eval {model_name}] FID {result.get('fid')}")

    # ---- Benchmark ----
    bench = benchmark_model(
        model=model, model_name=model_name, checkpoint_path=ckpt,
        train_log_path=ROOT_DIR / "outputs" / f"{model_name}_train_log.json",
        n_speed_images=n_speed, n_diversity_images=n_diversity, n_lpips_pairs=n_pairs,
        batch_size=batch_size, device=device, lpips_fn=lpips_fn,
        output_path=out_dir / f"{model_name}_benchmark.json",
    )
    result.update({k: v for k, v in bench.items() if k not in result})
    with open(out_dir / f"{model_name}_eval.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(f"[Eval {model_name}] {bench.get('images_per_sec')} ảnh/s | LPIPS {bench.get('lpips_diversity')} "
          f"-> {out_dir / f'{model_name}_eval.json'}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="Benchmark DCGAN/CDCGAN")
    p.add_argument("--model", required=True, choices=["dcgan", "cdcgan"])
    p.add_argument("--ckpt", default=None)
    p.add_argument("--fid", action="store_true", help="Tính lại FID thay vì lấy từ fid_results.json")
    p.add_argument("--n-fid", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=128)
    a = p.parse_args(argv)
    evaluate_gan(a.model, a.ckpt, a.n_fid, a.fid, a.batch_size)


if __name__ == "__main__":
    main()
