"""[Phase 3 - TV1] Đánh giá VAE / CVAE bằng code chung của nhóm.

    python -m src.evaluation.eval_vae --ckpt checkpoints/vae_best.pth
    python -m src.evaluation.eval_vae --ckpt checkpoints/cvae_best.pth

Dùng lại, không viết lại:
- FID           : `src.evaluation.fid_score.evaluate_model_fid`   (TV2, nhánh GAN)
- Tốc độ, chi phí, độ đa dạng LPIPS : `src.evaluation.benchmark.benchmark_model` (TV3, nhánh Diffusion)

Thêm các chỉ số riêng của VAE:
- `fid_recon`  : FID của ảnh TÁI TẠO tập test. So với `fid` (ảnh sinh từ prior) cho thấy khoảng cách
                 giữa "posterior" và "prior" - nếu fid_recon << fid thì decoder tốt nhưng prior N(0,I)
                 chưa khớp phân bố mã hoá (vấn đề "prior hole" của VAE).
- `test_*`     : loss / recon MSE / KL trên tập test (negative ELBO).

Kết quả: outputs/<vae|cvae>_eval.json (gộp tất cả) + outputs/<vae|cvae>_benchmark.json (của benchmark.py).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from src.data import get_dataloader
from src.utils import ROOT_DIR, get_device, set_seed


class _ReconSampler(torch.nn.Module):
    """Bọc VAE để `sample(n)` trả ảnh tái tạo tập test -> dùng lại được evaluate_model_fid."""

    def __init__(self, model, loader, device):
        super().__init__()
        self.model, self.device = model, device
        self._it = iter(loader)
        self._loader = loader
        self._buf: list[torch.Tensor] = []

    @torch.no_grad()
    def sample(self, n: int, y=None, device=None) -> torch.Tensor:
        out, have = [], 0
        while have < n:
            if not self._buf:
                try:
                    x, yy = next(self._it)
                except StopIteration:
                    self._it = iter(self._loader)
                    x, yy = next(self._it)
                x, yy = x.to(self.device), yy.to(self.device)
                rec = self.model.reconstruct(x, yy if self.model.conditional else None)
                self._buf = list(rec.split(1))
            take = min(n - have, len(self._buf))
            out += self._buf[:take]
            self._buf = self._buf[take:]
            have += take
        return torch.cat(out)


@torch.no_grad()
def test_elbo(model, loader, device) -> dict[str, float]:
    model.eval()
    tot = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        o = model.training_loss(x, y if model.conditional else None)
        for k in tot:
            tot[k] += o[k].item() * x.size(0)
        n += x.size(0)
    return {f"test_{k}": round(v / max(1, n), 4) for k, v in tot.items()}


def evaluate_vae(
    ckpt_path: str | Path,
    real_dir: str | Path | None = None,
    n_fid: int = 10_000,
    batch_size: int = 128,
    device=None,
    num_workers: int = 2,
    skip_fid: bool = False,
    skip_benchmark: bool = False,
    lpips_fn: Any | None = None,
    n_diversity: int = 1000,
    n_pairs: int = 2000,
    out_dir: str | Path | None = None,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    from src.evaluation.benchmark import count_generator_params
    from src.training.train_vae import load_vae

    device = torch.device(device) if device is not None else get_device()
    model, ckpt = load_vae(ckpt_path, device)
    name = "cvae" if model.conditional else "vae"
    set_seed(int(ckpt.get("seed", 42)))
    out_dir = Path(out_dir) if out_dir else ROOT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    d = dict(ckpt.get("data_config", {}))
    ds_name = d.pop("name", "fashion_mnist")
    kw = {k: d[k] for k in ("image_size", "custom_subdir", "label_attr") if d.get(k) is not None}
    if data_root or d.get("data_root"):
        kw["data_root"] = data_root or d["data_root"]
    test_loader, info = get_dataloader(ds_name, split="test", batch_size=batch_size,
                                       num_workers=num_workers, shuffle=False, **kw)

    if real_dir is None:
        tag = f"{ds_name}{'_' + d['custom_subdir'] if ds_name == 'custom' and d.get('custom_subdir') else ''}_{info.image_size}"
        real_dir = ROOT_DIR / "data" / "processed" / tag / "fid_real"
    real_dir = Path(real_dir)

    result: dict[str, Any] = {"model": name, "checkpoint": str(ckpt_path), "epoch": ckpt.get("epoch"),
                              "dataset": ds_name, "device": str(device),
                              "generator_params": count_generator_params(model)}
    print(f"[Eval {name}] {ckpt_path} | epoch {ckpt.get('epoch')} | {device}")

    result.update(test_elbo(model, test_loader, device))
    print(f"[Eval {name}] test loss {result['test_loss']} (recon {result['test_recon']}, kl {result['test_kl']})")

    if not skip_fid:
        from src.evaluation.fid_score import evaluate_model_fid

        if not real_dir.exists():
            raise FileNotFoundError(f"Chưa có ảnh thật cho FID tại {real_dir}. Chạy: python main.py data")
        n_real = len(list(real_dir.glob("*.png")))
        n = min(n_fid, n_real)
        t0 = time.time()
        result["fid"] = round(float(evaluate_model_fid(model, real_dir, n_samples=n, batch_size=batch_size,
                                                       device=device, num_workers=num_workers)), 3)
        result["fid_recon"] = round(float(evaluate_model_fid(_ReconSampler(model, test_loader, device), real_dir,
                                                             n_samples=n, batch_size=batch_size, device=device,
                                                             num_workers=num_workers)), 3)
        result.update({"fid_n_images": n, "fid_time_sec": round(time.time() - t0, 1)})
        print(f"[Eval {name}] FID (sinh) {result['fid']} | FID (tái tạo) {result['fid_recon']} | n={n}")

    if not skip_benchmark:
        from src.evaluation.benchmark import benchmark_model

        bench = benchmark_model(
            model=model, model_name=name, checkpoint_path=ckpt_path,
            train_log_path=ROOT_DIR / "outputs" / f"{name}_train_log.json",
            n_speed_images=1024, n_diversity_images=n_diversity, n_lpips_pairs=n_pairs,
            batch_size=batch_size, device=device, lpips_fn=lpips_fn,
            output_path=out_dir / f"{name}_benchmark.json",
        )
        result.update({k: v for k, v in bench.items() if k not in result})
        print(f"[Eval {name}] {bench.get('num_params'):,} tham số | LPIPS đa dạng {bench.get('lpips_diversity')}")

    with open(out_dir / f"{name}_eval.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(f"[Eval {name}] Đã lưu {out_dir / f'{name}_eval.json'}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="Đánh giá VAE/CVAE: FID, tốc độ, chi phí, LPIPS, test ELBO")
    p.add_argument("--ckpt", default="checkpoints/vae_best.pth")
    p.add_argument("--real-dir", default=None)
    p.add_argument("--n-fid", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--skip-fid", action="store_true")
    p.add_argument("--skip-benchmark", action="store_true")
    a = p.parse_args(argv)
    r = evaluate_vae(a.ckpt, a.real_dir, a.n_fid, a.batch_size, num_workers=a.num_workers,
                     skip_fid=a.skip_fid, skip_benchmark=a.skip_benchmark)
    print(json.dumps(r, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
