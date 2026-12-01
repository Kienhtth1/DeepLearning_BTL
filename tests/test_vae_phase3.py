"""Kiểm thử Phase 3 - TV1: CVAE, phân tích không gian ẩn, đánh giá VAE.

Inception-v3 (FID) và LPIPS được thay bằng bản giả để test chạy nhanh, không cần tải trọng số.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.evaluation import latent_analysis as la
from src.models.vae import VAE
from src.training.train_vae import train_vae


# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train VAE và CVAE 1 epoch trên bộ ảnh giả 3 lớp (ảnh xám 32x32)."""
    tmp = tmp_path_factory.mktemp("p3")
    root = tmp / "data" / "custom" / "fake"
    rng = np.random.default_rng(0)
    for c in range(3):
        (root / f"c{c}").mkdir(parents=True)
        for i in range(30):
            arr = np.clip(rng.normal(60 + 70 * c, 30, (36, 36, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(root / f"c{c}" / f"{i}.png")
    real = tmp / "fid_real"
    real.mkdir()
    for i in range(40):
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(real / f"{i:05d}.png")

    out = {}
    for name, cond in (("vae", False), ("cvae", True)):
        cfg = {
            "seed": 0,
            "data": {"name": "custom", "custom_subdir": "fake", "data_root": str(tmp / "data"),
                     "image_size": 32, "batch_size": 16, "num_workers": 0},
            "model": {"name": name, "latent_dim": 8, "hidden_dims": [16, 32], "conditional": cond},
            "train": {"epochs": 1, "kl_warmup_epochs": 0, "n_preview": 4},
            "output": {"log_dir": str(tmp / "outputs")},
        }
        out[name] = train_vae(cfg, device="cpu", checkpoint_dir=tmp / "ckpt", sample_dir=tmp / "samples")
    return tmp, out, real


def test_cvae_outputs_do_not_overwrite_vae(trained):
    tmp, out, _ = trained
    for name in ("vae", "cvae"):
        assert Path(out[name]["best_ckpt"]).name == f"{name}_best.pth"
        assert (tmp / "outputs" / f"{name}_train_log.json").exists()
        assert (tmp / "samples" / name / "sample_epoch_001.png").exists()
    assert json.load(open(tmp / "outputs" / "cvae_train_log.json"))["model_config"]["conditional"] is True


# --------------------------------------------------------------------------- #
def test_slerp_endpoints_and_norm():
    z1, z2 = torch.randn(16), torch.randn(16)
    t = torch.linspace(0, 1, 5)
    s = la.slerp(z1, z2, t)
    assert torch.allclose(s[0], z1, atol=1e-5) and torch.allclose(s[-1], z2, atol=1e-5)
    # slerp giữ chuẩn nội suy tuyến tính giữa |z1| và |z2|, lerp thì bị "co" ở giữa
    mid_norm = (z1.norm() + z2.norm()) / 2
    assert abs(s[2].norm() - mid_norm) < 1e-4
    assert la.lerp(z1, z2, t)[2].norm() <= mid_norm + 1e-5


def test_kl_per_dim_and_active_units():
    mu = torch.zeros(100, 4)
    mu[:, 0] = torch.randn(100) * 2          # chỉ chiều 0 "hoạt động"
    lv = torch.zeros(100, 4)
    kl = la.kl_per_dim(mu, lv)
    assert kl.shape == (4,) and kl[0] > 1 and torch.allclose(kl[1:], torch.zeros(3))
    assert la.active_units(mu) == 1


def test_traversal_and_class_grids():
    m = VAE(1, 32, num_classes=10, latent_dim=8, conditional=True)
    x = torch.rand(1, 32, 32) * 2 - 1
    rows = la.latent_traversal(m, x, dims=[0, 3], steps=5, y=torch.tensor(2))
    assert len(rows) == 2 and rows[0].shape == (5, 1, 32, 32)
    assert la.class_grid(m, 3, "cpu").shape == (30, 1, 32, 32)
    assert la.class_swap(m, 2, "cpu").shape == (20, 1, 32, 32)


@pytest.mark.parametrize("name", ["vae", "cvae"])
def test_run_latent_analysis(trained, name):
    tmp, out, _ = trained
    stats = la.run_latent_analysis(out[name]["best_ckpt"], tmp / "latent" / name, device="cpu",
                                   max_n=60, n_traversal_dims=3, tsne=True, num_workers=0)
    figs = set(stats["figures"])
    assert {"kl_per_dim.png", "latent_pca.png", "latent_tsne.png",
            "interpolation_lerp_vs_slerp.png", "traversal.png"} <= figs
    assert ({"class_grid.png", "class_swap.png"} <= figs) == (name == "cvae")
    assert 0 <= stats["active_units"] <= 8 and len(stats["kl_per_dim_top"]) == 3


# --------------------------------------------------------------------------- #
class _FakeInception(nn.Module):
    def forward(self, x):
        return nn.functional.adaptive_avg_pool2d(x, 2).flatten(1)   # (B, 12)


class _FakeLPIPS:
    def __call__(self, a, b):
        return (a - b).abs().mean(dim=(1, 2, 3), keepdim=True)


def test_evaluate_vae(trained, monkeypatch):
    from src.evaluation import eval_vae, fid_score

    monkeypatch.setattr(fid_score, "InceptionV3FeatureExtractor", _FakeInception)
    tmp, out, real = trained
    for name in ("vae", "cvae"):
        r = eval_vae.evaluate_vae(out[name]["best_ckpt"], real_dir=real, n_fid=20, batch_size=8,
                                  device="cpu", num_workers=0, lpips_fn=_FakeLPIPS(),
                                  n_diversity=16, n_pairs=20, out_dir=tmp / "eval")
        for k in ("test_loss", "test_recon", "test_kl", "fid", "fid_recon", "num_params",
                  "images_per_sec", "lpips_diversity"):
            assert k in r, k
        assert np.isfinite(r["fid"]) and r["fid_n_images"] == 20
        assert (tmp / "eval" / f"{name}_eval.json").exists()
        assert (tmp / "eval" / f"{name}_benchmark.json").exists()


def test_recon_sampler_wraps_loader(trained):
    from src.evaluation.eval_vae import _ReconSampler
    from src.data import get_dataloader
    from src.training.train_vae import load_vae

    tmp, out, _ = trained
    model, _ = load_vae(out["vae"]["best_ckpt"])
    loader, _ = get_dataloader("custom", "test", batch_size=4, num_workers=0, shuffle=False,
                               data_root=tmp / "data", custom_subdir="fake", image_size=32)
    s = _ReconSampler(model, loader, "cpu")
    assert s.sample(7).shape == (7, 3, 32, 32)
    assert s.sample(30).shape == (30, 3, 32, 32)   # vượt quá tập test -> quay vòng
