"""Kiểm thử Phase 4: eval_gan (benchmark DCGAN/CDCGAN) và compare_all (tổng hợp 5 mô hình)."""
import json
import shutil
from pathlib import Path

import torch

from src.evaluation import compare_all
from src.utils import ROOT_DIR


class _FakeLPIPS:
    def __call__(self, a, b):
        return (a - b).abs().mean(dim=(1, 2, 3), keepdim=True)


def test_eval_gan_dcgan_and_cdcgan(tmp_path):
    from src.evaluation.eval_gan import evaluate_gan
    from src.models.cdcgan import ConditionalDCGAN
    from src.models.dcgan import DCGAN

    for name, cls, cfg in [
        ("dcgan", DCGAN, dict(channels=1, image_size=32, num_classes=10, latent_dim=16, ngf=8, ndf=8)),
        ("cdcgan", ConditionalDCGAN, dict(channels=1, image_size=32, num_classes=10, latent_dim=16,
                                          embed_dim=8, ngf=8, ndf=8)),
    ]:
        m = cls(**cfg)
        ckpt = tmp_path / f"{name}_best.pth"
        torch.save({"model_state_dict": m.state_dict(), "model_config": cfg}, ckpt)
        r = evaluate_gan(name, ckpt, batch_size=8, n_speed=16, n_diversity=16, n_pairs=20,
                         device="cpu", lpips_fn=_FakeLPIPS(), out_dir=tmp_path)
        assert r["fid"] > 0 and r["fid_n_images"] == 10000          # lấy từ outputs/fid_results.json
        assert r["images_per_sec"] > 0 and r["lpips_diversity"] >= 0
        assert r["generator_params"] < r["num_params"]
        assert (tmp_path / f"{name}_eval.json").exists() and (tmp_path / f"{name}_benchmark.json").exists()


def test_compare_all_on_repo_outputs(tmp_path):
    out = tmp_path / "outputs"
    shutil.copytree(ROOT_DIR / "outputs", out, ignore=shutil.ignore_patterns("comparison"))
    rows = compare_all.run(out)
    by = {r["key"]: r for r in rows}
    assert set(by) == {"vae", "cvae", "dcgan", "cdcgan", "ddpm"}
    assert all(r.get("fid") for r in rows)
    assert by["ddpm"]["fid"] < by["vae"]["fid"]
    for f in ["summary.csv", "summary.md", "summary.json", "fid_bar.png", "quality_vs_speed.png",
              "quality_vs_diversity.png", "cost.png", "samples_side_by_side.png", "conditional_side_by_side.png"]:
        assert (out / "comparison" / f).exists(), f
    assert len(json.load(open(out / "comparison" / "summary.json"))) == 5
