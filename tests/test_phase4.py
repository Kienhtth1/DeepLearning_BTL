"""Kiểm thử Phase 4: eval_gan (benchmark DCGAN/CDCGAN) và compare_all (tổng hợp 5 mô hình)."""
import json
import shutil

import pytest
import torch

from src.evaluation import compare_all
from src.utils import ROOT_DIR


class _FakeLPIPS:
    def __call__(self, a, b):
        return (a - b).abs().mean(dim=(1, 2, 3), keepdim=True)


def test_eval_gan_dcgan_and_cdcgan(tmp_path, monkeypatch):
    from src.evaluation.eval_gan import evaluate_gan
    from src.models.cdcgan import ConditionalDCGAN
    from src.models.dcgan import DCGAN
    from src.evaluation import eval_gan, fid_score

    # Không tải Inception hay dùng dữ liệu cá nhân trong unit test.
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs/fid_results.json").write_text(
        json.dumps([{"model": "dcgan", "fid": 999, "n_samples": 10000}]), encoding="utf-8"
    )
    monkeypatch.setattr(eval_gan, "ROOT_DIR", tmp_path)
    shutil.copytree(ROOT_DIR / "configs", tmp_path / "configs")

    def measure(model, real, *, n_samples, batch_size, device, cache_real_stats):
        assert isinstance(model, cls) and not model.training
        assert real.name == "fid_real" and batch_size == 8 and n_samples == 16
        assert model.sample(n=2, device=device).shape == (2, 1, 32, 32)
        return 12.345

    monkeypatch.setattr(fid_score, "evaluate_model_fid", measure)

    for name, cls, cfg in [
        ("dcgan", DCGAN, dict(channels=1, image_size=32, num_classes=10, latent_dim=16, ngf=8, ndf=8)),
        ("cdcgan", ConditionalDCGAN, dict(channels=1, image_size=32, num_classes=10, latent_dim=16,
                                          embed_dim=8, ngf=8, ndf=8)),
    ]:
        m = cls(**cfg)
        ckpt = tmp_path / f"{name}_best.pth"
        torch.save({"model_state_dict": m.state_dict(), "model_config": cfg}, ckpt)
        r = evaluate_gan(name, ckpt, n_fid=16, batch_size=8, n_speed=16, n_diversity=16, n_pairs=20,
                         device="cpu", lpips_fn=_FakeLPIPS(), out_dir=tmp_path)
        assert r["fid"] == 12.345 and r["fid_n_images"] == 16
        assert r["images_per_sec"] > 0 and r["lpips_diversity"] >= 0
        assert r["generator_params"] < r["num_params"]
        assert (tmp_path / f"{name}_eval.json").exists() and (tmp_path / f"{name}_benchmark.json").exists()


def test_compare_all_on_repo_outputs(tmp_path):
    out = tmp_path / "outputs"
    source = ROOT_DIR / "outputs"
    for pattern in ("*.json", "samples/*/sample_epoch_*.png", "latent/*/class_grid.png",
                    "conditional/class_consistency.json"):
        for path in source.glob(pattern):
            dest = out / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    rows = compare_all.run(out)
    by = {r["key"]: r for r in rows}
    assert set(by) == {"vae", "cvae", "dcgan", "cdcgan", "ddpm"}
    assert all(r.get("fid") for r in rows)
    assert by["ddpm"]["fid"] < by["vae"]["fid"]
    for f in ["summary.csv", "summary.md", "summary.json", "fid_bar.png", "quality_vs_speed.png",
              "quality_vs_diversity.png", "cost.png", "samples_side_by_side.png", "conditional_side_by_side.png"]:
        assert (out / "comparison" / f).exists(), f
    assert len(json.loads((out / "comparison" / "summary.json").read_text(encoding="utf-8"))) == 5


def test_report_table_protocol():
    rows = compare_all.collect(ROOT_DIR / "outputs")
    table = compare_all.report_table(rows).splitlines()
    assert len(table) == 7
    assert [line.split("|")[1].strip() for line in table[2:]] == [
        "VAE", "CVAE", "DCGAN", "cDCGAN", "DDPM"
    ]
    for line, r in zip(table[2:], rows):
        cells = [v.strip() for v in line.split("|")[1:-1]]
        assert len(cells) == 9
        assert int(cells[5].replace(".", "")) <= int(cells[6].replace(".", ""))
        assert float(cells[8].replace(",", ".")) == pytest.approx(r["total_time_sec"] / 60, abs=0.005)
    rows[0]["lpips_n_pairs"] = 20
    with pytest.raises(ValueError, match="LPIPS"):
        compare_all.report_table(rows)
    rows[0]["fid_n_images"] = 32
    with pytest.raises(ValueError, match="FID"):
        compare_all.report_table(rows)


def test_compare_does_not_mix_partial_fid_results(tmp_path):
    (tmp_path / "fid_results.json").write_text(
        '[{"model":"dcgan","fid":99,"n_samples":32}]', encoding="utf-8"
    )
    assert all("fid" not in row for row in compare_all.collect(tmp_path))


def test_conditional_scores_from_confusion_matrix():
    from src.evaluation.eval_conditional import score

    # Hai ảnh mỗi lớp, trong đó lớp 0 có một ảnh được dự đoán là lớp 1.
    labels = torch.arange(10).repeat_interleave(2)
    images = torch.eye(10)[labels].reshape(20, 10, 1, 1)
    images[0] = images[2]
    result = score(torch.nn.Flatten(), [(images, labels)], "cpu")
    assert result["overall_acc"] == 95.0
    assert result["per_class_acc"] == [50.0] + [100.0] * 9
    assert result["confusion_matrix"][0][:2] == [1, 1]
