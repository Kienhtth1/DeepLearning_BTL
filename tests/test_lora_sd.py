"""Offline unit tests for Classic Shui-mo SDXL LoRA pipeline, config, and Kaggle notebook parity."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.training.train_lora_sd import (
    BucketBatchSampler,
    ClassicShuiMoDataset,
    compute_min_snr_weights,
    compute_sdxl_bucket,
    cosine_warmup_lambda,
    create_comparison_grid,
    format_shuimo_prompt,
    load_strict_yaml,
    plot_lora_loss_curve,
    preprocess_sdxl_image,
    split_artwork_aware,
    train_lora_sd,
    validate_shuimo_metadata,
)
from src.utils import ROOT_DIR


def _save_dummy_image(path: Path, size: tuple[int, int] = (512, 512)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.randint(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _collect_leaf_keys(d: dict, prefix: str = "") -> list[str]:
    out: list[str] = []
    for k, v in d.items():
        full = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.extend(_collect_leaf_keys(v, full))
        else:
            out.append(full)
    return out


def test_lora_sd_yaml_strict_schema_and_sdxl_shuimo_values():
    cfg = load_strict_yaml(ROOT_DIR / "configs" / "lora_sd.yaml")

    assert cfg["project"]["name"] == "Classic_ShuiMo_LoRA"
    assert cfg["project"]["trigger_word"] == "classic_shuimo"
    assert cfg["project"]["seed"] == 42

    assert cfg["model"]["base_model_id"] == "stabilityai/stable-diffusion-xl-base-1.0"
    assert cfg["model"]["train_text_encoder"] is False
    assert cfg["model"]["vae_fp32_upcast"] is True

    assert cfg["lora"]["rank"] == 16
    assert cfg["lora"]["alpha"] == 8
    assert cfg["lora"]["dropout"] == 0.0
    assert cfg["lora"]["use_dora"] is True
    assert cfg["lora"]["target_modules"] == ["to_q", "to_k", "to_v", "to_out.0"]

    assert cfg["dataset"]["exclude_image_ids"] == ["CLAP_00415", "CLAP_01253", "CLAP_02707"]
    assert cfg["dataset"]["expected_accepted_count"] == 220
    assert cfg["dataset"]["expected_valid_count"] == 217
    assert cfg["dataset"]["train_ratio"] == 0.90
    assert cfg["dataset"]["val_ratio"] == 0.10
    assert cfg["dataset"]["subject_rebalance"]["enabled"] is True
    assert cfg["dataset"]["subject_rebalance"]["rare_subject_weight"] >= 1.5

    assert cfg["prior_preservation"]["enabled"] is True
    assert cfg["prior_preservation"]["num_prior_images"] >= 16
    assert cfg["prior_preservation"]["prior_loss_weight"] > 0.0

    assert cfg["preprocessing"]["resolution"] == 1024
    assert cfg["preprocessing"]["aspect_ratio_bucketing"] is True
    assert cfg["preprocessing"]["random_horizontal_flip"] is False

    assert cfg["training"]["train_batch_size"] == 1
    assert cfg["training"]["gradient_accumulation_steps"] == 1
    assert cfg["training"]["learning_rate"] == 3.5e-5
    assert cfg["training"]["optimizer"] == "adamw_8bit"
    assert cfg["training"]["lr_scheduler"] == "cosine"
    assert cfg["training"]["warmup_ratio"] == 0.08
    assert cfg["training"]["max_train_steps"] == 900
    assert cfg["training"]["caption_dropout_prob"] == 0.10
    assert cfg["training"]["mixed_precision"] == "fp16"
    assert cfg["training"]["gradient_checkpointing"] is True
    assert cfg["training"]["max_grad_norm"] == 1.0

    assert cfg["evaluation"]["auto_select_metric"] == "composite"
    assert len(cfg["evaluation"]["selection_prompts"]) >= 5

    assert cfg["output"]["final_lora_filename"] == "Classic_ShuiMo_LoRA.safetensors"

    prompts = cfg["evaluation"]["benchmark_prompts"]
    assert len(prompts) == 10
    for p in prompts:
        assert p.startswith("classic_shuimo,")
        assert p.lower().count("classic_shuimo") == 1


def test_strict_yaml_rejects_duplicate_keys(tmp_path: Path):
    bad_yaml = tmp_path / "dup.yaml"
    bad_yaml.write_text("project:\n  seed: 42\n  seed: 99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_strict_yaml(bad_yaml)


def test_sdxl_bucketing_preprocessing_and_bucket_sampler(tmp_path: Path):
    assert compute_sdxl_bucket(512, 512, 1024, 64, 512, 1536, True) == (1024, 1024)

    vert = compute_sdxl_bucket(600, 1200, 1024, 64, 512, 1536, True)
    assert vert[1] > vert[0] and vert[0] % 64 == 0 and vert[1] % 64 == 0

    horiz = compute_sdxl_bucket(1400, 600, 1024, 64, 512, 1536, True)
    assert horiz[0] > horiz[1] and horiz[0] % 64 == 0 and horiz[1] % 64 == 0

    img_p = tmp_path / "scroll.jpg"
    _save_dummy_image(img_p, size=(512, 512))
    tensor, orig_sz, crop_tl, tgt_sz = preprocess_sdxl_image(img_p, 1024, 1024, allow_upscale=True)
    assert tensor.shape == (3, 1024, 1024)
    assert orig_sz == (512, 512)
    assert crop_tl == (0, 0)
    assert tgt_sz == (1024, 1024)
    assert float(tensor.min()) >= -1.0001 and float(tensor.max()) <= 1.0001
    assert torch.isfinite(tensor).all()

    sampler = BucketBatchSampler([(1024, 1024), (704, 1408), (1024, 1024)], batch_size=2, shuffle=False)
    batches = list(sampler)
    assert len(batches) == 2
    assert sorted(len(b) for b in batches) == [1, 2]


def test_metadata_validation_exclusion_and_artwork_aware_split_synthetic(tmp_path: Path):
    cfg = load_strict_yaml(ROOT_DIR / "configs" / "lora_sd.yaml")
    ds_root = tmp_path / "synthetic_shuimo"
    rows = []
    # Create 10 synthetic pairs: 2 scroll pairs + 5 singletons + 1 manual-review excluded
    for i in range(1, 11):
        iid = f"CLAP_{i:05d}"
        fname = f"{100 + i}_res.jpg"
        _save_dummy_image(ds_root / "accepted" / "images" / fname, size=(512, 512))
        cap = f"classic_shuimo, traditional Chinese ink wash landscape number {i} with misty mountain peaks and pine trees."
        (ds_root / "normalized" / "captions").mkdir(parents=True, exist_ok=True)
        (ds_root / "normalized" / "captions" / f"{iid}.txt").write_text(cap + "\n", encoding="utf-8")
        rows.append({
            "image_id": iid,
            "original_filename": fname,
            "width": 512,
            "height": 512,
            "classification": "ACCEPT",
            "is_corrupted": False,
            "is_photograph": False,
            "duplicate_group_id": "NONE",
            "normalized_caption": cap,
            "caption_review_status": "NEEDS_MANUAL_REVIEW" if i == 10 else "PASS",
            "normalized_caption_path": f"CLAP_Classic_ShuiMo_Cleaned/normalized/captions/{iid}.txt",
        })

    (ds_root / "metadata").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ds_root / "metadata" / "caption_audit_metadata.csv", index=False)
    scroll_json = ds_root / "metadata" / "scroll_dedup_decisions.json"
    scroll_json.write_text(
        json.dumps({"groups": [{"scroll_group": "SCR_001", "kept_ids": ["CLAP_00001", "CLAP_00002"]}]}),
        encoding="utf-8",
    )

    cfg["dataset"]["exclude_image_ids"] = ["CLAP_00010"]
    cfg["dataset"]["expected_accepted_count"] = 10
    cfg["dataset"]["expected_valid_count"] = 9

    all_df, excl_df, ver_df, stats = validate_shuimo_metadata(ds_root, cfg)
    assert len(all_df) == 10
    assert excl_df["image_id"].tolist() == ["CLAP_00010"]
    assert len(ver_df) == 9
    assert stats["total_verified"] == 9

    manifest_df, train_df, val_df = split_artwork_aware(ver_df, scroll_groups_path=scroll_json, val_ratio=0.2, split_seed=42)
    assert len(train_df) + len(val_df) == 9
    assert set(train_df["artwork_group_id"]).isdisjoint(set(val_df["artwork_group_id"]))
    # Scroll pair CLAP_00001 and CLAP_00002 must land in the same split
    s1 = manifest_df.loc[manifest_df["image_id"] == "CLAP_00001", "split"].iloc[0]
    s2 = manifest_df.loc[manifest_df["image_id"] == "CLAP_00002", "split"].iloc[0]
    assert s1 == s2

    ds = ClassicShuiMoDataset(train_df)
    item = ds[0]
    assert item["pixel_values"].shape == (3, 1024, 1024)
    assert item["caption"].startswith("classic_shuimo,")


def test_real_clap_shuimo_dataset_preflight_if_present(tmp_path: Path):
    real_root = ROOT_DIR / "CLAP_Classic_ShuiMo_Cleaned"
    if not (real_root / "metadata" / "caption_audit_metadata.csv").is_file():
        pytest.skip("Real CLAP_Classic_ShuiMo_Cleaned dataset not present.")

    cfg = load_strict_yaml(ROOT_DIR / "configs" / "lora_sd.yaml")
    result = train_lora_sd(cfg, dataset_root=real_root, output_dir=tmp_path / "preflight_out", preflight_only=True)
    assert result["status"] == "preflight_passed"
    assert result["total_accepted"] == 220
    assert result["total_excluded"] == 3
    assert result["excluded_ids"] == ["CLAP_00415", "CLAP_01253", "CLAP_02707"]
    assert result["total_verified"] == 217
    assert result["train_images"] + result["val_images"] == 217
    assert (tmp_path / "preflight_out" / "dataset_manifest.csv").is_file()
    assert (tmp_path / "preflight_out" / "training_config.yaml").is_file()


def test_min_snr_cosine_prompt_formatting_and_plots(tmp_path: Path):
    class _DummyScheduler:
        alphas_cumprod = torch.linspace(0.99, 0.01, 1000)

        class config:
            prediction_type = "epsilon"

    w = compute_min_snr_weights(_DummyScheduler(), torch.tensor([0, 500, 999]), snr_gamma=5.0)
    assert w.shape == (3,)
    assert torch.all(w > 0) and torch.all(w <= 1.0001)

    assert cosine_warmup_lambda(0, warmup_steps=10, max_steps=100) == pytest.approx(0.1)
    assert cosine_warmup_lambda(9, warmup_steps=10, max_steps=100) == pytest.approx(1.0)
    assert cosine_warmup_lambda(100, warmup_steps=10, max_steps=100) == pytest.approx(0.0)

    p1 = format_shuimo_prompt("misty mountain cliffs and pine trees")
    assert p1.startswith("classic_shuimo,") and p1.count("classic_shuimo") == 1
    p2 = format_shuimo_prompt("classic_shuimo, misty river with classic_shuimo boat")
    assert p2.startswith("classic_shuimo,") and p2.count("classic_shuimo") == 1

    train_hist = [{"step": s, "train_loss": 0.25 / (1.0 + 0.03 * s)} for s in range(1, 31)]
    val_hist = [{"step": 15, "val_loss": 0.14}, {"step": 30, "val_loss": 0.11}]
    curve_p = plot_lora_loss_curve(train_hist, tmp_path / "loss_curve.png", val_history=val_hist)
    assert curve_p.is_file()

    base_imgs = [Image.new("RGB", (128, 128), color=(190, 190, 190)) for _ in range(2)]
    lora_imgs = [Image.new("RGB", (128, 128), color=(130, 130, 130)) for _ in range(2)]
    prompts = ["classic_shuimo, misty mountain temple", "classic_shuimo, lone fisherman in boat"]
    grid_p = create_comparison_grid(base_imgs, lora_imgs, prompts, tmp_path / "compare.png")
    assert grid_p.is_file()


def test_kaggle_notebook_valid_json_syntax_and_full_yaml_parity():
    cfg = load_strict_yaml(ROOT_DIR / "configs" / "lora_sd.yaml")
    nb_path = ROOT_DIR / "notebooks" / "04b_lora_sd.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 6
    assert "RUN_TRAINING =" in code_cells[0].source

    all_src = "\n\n".join(c.source for c in code_cells)
    for idx, c in enumerate(code_cells, 1):
        ast.parse(c.source, filename=f"04b_lora_sd_cell_{idx:02d}")

    low_src = all_src.lower()
    for stale in [
        "dongho",
        "tranh_dan_gian",
        "sd-vae-ft-mse",
        "stable-diffusion-v1-5",
        "donghostyledataset",
        "lora_sd_v2",
        "04d_lora_sd",
    ]:
        assert stale not in low_src, f"Stale reference found in 04b_lora_sd.ipynb: {stale}"

    for required_token in ["configs/lora_sd.yaml", "load_strict_yaml", "train_lora_sd", "generate_eval_comparison"]:
        assert required_token in all_src, f"Expected notebook to invoke {required_token}"

    trainer_src = (ROOT_DIR / "src" / "training" / "train_lora_sd.py").read_text(encoding="utf-8")
    combined_src = all_src + "\n" + trainer_src
    unused = [
        lk
        for lk in _collect_leaf_keys(cfg)
        if f'"{lk.split(".")[-1]}"' not in combined_src and f"'{lk.split('.')[-1]}'" not in combined_src
    ]
    assert not unused, f"YAML keys not consumed by 04b_lora_sd.ipynb or train_lora_sd.py: {unused}"
