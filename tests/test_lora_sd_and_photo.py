"""Offline unit tests for Classic Shui-mo LoRA (DoRA + Anti-Overfit) and Photo-to-Shui-mo converter."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src.inference.photo_to_shuimo import (
    DEFAULT_PHOTO_PROMPT,
    build_photo_shuimo_prompt,
    extract_canny_edges,
    fit_photo_to_sdxl_size,
    prepare_xuan_paper_prewash,
)
from src.training.train_lora_sd import (
    WeightedBucketBatchSampler,
    compute_subject_sample_weights,
    load_extra_shuimo_pairs,
    load_strict_yaml,
    plot_checkpoint_quality_chart,
    select_best_checkpoint_composite,
    strip_trigger_for_clip,
)
from src.utils import ROOT_DIR


def test_lora_sd_dora_yaml_and_notebook_valid():
    cfg = load_strict_yaml(ROOT_DIR / "configs" / "lora_sd.yaml")
    assert cfg["project"]["name"] == "Classic_ShuiMo_LoRA"
    assert cfg["lora"]["use_dora"] is True
    assert cfg["lora"]["dropout"] == 0.0
    assert cfg["dataset"]["subject_rebalance"]["enabled"] is True
    assert cfg["dataset"]["subject_rebalance"]["rare_subject_weight"] >= 1.5
    assert cfg["prior_preservation"]["enabled"] is True
    assert cfg["prior_preservation"]["num_prior_images"] >= 16
    assert cfg["prior_preservation"]["prior_loss_weight"] > 0.0
    assert cfg["training"]["caption_dropout_prob"] > 0.0
    assert cfg["evaluation"]["auto_select_metric"] == "composite"
    assert len(cfg["evaluation"]["selection_prompts"]) >= 5

    nb_path = ROOT_DIR / "notebooks" / "04b_lora_sd.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 6
    for idx, cell in enumerate(code_cells, 1):
        ast.parse(cell.source, filename=f"04b_cell_{idx:02d}")


def test_subject_rebalance_and_weighted_bucket_sampler():
    captions = [
        "classic_shuimo, rugged misty mountain cliffs and pine trees",
        "classic_shuimo, ancient wooden temple perched on a cliff",
        "classic_shuimo, solitary scholar sitting under pine trees beside a stream",
        "classic_shuimo, layered rocky mountain peaks in drifting mist",
    ]
    weights, summary = compute_subject_sample_weights(captions, rare_weight=2.0)
    assert weights == [1.0, 2.0, 2.0, 1.0]
    assert summary["rare_subject_samples"] == 2
    assert summary["common_landscape_samples"] == 2

    buckets = [(1024, 1024), (1024, 1024), (896, 1152), (1024, 1024)]
    sampler = WeightedBucketBatchSampler(
        buckets=buckets,
        sample_weights=weights,
        batch_size=1,
        shuffle=False,
        generator=torch.Generator().manual_seed(42),
    )
    batches = [b[0] for b in sampler]
    # Rare indices 1 and 2 appear twice each; common indices 0 and 3 appear once each
    assert batches.count(1) == 2
    assert batches.count(2) == 2
    assert batches.count(0) == 1
    assert batches.count(3) == 1


def test_load_extra_shuimo_pairs(tmp_path: Path):
    extra_dir = tmp_path / "extra_subjects"
    extra_dir.mkdir(parents=True)
    Image.new("RGB", (600, 900), color=(180, 175, 165)).save(extra_dir / "crane_scroll.png")
    (extra_dir / "crane_scroll.txt").write_text(
        "traditional Chinese ink wash painting of two white cranes over misty pines",
        encoding="utf-8",
    )
    # Image without caption should be safely skipped
    Image.new("RGB", (512, 512), color=(120, 120, 120)).save(extra_dir / "orphan.jpg")

    prep_cfg = {
        "resolution": 1024,
        "aspect_ratio_bucketing": True,
        "bucket_step": 64,
        "bucket_min_dim": 512,
        "bucket_max_dim": 1536,
    }
    df = load_extra_shuimo_pairs([extra_dir], trigger="classic_shuimo", prep_cfg=prep_cfg)
    assert len(df) == 1
    assert df.loc[0, "caption"].startswith("classic_shuimo,")
    assert int(df.loc[0, "bucket_h"]) > int(df.loc[0, "bucket_w"])


def test_composite_checkpoint_selector_catches_overfitting(tmp_path: Path):
    assert strip_trigger_for_clip("classic_shuimo, ancient temple on misty mountain") == "ancient temple on misty mountain"

    # Simulate overfitting scenario: step_0900 has higher style similarity (more mountain ink)
    # but drops >10% in CLIP prompt adherence (lost temple/scholar) -> must select step_0300!
    candidates = [
        {"checkpoint": "step_0150", "clip_prompt_score": 0.315, "style_similarity": 0.680},
        {"checkpoint": "step_0300", "clip_prompt_score": 0.310, "style_similarity": 0.785},
        {"checkpoint": "step_0600", "clip_prompt_score": 0.282, "style_similarity": 0.805},
        {"checkpoint": "step_0900", "clip_prompt_score": 0.255, "style_similarity": 0.820},
    ]
    best, enriched = select_best_checkpoint_composite(
        candidates,
        prompt_weight=0.55,
        style_weight=0.45,
        base_prompt_score=0.320,
        min_prompt_retention=0.92,
    )
    assert best == "step_0300"
    by_name = {r["checkpoint"]: r for r in enriched}
    assert by_name["step_0900"]["overfit_flagged"] is True
    assert by_name["step_0300"]["overfit_flagged"] is False

    chart_path = plot_checkpoint_quality_chart(
        enriched,
        tmp_path / "checkpoint_selection_chart.png",
        base_metrics={"clip_prompt_score": 0.320, "style_similarity": 0.610},
    )
    assert chart_path.is_file()


def test_photo_to_shuimo_preprocessing_and_hf_space_syntax():
    # Create a synthetic photo with strong geometric structure (temple roof + mountain silhouette)
    photo = Image.new("RGB", (1400, 900), color=(90, 160, 235))  # bright blue sky
    draw = ImageDraw.Draw(photo)
    draw.polygon([(100, 900), (500, 250), (950, 900)], fill=(35, 90, 45))  # dark green mountain
    draw.rectangle([(520, 480), (760, 740)], fill=(150, 40, 35))  # red pagoda body

    fitted = fit_photo_to_sdxl_size(photo)
    assert fitted.size[0] > fitted.size[1]
    assert fitted.size[0] % 64 == 0 and fitted.size[1] % 64 == 0

    edges = extract_canny_edges(fitted)
    assert edges.size == fitted.size
    assert edges.mode == "RGB"
    edge_arr = np.asarray(edges)
    # Must actually detect contours between sky, mountain, and pagoda
    assert int((edge_arr > 200).sum()) > 500

    prewashed = prepare_xuan_paper_prewash(fitted, ink_wash_blend=0.75)
    assert prewashed.size == fitted.size
    assert prewashed.mode == "RGB"
    # Bright blue sky (R=90, B=235) should be neutralized toward warm Xuan paper (R >= B)
    sky_px = np.asarray(prewashed)[20, 20]
    assert int(sky_px[0]) >= int(sky_px[2]) - 10

    assert build_photo_shuimo_prompt("") == DEFAULT_PHOTO_PROMPT
    p_custom = build_photo_shuimo_prompt("One Pillar Pagoda over a lotus pond")
    assert p_custom.startswith("classic_shuimo,")
    assert "One Pillar Pagoda" in p_custom
    assert "ink wash" in p_custom.lower()

    # Validate hf_space/app.py syntax cleanly
    hf_app = ROOT_DIR / "hf_space" / "app.py"
    ast.parse(hf_app.read_text(encoding="utf-8"), filename=str(hf_app))
