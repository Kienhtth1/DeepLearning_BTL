"""Unit tests offline cho module LoRA Stable Diffusion (không tải model từ HuggingFace)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.training.train_lora_sd import (
    AspectRatioBucketBatchSampler,
    DongHoStyleDataset,
    _apply_lora_scale,
    _compute_min_snr_weights,
    create_comparison_grid,
    plot_lora_loss_curve,
)
from src.utils import ROOT_DIR, load_config


def _save_dummy_image(path: Path, size: tuple[int, int] = (128, 96)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.randint(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_lora_sd_config_loads_and_has_required_fields():
    cfg = load_config(ROOT_DIR / "configs" / "lora_sd.yaml")

    assert cfg["seed"] == 42
    assert cfg["model"]["name"] == "lora_sd"
    assert cfg["model"]["pretrained_model"] == "stable-diffusion-v1-5/stable-diffusion-v1-5"
    assert cfg["data"]["name"] == "custom"
    assert cfg["data"]["custom_subdir"] == "tranh_dan_gian"
    assert cfg["data"]["resolution"] == 512

    assert cfg["lora"]["rank"] == 8
    assert cfg["lora"]["alpha"] == 8
    assert cfg["lora"]["target_modules"] == ["to_q", "to_k", "to_v", "to_out.0"]

    assert cfg["train"]["mixed_precision"] == "fp16"
    assert cfg["train"]["max_train_steps"] == 400
    assert cfg["train"]["min_snr_gamma"] == 5.0
    assert cfg["data"]["resize_mode"] == "bucket"
    assert len(cfg["prompt"]["eval_prompts"]) == 4
    assert cfg["inference"]["num_inference_steps"] == 30
    assert cfg["inference"]["lora_scale"] == 0.75


def test_dong_ho_dataset_supports_subfolder_and_filters_invalid_files(tmp_path: Path):
    data_root = tmp_path / "tranh_dan_gian"
    for i in range(4):
        _save_dummy_image(data_root / "dong_ho" / f"tranh_{i}.jpg", size=(160, 120))

    # Thêm file lỗi / không phải ảnh / quá nhỏ để kiểm tra lọc an toàn.
    (data_root / "dong_ho" / "broken.jpg").write_bytes(b"not an image")
    (data_root / "dong_ho" / "notes.txt").write_text("metadata", encoding="utf-8")
    _save_dummy_image(data_root / "dong_ho" / "tiny.png", size=(16, 16))

    ds = DongHoStyleDataset(
        root=data_root,
        prompt="dongho style test prompt",
        resolution=512,
        center_crop=True,
        random_flip=True,
    )

    assert len(ds) == 4
    sample = ds[0]
    tensor = sample["pixel_values"]
    assert sample["prompt"] == "dongho style test prompt"
    assert tensor.shape == (3, 512, 512)
    assert tensor.min().item() >= -1.0001
    assert tensor.max().item() <= 1.0001


def test_dong_ho_dataset_supports_flat_directory(tmp_path: Path):
    flat_root = tmp_path / "dong-ho-flat"
    for i in range(3):
        _save_dummy_image(flat_root / f"img_{i}.png", size=(100, 140))
    (flat_root / "corrupt.png").write_bytes(b"corrupt")
    (flat_root / "readme.md").write_text("ignore", encoding="utf-8")

    ds = DongHoStyleDataset(
        root=flat_root,
        prompt="dongho flat prompt",
        resolution=512,
        center_crop=True,
        random_flip=False,
    )

    assert len(ds) == 3
    item = ds[1]
    assert item["pixel_values"].shape == (3, 512, 512)
    assert item["pixel_values"].min().item() >= -1.0001
    assert item["pixel_values"].max().item() <= 1.0001


def test_plot_lora_loss_curve_and_comparison_grid_create_valid_images(tmp_path: Path):
    history = [
        {"step": s, "loss": 0.25 / (1.0 + 0.05 * s), "lr": 1e-4, "elapsed_sec": float(s)}
        for s in range(1, 31)
    ]
    curve_path = plot_lora_loss_curve(history, tmp_path / "outputs" / "lora_sd_loss_curve.png", ma_window=10)
    assert curve_path.is_file()
    with Image.open(curve_path) as im:
        assert im.size[0] > 0 and im.size[1] > 0

    base_imgs = [Image.new("RGB", (128, 128), color=(180, 180, 180)) for _ in range(2)]
    lora_imgs = [Image.new("RGB", (128, 128), color=(210, 160, 90)) for _ in range(2)]
    prompts = [
        "dongho style, a rooster and hens in a village yard",
        "dongho style, a fat cat sitting near lotus flowers",
    ]
    grid_path = create_comparison_grid(
        base_images=base_imgs,
        lora_images=lora_imgs,
        prompts=prompts,
        save_path=tmp_path / "outputs" / "samples" / "lora_sd" / "base_vs_lora.png",
    )
    assert grid_path.is_file()
    with Image.open(grid_path) as im:
        assert im.size[0] > 0 and im.size[1] > 0


def test_dong_ho_dataset_per_image_captions_exclude_and_bucketing(tmp_path: Path):
    data_root = tmp_path / "tranh_dan_gian"
    sub = data_root / "dong_ho"
    _save_dummy_image(sub / "landscape_buffalo.jpg", size=(640, 395))
    (sub / "landscape_buffalo.txt").write_text("dongho style, buffalo resting", encoding="utf-8")

    _save_dummy_image(sub / "portrait_carp.jpg", size=(500, 992))
    _save_dummy_image(sub / "duplicate_skip.jpg", size=(512, 512))

    manifest = tmp_path / "captions.json"
    manifest.write_text(
        json.dumps({
            "exclude": ["duplicate_skip.jpg"],
            "captions": {"portrait_carp.jpg": "dongho style, carp looking at moon"},
        }),
        encoding="utf-8",
    )

    ds = DongHoStyleDataset(
        root=data_root,
        prompt="fallback prompt",
        resolution=512,
        center_crop=False,
        resize_mode="bucket",
        random_flip=False,
        captions_file=manifest,
    )

    assert len(ds) == 2
    assert ds.prompts == ["dongho style, buffalo resting", "dongho style, carp looking at moon"]

    # Bucket phải giữ tỉ lệ ngang cho buffalo và dọc cho carp, chia hết cho 64
    item_buf = ds[0]
    item_carp = ds[1]
    assert item_buf["pixel_values"].shape[2] > item_buf["pixel_values"].shape[1]
    assert item_carp["pixel_values"].shape[1] > item_carp["pixel_values"].shape[2]
    assert item_buf["pixel_values"].shape[1] % 64 == 0
    assert item_buf["pixel_values"].shape[2] % 64 == 0

    sampler = AspectRatioBucketBatchSampler(ds.bucket_sizes, batch_size=2, shuffle=False)
    batches = list(sampler)
    assert len(batches) == 2


def test_dong_ho_dataset_pad_mode_and_min_snr_and_lora_scale(tmp_path: Path):
    _save_dummy_image(tmp_path / "wide.png", size=(640, 384))
    ds = DongHoStyleDataset(
        root=tmp_path,
        prompt="fallback",
        resolution=512,
        center_crop=False,
        resize_mode="pad",
        random_flip=False,
    )
    assert ds[0]["pixel_values"].shape == (3, 512, 512)

    class _DummyScheduler:
        alphas_cumprod = torch.linspace(0.99, 0.01, 1000)

        class config:
            prediction_type = "epsilon"

    weights = _compute_min_snr_weights(_DummyScheduler(), torch.tensor([0, 500, 999]), snr_gamma=5.0)
    assert weights.shape == (3,)
    assert torch.all(weights > 0) and torch.all(weights <= 1.0001)

    class _DummyLora(nn.Module):
        def __init__(self):
            super().__init__()
            self.scaling = {"default": 2.0}

    m = _DummyLora()
    _apply_lora_scale(m, 0.75)
    assert abs(m.scaling["default"] - 1.5) < 1e-6
