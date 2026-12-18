"""Classic Shui-mo Style LoRA Training & Evaluation Module — SDXL Base 1.0.

Synchronized 1-to-1 with:
  - configs/lora_sd.yaml
  - notebooks/04b_lora_sd.ipynb

Usage examples:
  # Local dry-run preflight validation (no model download, no training):
  python -m src.training.train_lora_sd --config configs/lora_sd.yaml --preflight-only

  # Full SDXL LoRA training on a >= 14.5 GB CUDA GPU (e.g., Kaggle T4 16 GB):
  python -m src.training.train_lora_sd --config configs/lora_sd.yaml

  # Evaluate an exported Classic_ShuiMo_LoRA.safetensors against Base SDXL 1.0:
  python -m src.training.train_lora_sd --config configs/lora_sd.yaml --eval-only \\
      --lora-path outputs/Classic_ShuiMo_LoRA/Classic_ShuiMo_LoRA.safetensors
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import re
import shutil
import textwrap
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

from src.utils import ROOT_DIR, get_device, set_seed


# ==============================================================================
# Strict YAML Loading & Path Resolution
# ==============================================================================
class StrictUniqueKeyLoader(yaml.SafeLoader):
    """YAML SafeLoader that raises ValueError if any duplicate mapping key exists."""


def _construct_unique_mapping(loader: yaml.Loader, node: yaml.Node, deep: bool = False) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key detected: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


StrictUniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def resolve_project_path(path: str | Path) -> Path:
    """Resolve relative paths against repository ROOT_DIR."""
    p = Path(path)
    return p if p.is_absolute() else ROOT_DIR / p


def load_strict_yaml(path: str | Path) -> dict[str, Any]:
    """Load lora_sd.yaml strictly (rejecting duplicate keys) and validate required SDXL fields."""
    resolved = resolve_project_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"YAML config not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        cfg = yaml.load(fh, Loader=StrictUniqueKeyLoader) or {}

    required_sections = [
        "project", "model", "lora", "dataset", "preprocessing", "training", "memory", "evaluation", "output"
    ]
    missing = [s for s in required_sections if s not in cfg]
    if missing:
        raise ValueError(f"Missing required YAML sections: {missing}")
    return cfg


# ==============================================================================
# Prompt Formatting, Bucketing & SDXL Preprocessing
# ==============================================================================
def format_shuimo_prompt(text: str, trigger: str = "classic_shuimo") -> str:
    """Ensure a prompt starts cleanly with the single lowercase global trigger word."""
    clean = " ".join((text or "").strip().split())
    if not clean:
        return f"{trigger}, traditional Chinese ink wash landscape"
    low = clean.lower()
    trig = trigger.strip().lower()
    if low.startswith(f"{trig},"):
        body = clean[len(trig) + 1 :].strip()
        # Strip any accidental repeated occurrences of trigger in body
        body_clean = " ".join(w for w in body.split() if w.strip(",.;:").lower() != trig)
        return f"{trig}, {body_clean}".strip()
    body_clean = " ".join(w for w in clean.split() if w.strip(",.;:").lower() != trig)
    return f"{trig}, {body_clean}".strip()


def compute_sdxl_bucket(
    orig_w: int,
    orig_h: int,
    base_resolution: int = 1024,
    step: int = 64,
    min_dim: int = 512,
    max_dim: int = 1536,
    use_bucketing: bool = True,
) -> tuple[int, int]:
    """Select the closest 64-divisible (bucket_w, bucket_h) near base_resolution^2 preserving aspect ratio."""
    if not use_bucketing or orig_w <= 0 or orig_h <= 0 or orig_w == orig_h:
        return base_resolution, base_resolution

    target_area = base_resolution * base_resolution
    orig_ratio = orig_w / orig_h
    best_pair = (base_resolution, base_resolution)
    best_score: tuple[float, float] = (float("inf"), float("inf"))

    for bw in range(min_dim, max_dim + 1, step):
        for bh in range(min_dim, max_dim + 1, step):
            area = bw * bh
            if area < int(target_area * 0.80) or area > int(target_area * 1.10):
                continue
            ratio_err = abs(math.log(orig_ratio) - math.log(bw / bh))
            area_err = abs(area - target_area) / target_area
            score = (ratio_err, area_err)
            if score < best_score:
                best_score = score
                best_pair = (bw, bh)
    return best_pair


def preprocess_sdxl_image(
    img_path: str | Path,
    bucket_w: int,
    bucket_h: int,
    allow_upscale: bool = True,
    horizontal_flip: bool = False,
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Aspect-preserving Lanczos resize + minimal cover fit to exact SDXL bucket, normalized to [-1, 1].

    Returns:
      - tensor: float32 CHW tensor in [-1, 1]
      - original_size: (orig_h, orig_w)
      - crop_top_left: (crop_top, crop_left)
      - target_size: (bucket_h, bucket_w)
    """
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        scale = max(bucket_w / orig_w, bucket_h / orig_h)
        if not allow_upscale:
            scale = min(scale, 1.0)
        new_w = max(bucket_w, int(round(orig_w * scale)))
        new_h = max(bucket_h, int(round(orig_h * scale)))
        resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

        crop_left = (new_w - bucket_w) // 2
        crop_top = (new_h - bucket_h) // 2
        fitted = resized.crop((crop_left, crop_top, crop_left + bucket_w, crop_top + bucket_h))
        if horizontal_flip:
            fitted = fitted.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        arr = np.asarray(fitted, dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return tensor, (orig_h, orig_w), (crop_top, crop_left), (bucket_h, bucket_w)


class BucketBatchSampler:
    """Groups dataset indices with identical (bucket_w, bucket_h) so batch_size > 1 never collides."""

    def __init__(
        self,
        buckets: Sequence[tuple[int, int]],
        batch_size: int,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ):
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        self.generator = generator
        self.groups: dict[tuple[int, int], list[int]] = {}
        for idx, b in enumerate(buckets):
            self.groups.setdefault(tuple(b), []).append(idx)

    def __iter__(self):
        batches: list[list[int]] = []
        for idxs in self.groups.values():
            perm = list(idxs)
            if self.shuffle and len(perm) > 1:
                order = torch.randperm(len(perm), generator=self.generator).tolist()
                perm = [perm[i] for i in order]
            for start in range(0, len(perm), self.batch_size):
                batches.append(perm[start : start + self.batch_size])
        if self.shuffle and len(batches) > 1:
            order = torch.randperm(len(batches), generator=self.generator).tolist()
            batches = [batches[i] for i in order]
        yield from batches

    def __len__(self) -> int:
        return sum(math.ceil(len(v) / self.batch_size) for v in self.groups.values())


DEFAULT_RARE_SUBJECT_KEYWORDS: tuple[str, ...] = (
    "temple",
    "pagoda",
    "pavilion",
    "monastery",
    "shrine",
    "boat",
    "fisherman",
    "bridge",
    "scholar",
    "figure",
    "person",
    "monk",
    "traveler",
    "crane",
    "bird",
    "village",
    "house",
    "hut",
    "dwelling",
    "courtyard",
    "waterfall",
    "bamboo",
    "snow",
    "winter",
)


def compute_subject_sample_weights(
    captions: Sequence[str],
    rare_keywords: Sequence[str] = DEFAULT_RARE_SUBJECT_KEYWORDS,
    rare_weight: float = 2.0,
) -> tuple[list[float], dict[str, Any]]:
    """Assign higher sampling weight to captions containing underrepresented non-cliff subjects."""
    eff_weight = max(1.0, float(rare_weight))
    kw_patterns = [re.compile(rf"\b{re.escape(k.strip().lower())}\w*\b") for k in rare_keywords if k.strip()]
    weights: list[float] = []
    rare_count = 0
    matched_terms: Counter[str] = Counter()

    for cap in captions:
        low = str(cap or "").lower()
        hits = [kw for kw, pat in zip(rare_keywords, kw_patterns) if pat.search(low)]
        if hits:
            weights.append(eff_weight)
            rare_count += 1
            for h in hits:
                matched_terms[h] += 1
        else:
            weights.append(1.0)

    total = len(captions)
    summary = {
        "total_samples": total,
        "rare_subject_samples": rare_count,
        "common_landscape_samples": total - rare_count,
        "rare_weight": eff_weight,
        "top_rare_terms": dict(matched_terms.most_common(10)),
    }
    return weights, summary


class WeightedBucketBatchSampler:
    """Aspect-ratio bucket sampler that oversamples underrepresented subjects without bucket mismatch."""

    def __init__(
        self,
        buckets: Sequence[tuple[int, int]],
        sample_weights: Sequence[float],
        batch_size: int,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ):
        if len(buckets) != len(sample_weights):
            raise ValueError("buckets and sample_weights must have equal length.")
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        self.generator = generator
        self.groups: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for idx, (b, w) in enumerate(zip(buckets, sample_weights)):
            self.groups.setdefault(tuple(b), []).append((idx, max(0.01, float(w))))

    def _expanded_group_indices(self, items: list[tuple[int, float]]) -> list[int]:
        expanded: list[int] = []
        for idx, w in items:
            whole = int(math.floor(w))
            frac = w - whole
            expanded.extend([idx] * whole)
            if frac > 1e-6:
                u = float(torch.rand((), generator=self.generator).item())
                if u < frac:
                    expanded.append(idx)
        return expanded or [items[0][0]]

    def __iter__(self):
        batches: list[list[int]] = []
        for items in self.groups.values():
            perm = self._expanded_group_indices(items)
            if self.shuffle and len(perm) > 1:
                order = torch.randperm(len(perm), generator=self.generator).tolist()
                perm = [perm[i] for i in order]
            for start in range(0, len(perm), self.batch_size):
                batches.append(perm[start : start + self.batch_size])
        if self.shuffle and len(batches) > 1:
            order = torch.randperm(len(batches), generator=self.generator).tolist()
            batches = [batches[i] for i in order]
        yield from batches

    def __len__(self) -> int:
        total = 0
        for items in self.groups.values():
            est = max(1, int(round(sum(w for _, w in items))))
            total += math.ceil(est / self.batch_size)
        return total


def load_extra_shuimo_pairs(
    extra_dirs: Sequence[str | Path],
    trigger: str,
    prep_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Optionally load additional curated (image + same-stem .txt caption) Shui-mo pairs to expand dataset size."""
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    records: list[dict[str, Any]] = []
    counter = 0

    for d_item in extra_dirs:
        d_path = resolve_project_path(d_item)
        if not d_path.is_dir():
            continue
        for img_path in sorted(d_path.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in valid_exts:
                continue
            cap_path = img_path.with_suffix(".txt")
            if not cap_path.is_file():
                continue
            raw_cap = cap_path.read_text(encoding="utf-8").strip()
            if not raw_cap:
                continue
            try:
                with Image.open(img_path) as im:
                    actual_w, actual_h = im.size
                if actual_w <= 0 or actual_h <= 0:
                    continue
            except (UnidentifiedImageError, OSError):
                continue

            counter += 1
            cap_text = format_shuimo_prompt(raw_cap, trigger=trigger)
            bw, bh = compute_sdxl_bucket(
                actual_w,
                actual_h,
                base_resolution=int(prep_cfg["resolution"]),
                step=int(prep_cfg["bucket_step"]),
                min_dim=int(prep_cfg["bucket_min_dim"]),
                max_dim=int(prep_cfg["bucket_max_dim"]),
                use_bucketing=bool(prep_cfg["aspect_ratio_bucketing"]),
            )
            iid = f"EXTRA_{counter:05d}"
            records.append({
                "image_id": iid,
                "original_filename": img_path.name,
                "image_path": str(img_path),
                "caption_filename": cap_path.name,
                "caption_path": str(cap_path),
                "caption": cap_text,
                "caption_word_count": len(cap_text.split()),
                "orig_width": actual_w,
                "orig_height": actual_h,
                "aspect_ratio": round(actual_w / actual_h, 4),
                "classification": "ACCEPT",
                "duplicate_group_id": "NONE",
                "caption_review_status": "EXTRA_CURATED",
                "bucket_w": bw,
                "bucket_h": bh,
            })

    return pd.DataFrame(records)


# ==============================================================================
# Metadata Validation, Exclusion & Artwork-Aware Splitting
# ==============================================================================
def validate_shuimo_metadata(
    dataset_root: str | Path,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate all image–caption pairs via caption_audit_metadata.csv and apply manual-review exclusions.

    Returns (all_validated_df, excluded_df, verified_df, stats_dict).
    """
    root = resolve_project_path(dataset_root)
    ds_cfg = cfg["dataset"]
    trigger = str(cfg["project"]["trigger_word"])

    meta_csv = root / ds_cfg["metadata_csv"]
    images_dir = root / ds_cfg["images_dir"]
    captions_dir = root / ds_cfg["captions_dir"]

    if not meta_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {meta_csv}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Accepted images directory not found: {images_dir}")
    if not captions_dir.is_dir():
        raise FileNotFoundError(f"Normalized captions directory not found: {captions_dir}")

    meta_df = pd.read_csv(meta_csv)
    required_cols = [
        "image_id",
        "original_filename",
        "width",
        "height",
        "classification",
        "is_corrupted",
        "is_photograph",
        "duplicate_group_id",
        "normalized_caption",
        "caption_review_status",
        "normalized_caption_path",
    ]
    missing_cols = [c for c in required_cols if c not in meta_df.columns]
    if missing_cols:
        raise ValueError(f"caption_audit_metadata.csv missing required columns: {missing_cols}")

    dup_ids = int(meta_df["image_id"].duplicated().sum())
    dup_files = int(meta_df["original_filename"].duplicated().sum())
    non_accept = int((meta_df["classification"].astype(str).str.upper() != "ACCEPT").sum())
    corrupted_flagged = int(meta_df["is_corrupted"].astype(bool).sum())
    photo_flagged = int(meta_df["is_photograph"].astype(bool).sum())

    missing_images: list[str] = []
    invalid_images: list[str] = []
    missing_captions: list[str] = []
    empty_captions: list[str] = []
    trigger_errors: list[str] = []
    pairing_errors: list[str] = []
    records: list[dict[str, Any]] = []

    for row in meta_df.itertuples(index=False):
        iid = str(row.image_id).strip()
        img_name = str(row.original_filename).strip()
        img_path = images_dir / img_name

        cap_rel_name = Path(str(row.normalized_caption_path).strip()).name
        cap_path = captions_dir / cap_rel_name
        if cap_rel_name != f"{iid}.txt":
            pairing_errors.append(f"{iid}: caption file {cap_rel_name} != {iid}.txt")

        if not img_path.is_file():
            missing_images.append(f"{iid} ({img_name})")
            continue
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                actual_w, actual_h = im.size
                if actual_w <= 0 or actual_h <= 0:
                    invalid_images.append(f"{iid}: zero dimension")
                    continue
        except (UnidentifiedImageError, OSError) as exc:
            invalid_images.append(f"{iid}: {exc}")
            continue

        if not cap_path.is_file():
            missing_captions.append(f"{iid} ({cap_path.name})")
            continue
        cap_text = cap_path.read_text(encoding="utf-8").strip()
        if not cap_text:
            empty_captions.append(iid)
            continue
        if not cap_text.startswith(f"{trigger},") or cap_text.lower().count(trigger) != 1:
            trigger_errors.append(f"{iid}: invalid trigger")
            continue
        if cap_text != str(row.normalized_caption).strip():
            pairing_errors.append(f"{iid}: disk caption differs from metadata CSV")

        records.append({
            "image_id": iid,
            "original_filename": img_name,
            "image_path": str(img_path),
            "caption_filename": cap_path.name,
            "caption_path": str(cap_path),
            "caption": cap_text,
            "caption_word_count": len(cap_text.split()),
            "orig_width": actual_w,
            "orig_height": actual_h,
            "aspect_ratio": round(actual_w / actual_h, 4),
            "classification": str(row.classification),
            "duplicate_group_id": str(row.duplicate_group_id),
            "caption_review_status": str(row.caption_review_status),
        })

    if non_accept > 0:
        raise ValueError(f"Found {non_accept} non-ACCEPT rows in metadata!")
    if corrupted_flagged > 0 or photo_flagged > 0:
        raise ValueError(f"Found corrupted ({corrupted_flagged}) or photographic ({photo_flagged}) rows!")
    if dup_ids > 0 or dup_files > 0:
        raise ValueError(f"Found duplicate image_id ({dup_ids}) or original_filename ({dup_files})!")
    if missing_images:
        raise FileNotFoundError(f"Missing image files: {missing_images[:5]}")
    if invalid_images:
        raise ValueError(f"Invalid/unreadable images: {invalid_images[:5]}")
    if missing_captions:
        raise FileNotFoundError(f"Missing caption files: {missing_captions[:5]}")
    if empty_captions:
        raise ValueError(f"Empty captions: {empty_captions[:5]}")
    if trigger_errors:
        raise ValueError(f"Trigger errors: {trigger_errors[:5]}")
    if pairing_errors:
        raise ValueError(f"Image–caption pairing errors: {pairing_errors[:5]}")

    all_validated_df = pd.DataFrame(records)
    explicit_excl = set(ds_cfg.get("exclude_image_ids", []))
    status_excl = set(
        all_validated_df.loc[
            all_validated_df["caption_review_status"] == "NEEDS_MANUAL_REVIEW",
            "image_id",
        ].tolist()
    )
    combined_excl = explicit_excl | status_excl
    excluded_df = all_validated_df[all_validated_df["image_id"].isin(combined_excl)].reset_index(drop=True)
    verified_df = all_validated_df[~all_validated_df["image_id"].isin(combined_excl)].reset_index(drop=True)

    expected_accepted = int(ds_cfg.get("expected_accepted_count", len(all_validated_df)))
    expected_valid = int(ds_cfg.get("expected_valid_count", len(verified_df)))
    if len(all_validated_df) != expected_accepted:
        raise RuntimeError(f"Expected {expected_accepted} accepted rows, got {len(all_validated_df)}")
    if len(verified_df) != expected_valid:
        raise RuntimeError(f"Expected {expected_valid} verified candidates after exclusions, got {len(verified_df)}")

    prep_cfg = cfg["preprocessing"]
    buckets = [
        compute_sdxl_bucket(
            int(r.orig_width),
            int(r.orig_height),
            base_resolution=int(prep_cfg["resolution"]),
            step=int(prep_cfg["bucket_step"]),
            min_dim=int(prep_cfg["bucket_min_dim"]),
            max_dim=int(prep_cfg["bucket_max_dim"]),
            use_bucketing=bool(prep_cfg["aspect_ratio_bucketing"]),
        )
        for r in verified_df.itertuples(index=False)
    ]
    verified_df["bucket_w"] = [b[0] for b in buckets]
    verified_df["bucket_h"] = [b[1] for b in buckets]

    stats = {
        "total_accepted": len(all_validated_df),
        "total_excluded": len(excluded_df),
        "excluded_ids": sorted(excluded_df["image_id"].tolist()),
        "total_verified": len(verified_df),
        "missing_captions": len(missing_captions),
        "invalid_images": len(invalid_images),
        "duplicates": dup_ids + dup_files,
        "word_count_min": int(all_validated_df["caption_word_count"].min()),
        "word_count_avg": round(float(all_validated_df["caption_word_count"].mean()), 2),
        "word_count_max": int(all_validated_df["caption_word_count"].max()),
        "bucket_distribution": {f"{w}x{h}": c for (w, h), c in Counter(buckets).items()},
    }
    return all_validated_df, excluded_df, verified_df, stats


def split_artwork_aware(
    verified_df: pd.DataFrame,
    scroll_groups_path: str | Path | None = None,
    val_ratio: float = 0.10,
    split_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform a deterministic artwork-group-level train/val split with zero cross-split leakage."""
    df = verified_df.copy()
    id_to_scroll: dict[str, str] = {}
    if scroll_groups_path is not None:
        sg_p = Path(scroll_groups_path)
        if sg_p.is_file():
            scroll_meta = json.loads(sg_p.read_text(encoding="utf-8"))
            for grp in scroll_meta.get("groups", []):
                sg_id = str(grp["scroll_group"])
                for kept_id in grp.get("kept_ids", []):
                    id_to_scroll[str(kept_id)] = sg_id

    def _assign_group(row: pd.Series) -> str:
        iid = str(row["image_id"])
        if iid in id_to_scroll:
            return id_to_scroll[iid]
        dg = str(row["duplicate_group_id"])
        if dg and dg.upper() != "NONE":
            return dg
        return f"SINGLETON_{iid}"

    df["artwork_group_id"] = df.apply(_assign_group, axis=1)

    group_to_indices: dict[str, list[int]] = {}
    for idx, gid in enumerate(df["artwork_group_id"].tolist()):
        group_to_indices.setdefault(gid, []).append(idx)

    all_groups = sorted(group_to_indices.keys())
    rng = random.Random(int(split_seed))
    rng.shuffle(all_groups)

    target_val = max(1, int(round(len(df) * float(val_ratio))))
    val_groups: set[str] = set()
    val_count = 0
    for gid in all_groups:
        g_size = len(group_to_indices[gid])
        if val_count + g_size <= target_val or val_count == 0:
            val_groups.add(gid)
            val_count += g_size
        if val_count >= target_val:
            break

    df["split"] = df["artwork_group_id"].apply(lambda g: "val" if g in val_groups else "train")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    overlap = set(train_df["artwork_group_id"]) & set(val_df["artwork_group_id"])
    if overlap:
        raise RuntimeError(f"Artwork-group leakage between train and val: {overlap}")
    return df, train_df, val_df


class ClassicShuiMoDataset(Dataset):
    """SDXL-ready dataset over verified Classic Shui-mo manifest rows."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        allow_upscale: bool = True,
        random_horizontal_flip: bool = False,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.allow_upscale = bool(allow_upscale)
        self.random_horizontal_flip = bool(random_horizontal_flip)
        self.buckets: list[tuple[int, int]] = list(
            zip(self.df["bucket_w"].astype(int).tolist(), self.df["bucket_h"].astype(int).tolist())
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        do_flip = self.random_horizontal_flip and (random.random() < 0.5)
        pix, orig_sz, crop_tl, tgt_sz = preprocess_sdxl_image(
            row["image_path"],
            int(row["bucket_w"]),
            int(row["bucket_h"]),
            allow_upscale=self.allow_upscale,
            horizontal_flip=do_flip,
        )
        return {
            "image_id": str(row["image_id"]),
            "pixel_values": pix,
            "caption": str(row["caption"]),
            "original_size": orig_sz,
            "crop_top_left": crop_tl,
            "target_size": tgt_sz,
        }


# ==============================================================================
# Scheduling, Loss Weighting, Plotting & Memory Utilities
# ==============================================================================
def cosine_warmup_lambda(current_step: int, warmup_steps: int, max_steps: int) -> float:
    if warmup_steps > 0 and current_step < warmup_steps:
        return float(current_step + 1) / float(max(1, warmup_steps))
    if max_steps <= warmup_steps:
        return 1.0
    progress = min(max(float(current_step - warmup_steps) / float(max_steps - warmup_steps), 0.0), 1.0)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def compute_min_snr_weights(
    noise_scheduler: Any,
    timesteps: torch.Tensor,
    snr_gamma: float,
) -> torch.Tensor:
    """Compute Min-SNR-gamma weights for stable multi-timestep diffusion training."""
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)
    alpha_t = alphas_cumprod[timesteps]
    sigma_t = (1.0 - alpha_t).clamp(min=1e-8)
    snr = alpha_t / sigma_t
    mse_weights = torch.clamp(snr, max=float(snr_gamma))
    pred_type = getattr(getattr(noise_scheduler, "config", None), "prediction_type", "epsilon")
    if pred_type == "v_prediction":
        return mse_weights / (snr + 1.0)
    return mse_weights / snr.clamp(min=1e-8)


def _make_autocast(use_fp16: bool):
    if not use_fp16:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return torch.cuda.amp.autocast(dtype=torch.float16)


def _make_grad_scaler(use_fp16: bool):
    if not use_fp16:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


def _release_cuda_memory(*objs: Any) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def plot_lora_loss_curve(
    history: Sequence[dict[str, Any]],
    save_path: str | Path,
    val_history: Sequence[dict[str, Any]] | None = None,
    ma_window: int = 25,
) -> Path:
    """Plot SDXL Classic Shui-mo LoRA train loss (raw + MA) and optional held-out validation loss."""
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("history is empty; cannot plot loss curve.")

    steps = np.array([int(r["step"]) for r in history], dtype=np.int64)
    loss_key = "train_loss" if "train_loss" in history[0] else "loss"
    losses = np.array([float(r[loss_key]) for r in history], dtype=np.float64)

    window = max(1, min(ma_window, len(losses)))
    if window > 1:
        cumsum = np.cumsum(np.insert(losses, 0, 0.0))
        ma_losses = np.array(
            [(cumsum[i + 1] - cumsum[max(0, i - window + 1)]) / (i - max(0, i - window + 1) + 1) for i in range(len(losses))]
        )
    else:
        ma_losses = losses

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, losses, label="Train Loss (raw)", color="#94a3b8", alpha=0.5, linewidth=1.1)
    ax.plot(steps, ma_losses, label=f"Train Loss (MA-{window})", color="#1d4ed8", linewidth=2.0)
    if val_history:
        v_steps = np.array([int(r["step"]) for r in val_history], dtype=np.int64)
        v_losses = np.array([float(r["val_loss"]) for r in val_history], dtype=np.float64)
        ax.plot(v_steps, v_losses, "o-", label="Held-Out Val Loss (no grad)", color="#dc2626", linewidth=2.0, markersize=5)
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Min-SNR Diffusion MSE Loss")
    ax.set_title("SDXL Base 1.0 LoRA Fine-Tuning Loss — Classic Shui-mo")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_file, dpi=150)
    plt.close(fig)
    return save_file


def create_comparison_grid(
    base_images: Sequence[Image.Image | str | Path],
    lora_images: Sequence[Image.Image | str | Path],
    prompts: Sequence[str],
    save_path: str | Path,
) -> Path:
    """Create a 2-column side-by-side comparison grid: Base SDXL 1.0 vs. Classic Shui-mo LoRA."""
    if not (len(base_images) == len(lora_images) == len(prompts)):
        raise ValueError("base_images, lora_images, and prompts must have equal length.")
    if not prompts:
        raise ValueError("prompts must not be empty.")

    def _as_pil(item: Image.Image | str | Path) -> Image.Image:
        if isinstance(item, Image.Image):
            return item.convert("RGB")
        with Image.open(item) as im:
            return im.convert("RGB")

    n_rows = len(prompts)
    fig, axes = plt.subplots(n_rows, 2, figsize=(10.5, 4.6 * n_rows + 0.8), squeeze=False)
    fig.suptitle(
        "Comparison: Base SDXL 1.0 vs. Classic Shui-mo LoRA (classic_shuimo)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    for row_idx, (base_item, lora_item, prompt_text) in enumerate(zip(base_images, lora_images, prompts)):
        ax_base = axes[row_idx, 0]
        ax_lora = axes[row_idx, 1]
        ax_base.imshow(_as_pil(base_item))
        ax_lora.imshow(_as_pil(lora_item))
        ax_base.axis("off")
        ax_lora.axis("off")
        if row_idx == 0:
            ax_base.set_title("Base SDXL 1.0", fontsize=12, fontweight="bold", pad=10)
            ax_lora.set_title("Classic Shui-mo LoRA (SDXL)", fontsize=12, fontweight="bold", pad=10)

        short_prompt = textwrap.shorten(prompt_text, width=105, placeholder="...")
        wrapped = "\n".join(textwrap.wrap(f"Prompt {row_idx + 1}: {short_prompt}", width=90))
        ax_base.text(
            1.02, -0.05, wrapped, transform=ax_base.transAxes, ha="center", va="top", fontsize=9.0, color="#1f2937"
        )

    plt.tight_layout(rect=(0.0, 0.03, 1.0, 0.965))
    plt.subplots_adjust(hspace=0.28, wspace=0.08)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ==============================================================================
# Anti-Overfit Quantitative Evaluation: CLIP Prompt Adherence + Style Similarity
# ==============================================================================
def strip_trigger_for_clip(prompt: str, trigger: str = "classic_shuimo") -> str:
    """Remove trigger token so CLIP evaluates semantic subject/scene fidelity cleanly."""
    trig = trigger.strip().lower()
    words = [w for w in (prompt or "").strip().split() if w.strip(",.;:").lower() != trig]
    return " ".join(words).lstrip(", ").strip()


def select_best_checkpoint_composite(
    checkpoint_metrics: Sequence[dict[str, Any]],
    prompt_weight: float = 0.55,
    style_weight: float = 0.45,
    base_prompt_score: float | None = None,
    min_prompt_retention: float = 0.92,
    overfit_penalty: float = 0.35,
) -> tuple[str, list[dict[str, Any]]]:
    """Select optimal LoRA checkpoint balancing CLIP prompt adherence & Shui-mo style similarity.

    Applies an anti-overfit retention penalty when a checkpoint's prompt adherence drops below
    `base_prompt_score * min_prompt_retention` (catching subject loss such as missing temples/scholars).
    """
    if not checkpoint_metrics:
        raise ValueError("checkpoint_metrics must not be empty.")

    rows = [dict(r) for r in checkpoint_metrics]
    p_vals = np.array([float(r["clip_prompt_score"]) for r in rows], dtype=np.float64)
    s_vals = np.array([float(r["style_similarity"]) for r in rows], dtype=np.float64)

    def _minmax(arr: np.ndarray) -> np.ndarray:
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-8:
            return np.ones_like(arr)
        return (arr - lo) / (hi - lo)

    p_norm = _minmax(p_vals)
    s_norm = _minmax(s_vals)
    w_sum = max(float(prompt_weight) + float(style_weight), 1e-8)
    wp = float(prompt_weight) / w_sum
    ws = float(style_weight) / w_sum

    threshold = (
        float(base_prompt_score) * float(min_prompt_retention)
        if base_prompt_score is not None and float(base_prompt_score) > 0.0
        else None
    )

    for idx, row in enumerate(rows):
        comp = float(wp * p_norm[idx] + ws * s_norm[idx])
        penalized = False
        if threshold is not None and float(row["clip_prompt_score"]) < threshold:
            shortfall = (threshold - float(row["clip_prompt_score"])) / max(threshold, 1e-6)
            comp -= float(overfit_penalty) * (1.0 + shortfall * 4.0)
            penalized = True
        row["prompt_norm"] = round(float(p_norm[idx]), 4)
        row["style_norm"] = round(float(s_norm[idx]), 4)
        row["overfit_flagged"] = penalized
        row["composite_score"] = round(comp, 6)

    best_row = max(rows, key=lambda r: (float(r["composite_score"]), float(r["clip_prompt_score"])))
    return str(best_row["checkpoint"]), rows


def plot_checkpoint_quality_chart(
    metrics_rows: Sequence[dict[str, Any]],
    save_path: str | Path,
    base_metrics: dict[str, Any] | None = None,
) -> Path:
    """Plot CLIP Prompt Adherence, Shui-mo Style Similarity, and Composite Score across checkpoints."""
    if not metrics_rows:
        raise ValueError("metrics_rows must not be empty.")

    names = [str(r["checkpoint"]) for r in metrics_rows]
    x = np.arange(len(names))
    p_scores = [float(r["clip_prompt_score"]) for r in metrics_rows]
    s_scores = [float(r["style_similarity"]) for r in metrics_rows]
    c_scores = [float(r.get("composite_score", 0.0)) for r in metrics_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax1.plot(x, p_scores, "o-", color="#1d4ed8", linewidth=2.2, markersize=6, label="Prompt Adherence (CLIP)")
    ax1.plot(x, s_scores, "s-", color="#15803d", linewidth=2.2, markersize=6, label="Shui-mo Style Similarity")
    if base_metrics is not None:
        if "clip_prompt_score" in base_metrics:
            ax1.axhline(float(base_metrics["clip_prompt_score"]), color="#1d4ed8", linestyle="--", alpha=0.5, label="Base SDXL Prompt")
        if "style_similarity" in base_metrics:
            ax1.axhline(float(base_metrics["style_similarity"]), color="#15803d", linestyle=":", alpha=0.5, label="Base SDXL Style")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20)
    ax1.set_ylabel("Cosine Similarity")
    ax1.set_title("Prompt Fidelity vs. Shui-mo Style Across Checkpoints")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    colors = ["#b91c1c" if r.get("overfit_flagged") else "#15803d" for r in metrics_rows]
    bars = ax2.bar(x, c_scores, color=colors, width=0.55, alpha=0.88)
    best_idx = int(np.argmax(c_scores))
    bars[best_idx].set_edgecolor("#111827")
    bars[best_idx].set_linewidth(2.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20)
    ax2.set_ylabel("Composite Anti-Overfit Score")
    ax2.set_title(f"Auto Checkpoint Selection (Selected: {names[best_idx]})")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_file


@torch.no_grad()
def compute_clip_prompt_and_style_scores(
    generated_images: Sequence[Image.Image | str | Path],
    prompts: Sequence[str],
    reference_images: Sequence[Image.Image | str | Path],
    trigger: str = "classic_shuimo",
    clip_model_id: str = "openai/clip-vit-base-patch32",
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Compute CLIP text-image prompt adherence and CLIP image-image Shui-mo style similarity."""
    from transformers import CLIPModel, CLIPProcessor

    if not generated_images or len(generated_images) != len(prompts):
        raise ValueError("generated_images and prompts must be non-empty and have equal length.")
    if not reference_images:
        raise ValueError("reference_images must not be empty.")

    resolved_device = torch.device(device) if device is not None else get_device()
    processor = CLIPProcessor.from_pretrained(clip_model_id)
    clip_model = CLIPModel.from_pretrained(clip_model_id).to(resolved_device)
    clip_model.eval()

    def _to_pil(item: Image.Image | str | Path) -> Image.Image:
        if isinstance(item, Image.Image):
            return item.convert("RGB")
        with Image.open(item) as im:
            return im.convert("RGB")

    gen_pils = [_to_pil(im) for im in generated_images]
    ref_pils = [_to_pil(im) for im in reference_images]
    clean_prompts = [strip_trigger_for_clip(p, trigger=trigger) for p in prompts]

    def _unwrap_clip(x: Any) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x
        if hasattr(x, "image_embeds") and x.image_embeds is not None:
            return x.image_embeds
        if hasattr(x, "text_embeds") and x.text_embeds is not None:
            return x.text_embeds
        return x.pooler_output

    def _encode_images(pils: list[Image.Image], batch_sz: int = 16) -> torch.Tensor:
        feats: list[torch.Tensor] = []
        for s in range(0, len(pils), batch_sz):
            inp = processor(images=pils[s : s + batch_sz], return_tensors="pt").to(resolved_device)
            emb = _unwrap_clip(clip_model.get_image_features(**inp))
            emb = F.normalize(emb.float(), dim=-1)
            feats.append(emb.cpu())
        return torch.cat(feats, dim=0)

    gen_emb = _encode_images(gen_pils)
    ref_emb = _encode_images(ref_pils)
    ref_centroid = F.normalize(ref_emb.mean(dim=0, keepdim=True), dim=-1)

    txt_inp = processor(text=clean_prompts, padding=True, truncation=True, return_tensors="pt").to(resolved_device)
    txt_emb = F.normalize(_unwrap_clip(clip_model.get_text_features(**txt_inp)).float(), dim=-1).cpu()

    per_prompt = (gen_emb * txt_emb).sum(dim=-1).tolist()
    per_style = (gen_emb @ ref_centroid.T).squeeze(-1).tolist()

    _release_cuda_memory(clip_model, processor)
    return {
        "clip_prompt_score": round(float(np.mean(per_prompt)), 6),
        "style_similarity": round(float(np.mean(per_style)), 6),
        "per_prompt_scores": [round(float(v), 5) for v in per_prompt],
        "per_style_scores": [round(float(v), 5) for v in per_style],
    }


def build_prior_preservation_records(
    prior_cfg: dict[str, Any],
    source: str,
    local_only: bool,
    variant: str | None,
    revision: str | None,
    hf_token: str | None,
    model_cfg: dict[str, Any],
    prep_cfg: dict[str, Any],
    mem_cfg: dict[str, Any],
    out_root: Path,
    device: torch.device,
    seed: int,
) -> list[dict[str, Any]]:
    """Load or auto-generate Base SDXL 1.0 prior-preservation images to prevent subject forgetting."""
    prior_dir = (
        resolve_project_path(prior_cfg["prior_dir"])
        if prior_cfg.get("prior_dir")
        else out_root / "prior_preservation_images"
    )
    prior_dir.mkdir(parents=True, exist_ok=True)
    num_prior = int(prior_cfg.get("num_prior_images", 32))
    prior_prompts = list(prior_cfg.get("prior_prompts") or [])
    if not prior_prompts:
        raise ValueError("prior_preservation.enabled=True requires non-empty prior_prompts.")

    res = int(prep_cfg["resolution"])
    existing_records: list[dict[str, Any]] = []
    for idx in range(num_prior):
        p_img = prior_dir / f"prior_{idx + 1:04d}.png"
        p_cap = prior_dir / f"prior_{idx + 1:04d}.txt"
        if p_img.is_file() and p_cap.is_file():
            existing_records.append({
                "image_id": f"PRIOR_{idx + 1:04d}",
                "image_path": str(p_img),
                "caption": p_cap.read_text(encoding="utf-8").strip(),
                "bucket_w": res,
                "bucket_h": res,
            })

    if len(existing_records) >= num_prior:
        return existing_records[:num_prior]

    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

    pipe_dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = _from_pretrained_with_variant(
        StableDiffusionXLPipeline,
        source,
        local_only=local_only,
        variant=variant if pipe_dtype == torch.float16 else None,
        revision=revision,
        hf_token=hf_token,
        torch_dtype=pipe_dtype,
        use_safetensors=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.to(device)
    if model_cfg.get("vae_fp32_upcast", True):
        pipe.vae.config.force_upcast = True
    if mem_cfg.get("vae_slicing", True) and hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if mem_cfg.get("vae_tiling", True) and hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    pipe.set_progress_bar_config(disable=True)

    prior_steps = int(prior_cfg.get("num_inference_steps", 24))
    prior_cfg_scale = float(prior_cfg.get("guidance_scale", 7.0))
    records: list[dict[str, Any]] = []
    with torch.inference_mode():
        for idx in range(num_prior):
            p_img = prior_dir / f"prior_{idx + 1:04d}.png"
            p_cap = prior_dir / f"prior_{idx + 1:04d}.txt"
            cap_text = str(prior_prompts[idx % len(prior_prompts)]).strip()
            if not (p_img.is_file() and p_cap.is_file()):
                gen = torch.Generator(device=device).manual_seed(seed + 5000 + idx)
                im = pipe(
                    prompt=cap_text,
                    num_inference_steps=prior_steps,
                    guidance_scale=prior_cfg_scale,
                    width=res,
                    height=res,
                    generator=gen,
                ).images[0]
                im.save(p_img)
                p_cap.write_text(cap_text + "\n", encoding="utf-8")
            records.append({
                "image_id": f"PRIOR_{idx + 1:04d}",
                "image_path": str(p_img),
                "caption": cap_text,
                "bucket_w": res,
                "bucket_h": res,
            })

    _release_cuda_memory(pipe)
    return records


# ==============================================================================
# SDXL Base 1.0 Evaluation & Training Entrypoints
# ==============================================================================
def _from_pretrained_with_variant(
    cls: Any,
    source: str,
    local_only: bool,
    variant: str | None,
    revision: str | None = None,
    hf_token: str | None = None,
    **kwargs: Any,
) -> Any:
    common: dict[str, Any] = {"local_files_only": local_only, **kwargs}
    if revision and not local_only:
        common["revision"] = revision
    if hf_token and not local_only:
        common["token"] = hf_token
    if variant:
        try:
            return cls.from_pretrained(source, variant=variant, **common)
        except Exception:
            pass
    return cls.from_pretrained(source, **common)


def generate_eval_comparison(
    cfg: dict[str, Any],
    lora_path: str | Path,
    output_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    model_source: str | None = None,
    prompts_override: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate Base SDXL 1.0 vs. Classic Shui-mo LoRA comparison images on identical fixed seeds."""
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline
    try:
        import peft.import_utils as _peft_iu
        try:
            _peft_iu.is_torchao_available()
        except ImportError:
            _peft_iu.is_torchao_available = lambda: False
            try:
                import peft.tuners.lora.torchao as _peft_tao
                _peft_tao.is_torchao_available = lambda: False
            except Exception:
                pass
    except Exception:
        pass

    resolved_device = torch.device(device) if device is not None else get_device()
    lora_file = resolve_project_path(lora_path)
    if not lora_file.is_file():
        raise FileNotFoundError(f"LoRA safetensors file not found: {lora_file}")

    model_cfg = cfg["model"]
    ev_cfg = cfg["evaluation"]
    mem_cfg = cfg["memory"]
    out_root = resolve_project_path(output_dir or cfg["output"]["local_output_dir"])
    eval_dir = out_root / "evaluation_images"
    val_dir = out_root / "validation_results"
    eval_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    source = str(model_source or model_cfg.get("local_model_path") or model_cfg["base_model_id"])
    local_only = Path(source).is_dir()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    trigger = str(cfg["project"]["trigger_word"])
    prompts = [format_shuimo_prompt(p, trigger=trigger) for p in (prompts_override or ev_cfg["benchmark_prompts"])]
    neg_prompt = str(ev_cfg["negative_prompt"])
    num_steps = int(ev_cfg["num_inference_steps"])
    guidance = float(ev_cfg["guidance_scale"])
    lora_scale = float(ev_cfg["lora_scale"])
    width = int(ev_cfg["width"])
    height = int(ev_cfg["height"])
    seed = int(ev_cfg["eval_seed"])

    pipe_dtype = torch.float16 if resolved_device.type == "cuda" else torch.float32
    pipe = _from_pretrained_with_variant(
        StableDiffusionXLPipeline,
        source,
        local_only=local_only,
        variant=model_cfg.get("variant") if pipe_dtype == torch.float16 else None,
        revision=model_cfg.get("revision"),
        hf_token=hf_token,
        torch_dtype=pipe_dtype,
        use_safetensors=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.to(resolved_device)
    if model_cfg.get("vae_fp32_upcast", True):
        pipe.vae.config.force_upcast = True
    if mem_cfg.get("vae_slicing", True) and hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if mem_cfg.get("vae_tiling", True) and hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    pipe.set_progress_bar_config(disable=True)

    base_imgs: list[Image.Image] = []
    base_dir = eval_dir / "base_sdxl_no_lora"
    base_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for idx, p_txt in enumerate(prompts):
            gen = torch.Generator(device=resolved_device).manual_seed(seed + idx)
            img = pipe(
                prompt=p_txt,
                negative_prompt=neg_prompt,
                num_inference_steps=num_steps,
                guidance_scale=guidance,
                width=width,
                height=height,
                generator=gen,
            ).images[0]
            img.save(base_dir / f"prompt_{idx + 1:02d}.png")
            base_imgs.append(img)

    pipe.load_lora_weights(str(lora_file.parent), weight_name=lora_file.name)
    lora_imgs: list[Image.Image] = []
    lora_dir = eval_dir / lora_file.stem
    lora_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for idx, p_txt in enumerate(prompts):
            gen = torch.Generator(device=resolved_device).manual_seed(seed + idx)
            img = pipe(
                prompt=p_txt,
                negative_prompt=neg_prompt,
                num_inference_steps=num_steps,
                guidance_scale=guidance,
                width=width,
                height=height,
                generator=gen,
                cross_attention_kwargs={"scale": lora_scale},
            ).images[0]
            img.save(lora_dir / f"prompt_{idx + 1:02d}.png")
            lora_imgs.append(img)

    pipe.unload_lora_weights()
    grid_path = create_comparison_grid(base_imgs, lora_imgs, prompts, val_dir / "base_vs_shuimo_lora.png")
    _release_cuda_memory(pipe)
    return {
        "lora_path": str(lora_file),
        "comparison_grid": str(grid_path),
        "num_prompts": len(prompts),
        "resolution": f"{width}x{height}",
    }


def train_lora_sd(
    cfg: dict[str, Any],
    dataset_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    model_source: str | None = None,
    preflight_only: bool = False,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run preflight validation and (unless preflight_only=True) train ONE unified SDXL Classic Shui-mo LoRA."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    ds_cfg = cfg["dataset"]
    root = resolve_project_path(dataset_root or ds_cfg["dataset_root_local"])
    out_root = resolve_project_path(output_dir or cfg["output"]["local_output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Validate metadata & exclude manual-review samples (220 -> 217), optionally merge extra curated folders
    _, _, verified_df, stats = validate_shuimo_metadata(root, cfg)
    extra_dirs = list(ds_cfg.get("extra_datasets_dirs") or [])
    extra_count = 0
    if extra_dirs:
        extra_df = load_extra_shuimo_pairs(extra_dirs, trigger=str(cfg["project"]["trigger_word"]), prep_cfg=cfg["preprocessing"])
        if len(extra_df) > 0:
            extra_count = len(extra_df)
            verified_df = pd.concat([verified_df, extra_df], ignore_index=True)

    scroll_path = root / ds_cfg["scroll_groups_json"]
    manifest_df, train_df, val_df = split_artwork_aware(
        verified_df,
        scroll_groups_path=scroll_path if scroll_path.is_file() else None,
        val_ratio=float(ds_cfg["val_ratio"]),
        split_seed=int(ds_cfg["split_seed"]),
    )

    # Optional subject-balanced oversampling diagnostics (addresses cliff/mountain dominance on small datasets)
    rebalance_cfg = ds_cfg.get("subject_rebalance") or {}
    rebalance_enabled = bool(rebalance_cfg.get("enabled", False))
    rebalance_summary: dict[str, Any] = {"enabled": False}
    train_sample_weights: list[float] | None = None
    if rebalance_enabled:
        rare_kws = list(rebalance_cfg.get("rare_subject_keywords") or DEFAULT_RARE_SUBJECT_KEYWORDS)
        rare_w = float(rebalance_cfg.get("rare_subject_weight", 2.0))
        train_sample_weights, rebalance_summary = compute_subject_sample_weights(
            train_df["caption"].tolist(),
            rare_keywords=rare_kws,
            rare_weight=rare_w,
        )
        rebalance_summary["enabled"] = True

    manifest_path = out_root / "dataset_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    config_copy_path = out_root / "training_config.yaml"
    with config_copy_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)

    preflight_summary = {
        "status": "preflight_passed" if preflight_only else "initialized",
        "dataset_root": str(root),
        "output_dir": str(out_root),
        "manifest_path": str(manifest_path),
        "train_images": len(train_df),
        "val_images": len(val_df),
        "extra_images_merged": extra_count,
        "train_artwork_groups": int(train_df["artwork_group_id"].nunique()),
        "val_artwork_groups": int(val_df["artwork_group_id"].nunique()),
        "use_dora": bool(cfg["lora"].get("use_dora", False)),
        "caption_dropout_prob": float(cfg["training"].get("caption_dropout_prob", 0.0)),
        "prior_preservation_enabled": bool((cfg.get("prior_preservation") or {}).get("enabled", False)),
        "subject_rebalance": rebalance_summary,
        "auto_select_metric": str(cfg["evaluation"].get("auto_select_metric", "val_loss")),
        **stats,
    }
    if preflight_only:
        return preflight_summary

    # 2. Enforce GPU VRAM gate (do not silently downgrade SDXL or 1024px resolution)
    resolved_device = torch.device(device) if device is not None else get_device()
    min_vram = float(cfg["memory"]["min_vram_gb"])
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if resolved_device.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    if resolved_device.type != "cuda" or vram_gb < min_vram:
        raise RuntimeError(
            f"SDXL Base 1.0 LoRA at {cfg['preprocessing']['resolution']}px requires CUDA GPU >= {min_vram:.1f} GB VRAM "
            f"(detected {resolved_device}, {vram_gb:.2f} GB). Run on Kaggle GPU T4 x2 (15-16 GB) or pass --preflight-only."
        )

    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    import peft.import_utils as _peft_iu
    try:
        _peft_iu.is_torchao_available()
    except ImportError:
        _peft_iu.is_torchao_available = lambda: False
        try:
            import peft.tuners.lora.torchao as _peft_tao
            _peft_tao.is_torchao_available = lambda: False
        except Exception:
            pass
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    prep_cfg = cfg["preprocessing"]
    tr_cfg = cfg["training"]
    mem_cfg = cfg["memory"]
    out_cfg = cfg["output"]

    source = str(model_source or model_cfg.get("local_model_path") or model_cfg["base_model_id"])
    local_only = Path(source).is_dir()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    use_fp16 = str(tr_cfg["mixed_precision"]).lower() == "fp16"
    weight_dtype = torch.float16 if use_fp16 else torch.float32
    variant = model_cfg.get("variant")
    revision = model_cfg.get("revision")

    # 3.0 Optional Prior Preservation dataset preparation (cached on disk, zero extra training VRAM)
    prior_cfg = cfg.get("prior_preservation") or {}
    prior_enabled = bool(prior_cfg.get("enabled", False))
    prior_loss_weight = float(prior_cfg.get("prior_loss_weight", 0.5))
    prior_records: list[dict[str, Any]] = []
    if prior_enabled:
        prior_records = build_prior_preservation_records(
            prior_cfg=prior_cfg,
            source=source,
            local_only=local_only,
            variant=variant,
            revision=revision,
            hf_token=hf_token,
            model_cfg=model_cfg,
            prep_cfg=prep_cfg,
            mem_cfg=mem_cfg,
            out_root=out_root,
            device=resolved_device,
            seed=seed,
        )

    # 3A. Dual CLIP Text Encoder pre-caching (strictly frozen; includes unconditional & prior prompts)
    tok_1 = _from_pretrained_with_variant(AutoTokenizer, source, local_only, None, revision, hf_token, subfolder="tokenizer", use_fast=False)
    tok_2 = _from_pretrained_with_variant(AutoTokenizer, source, local_only, None, revision, hf_token, subfolder="tokenizer_2", use_fast=False)
    te_1 = _from_pretrained_with_variant(CLIPTextModel, source, local_only, variant, revision, hf_token, subfolder="text_encoder", torch_dtype=weight_dtype).to(resolved_device)
    te_2 = _from_pretrained_with_variant(CLIPTextModelWithProjection, source, local_only, variant, revision, hf_token, subfolder="text_encoder_2", torch_dtype=weight_dtype).to(resolved_device)
    te_1.requires_grad_(False)
    te_2.requires_grad_(False)
    te_1.eval()
    te_2.eval()

    def _encode_caption_pair(cap_text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids_1 = tok_1(cap_text, padding="max_length", max_length=tok_1.model_max_length, truncation=True, return_tensors="pt").input_ids.to(resolved_device)
        ids_2 = tok_2(cap_text, padding="max_length", max_length=tok_2.model_max_length, truncation=True, return_tensors="pt").input_ids.to(resolved_device)
        out_1 = te_1(ids_1, output_hidden_states=True)
        out_2 = te_2(ids_2, output_hidden_states=True)
        prompt_emb = torch.cat([out_1.hidden_states[-2], out_2.hidden_states[-2]], dim=-1)
        return (
            prompt_emb.squeeze(0).to("cpu", dtype=weight_dtype),
            out_2[0].squeeze(0).to("cpu", dtype=weight_dtype),
        )

    caption_dropout_prob = float(tr_cfg.get("caption_dropout_prob", 0.0))
    text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for row in manifest_df.itertuples(index=False):
            text_cache[str(row.image_id)] = _encode_caption_pair(str(row.caption))
        for prec in prior_records:
            text_cache[str(prec["image_id"])] = _encode_caption_pair(str(prec["caption"]))
        if caption_dropout_prob > 0.0:
            text_cache["__UNCOND__"] = _encode_caption_pair("")
    _release_cuda_memory(te_1, te_2, tok_1, tok_2)

    # 3B. FP32-upcast SDXL VAE latent caching (manifest + optional prior-preservation images)
    vae_dtype = torch.float32 if model_cfg.get("vae_fp32_upcast", True) else weight_dtype
    vae = _from_pretrained_with_variant(
        AutoencoderKL, source, local_only, None if vae_dtype == torch.float32 else variant, revision, hf_token,
        subfolder="vae", torch_dtype=vae_dtype,
    ).to(resolved_device)
    vae.requires_grad_(False)
    vae.eval()
    if mem_cfg.get("vae_slicing", True) and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if mem_cfg.get("vae_tiling", True) and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()

    scale_factor = float(vae.config.scaling_factor)
    latent_cache: dict[str, dict[str, Any]] = {}
    all_image_items: list[tuple[str, str, int, int]] = [
        (str(row.image_id), str(row.image_path), int(row.bucket_w), int(row.bucket_h))
        for row in manifest_df.itertuples(index=False)
    ] + [
        (str(p["image_id"]), str(p["image_path"]), int(p["bucket_w"]), int(p["bucket_h"]))
        for p in prior_records
    ]
    with torch.no_grad():
        for iid, ipath, bw, bh in all_image_items:
            pix, orig_sz, crop_tl, tgt_sz = preprocess_sdxl_image(
                ipath, bw, bh,
                allow_upscale=bool(prep_cfg["allow_upscale"]), horizontal_flip=False,
            )
            ld = vae.encode(pix.unsqueeze(0).to(resolved_device, dtype=vae_dtype)).latent_dist
            mean = ld.mean * scale_factor
            std = ld.std * scale_factor
            assert torch.isfinite(mean).all() and torch.isfinite(std).all(), f"Non-finite latent for {iid}"
            latent_cache[iid] = {
                "mean": mean.squeeze(0).to("cpu", dtype=weight_dtype),
                "std": std.squeeze(0).to("cpu", dtype=weight_dtype),
                "time_ids": torch.tensor([orig_sz[0], orig_sz[1], crop_tl[0], crop_tl[1], tgt_sz[0], tgt_sz[1]], dtype=weight_dtype),
            }
    _release_cuda_memory(vae)

    # 3C. Load SDXL UNet + inject LoRA / DoRA
    noise_scheduler = _from_pretrained_with_variant(DDPMScheduler, source, local_only, None, revision, hf_token, subfolder="scheduler")
    unet = _from_pretrained_with_variant(UNet2DConditionModel, source, local_only, variant, revision, hf_token, subfolder="unet", torch_dtype=weight_dtype).to(resolved_device)
    unet.requires_grad_(False)
    if tr_cfg["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
        if hasattr(unet, "enable_input_require_grads"):
            unet.enable_input_require_grads()
    if mem_cfg.get("use_xformers_if_available", True):
        try:
            unet.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

    use_dora = bool(lora_cfg.get("use_dora", False))
    use_rslora = bool(lora_cfg.get("use_rslora", False))
    lora_kwargs: dict[str, Any] = {
        "r": int(lora_cfg["rank"]),
        "lora_alpha": int(lora_cfg["alpha"]),
        "lora_dropout": float(lora_cfg["dropout"]),
        "init_lora_weights": str(lora_cfg["init_lora_weights"]),
        "target_modules": list(lora_cfg["target_modules"]),
    }
    lora_sig = inspect.signature(LoraConfig.__init__).parameters
    if use_dora and "use_dora" in lora_sig:
        lora_kwargs["use_dora"] = True
    if use_rslora and "use_rslora" in lora_sig:
        lora_kwargs["use_rslora"] = True
    unet_lora_config = LoraConfig(**lora_kwargs)
    unet.add_adapter(unet_lora_config)
    trainable_params = []
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
            trainable_params.append(p)
    total_unet_params = sum(p.numel() for p in unet.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    assert 0 < trainable_count < 0.05 * total_unet_params

    class _CachedSplitDS(Dataset):
        def __init__(self, split_df: pd.DataFrame, sample_noise: bool, drop_prob: float = 0.0):
            self.ids = split_df["image_id"].tolist()
            self.buckets = list(zip(split_df["bucket_w"].astype(int).tolist(), split_df["bucket_h"].astype(int).tolist()))
            self.sample_noise = sample_noise
            self.drop_prob = max(0.0, float(drop_prob))

        def __len__(self) -> int:
            return len(self.ids)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            iid = self.ids[idx]
            le = latent_cache[iid]
            lat = le["mean"] + le["std"] * torch.randn_like(le["mean"]) if self.sample_noise else le["mean"]
            if self.drop_prob > 0.0 and "__UNCOND__" in text_cache and random.random() < self.drop_prob:
                pe, pool = text_cache["__UNCOND__"]
            else:
                pe, pool = text_cache[iid]
            return {"latents": lat, "prompt_embeds": pe, "pooled_prompt_embeds": pool, "time_ids": le["time_ids"]}

    max_steps = int(tr_cfg["max_train_steps"])
    warmup_steps = int(round(max_steps * float(tr_cfg["warmup_ratio"])))
    grad_accum = max(1, int(tr_cfg["gradient_accumulation_steps"]))
    batch_size = max(1, int(tr_cfg["train_batch_size"]))

    tr_ds = _CachedSplitDS(train_df, sample_noise=True, drop_prob=caption_dropout_prob)
    va_ds = _CachedSplitDS(val_df, sample_noise=False, drop_prob=0.0)
    if rebalance_enabled and train_sample_weights is not None:
        sampler = WeightedBucketBatchSampler(
            tr_ds.buckets,
            sample_weights=train_sample_weights,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
    else:
        sampler = BucketBatchSampler(
            tr_ds.buckets,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
    tr_loader = DataLoader(tr_ds, batch_sampler=sampler, num_workers=int(tr_cfg["dataloader_num_workers"]), pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    prior_ids = [str(p["image_id"]) for p in prior_records]
    prior_rng = random.Random(seed + 777)

    if str(tr_cfg["optimizer"]).lower() == "adamw_8bit":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            trainable_params, lr=float(tr_cfg["learning_rate"]),
            betas=(float(tr_cfg["adam_beta1"]), float(tr_cfg["adam_beta2"])),
            eps=float(tr_cfg["adam_epsilon"]), weight_decay=float(tr_cfg["weight_decay"]),
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=float(tr_cfg["learning_rate"]),
            betas=(float(tr_cfg["adam_beta1"]), float(tr_cfg["adam_beta2"])),
            eps=float(tr_cfg["adam_epsilon"]), weight_decay=float(tr_cfg["weight_decay"]),
        )

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: cosine_warmup_lambda(s, warmup_steps=warmup_steps, max_steps=max_steps)
    )
    scaler = _make_grad_scaler(use_fp16)

    start_step = 0
    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    temp_ckpts = out_root / "_temp_checkpoints"
    val_dir = out_root / "validation_results"
    temp_ckpts.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dirs: dict[str, Path] = {}

    if tr_cfg.get("resume_from_checkpoint"):
        res_state = torch.load(Path(tr_cfg["resume_from_checkpoint"]) / "training_state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(unet, res_state["unet_lora_state_dict"])
        optimizer.load_state_dict(res_state["optimizer_state_dict"])
        lr_scheduler.load_state_dict(res_state["lr_scheduler_state_dict"])
        if scaler is not None and res_state.get("scaler_state_dict"):
            scaler.load_state_dict(res_state["scaler_state_dict"])
        start_step = int(res_state["global_step"])
        history = list(res_state.get("train_history", []))
        val_history = list(res_state.get("val_history", []))

    def _save_ckpt(step_n: int) -> Path:
        name = f"step_{step_n:04d}"
        cdir = temp_ckpts / name
        cdir.mkdir(parents=True, exist_ok=True)
        raw_sd = get_peft_model_state_dict(unet)
        StableDiffusionXLPipeline.save_lora_weights(
            save_directory=str(cdir),
            unet_lora_layers=convert_state_dict_to_diffusers(raw_sd),
            weight_name=out_cfg["final_lora_filename"],
            safe_serialization=True,
        )
        torch.save(
            {
                "global_step": step_n,
                "unet_lora_state_dict": {k: v.detach().cpu() for k, v in raw_sd.items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "lr_scheduler_state_dict": lr_scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "train_history": history,
                "val_history": val_history,
            },
            cdir / "training_state.pt",
        )
        ckpt_dirs[name] = cdir
        return cdir

    @torch.no_grad()
    def _eval_val() -> float:
        unet.eval()
        vg = torch.Generator(device=resolved_device).manual_seed(seed + 9999)
        vals = []
        for b in va_loader:
            lat = b["latents"].to(resolved_device, dtype=weight_dtype)
            noise = torch.randn(lat.shape, generator=vg, device=resolved_device, dtype=weight_dtype)
            ts = torch.randint(0, noise_scheduler.config.num_train_timesteps, (lat.shape[0],), generator=vg, device=resolved_device, dtype=torch.long)
            noisy = noise_scheduler.add_noise(lat, noise, ts)
            with _make_autocast(use_fp16):
                pred = unet(
                    noisy, ts,
                    encoder_hidden_states=b["prompt_embeds"].to(resolved_device, dtype=weight_dtype),
                    added_cond_kwargs={
                        "text_embeds": b["pooled_prompt_embeds"].to(resolved_device, dtype=weight_dtype),
                        "time_ids": b["time_ids"].to(resolved_device, dtype=weight_dtype),
                    },
                ).sample
                if float(tr_cfg["min_snr_gamma"]) > 0.0:
                    mse = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
                    loss_v = (mse * compute_min_snr_weights(noise_scheduler, ts, float(tr_cfg["min_snr_gamma"]))).mean()
                else:
                    loss_v = F.mse_loss(pred.float(), noise.float(), reduction="mean")
            vals.append(float(loss_v.item()))
        unet.train()
        return float(np.mean(vals)) if vals else float("nan")

    # 4. Training loop
    global_step = start_step
    micro_step = 0
    accum_loss = 0.0
    t0 = time.perf_counter()
    unet.train()
    optimizer.zero_grad(set_to_none=True)

    while global_step < max_steps:
        for batch in tr_loader:
            latents = batch["latents"].to(resolved_device, dtype=weight_dtype)
            noise = torch.randn_like(latents)
            if float(tr_cfg["noise_offset"]) > 0.0:
                noise = noise + float(tr_cfg["noise_offset"]) * torch.randn((latents.shape[0], latents.shape[1], 1, 1), device=resolved_device, dtype=weight_dtype)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=resolved_device, dtype=torch.long)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            if tr_cfg["gradient_checkpointing"]:
                noisy_latents.requires_grad_(True)

            with _make_autocast(use_fp16):
                pred = unet(
                    noisy_latents, timesteps,
                    encoder_hidden_states=batch["prompt_embeds"].to(resolved_device, dtype=weight_dtype),
                    added_cond_kwargs={
                        "text_embeds": batch["pooled_prompt_embeds"].to(resolved_device, dtype=weight_dtype),
                        "time_ids": batch["time_ids"].to(resolved_device, dtype=weight_dtype),
                    },
                ).sample
                if float(tr_cfg["min_snr_gamma"]) > 0.0:
                    mse = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
                    loss = (mse * compute_min_snr_weights(noise_scheduler, timesteps, float(tr_cfg["min_snr_gamma"]))).mean()
                else:
                    loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")
                scaled = loss / grad_accum

            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            # Sequential Prior Preservation micro-step (anchors Base SDXL subject priors with zero extra peak VRAM)
            prior_loss_val = 0.0
            if prior_enabled and prior_ids and prior_loss_weight > 0.0:
                p_iid = prior_rng.choice(prior_ids)
                p_le = latent_cache[p_iid]
                p_lat = (p_le["mean"] + p_le["std"] * torch.randn_like(p_le["mean"])).unsqueeze(0).to(resolved_device, dtype=weight_dtype)
                p_pe, p_pool = text_cache[p_iid]
                p_noise = torch.randn_like(p_lat)
                p_ts = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=resolved_device, dtype=torch.long)
                p_noisy = noise_scheduler.add_noise(p_lat, p_noise, p_ts)
                if tr_cfg["gradient_checkpointing"]:
                    p_noisy.requires_grad_(True)
                with _make_autocast(use_fp16):
                    p_pred = unet(
                        p_noisy, p_ts,
                        encoder_hidden_states=p_pe.unsqueeze(0).to(resolved_device, dtype=weight_dtype),
                        added_cond_kwargs={
                            "text_embeds": p_pool.unsqueeze(0).to(resolved_device, dtype=weight_dtype),
                            "time_ids": p_le["time_ids"].unsqueeze(0).to(resolved_device, dtype=weight_dtype),
                        },
                    ).sample
                    if float(tr_cfg["min_snr_gamma"]) > 0.0:
                        p_mse = F.mse_loss(p_pred.float(), p_noise.float(), reduction="none").mean(dim=(1, 2, 3))
                        p_loss = (p_mse * compute_min_snr_weights(noise_scheduler, p_ts, float(tr_cfg["min_snr_gamma"]))).mean()
                    else:
                        p_loss = F.mse_loss(p_pred.float(), p_noise.float(), reduction="mean")
                    scaled_prior = (p_loss * prior_loss_weight) / grad_accum
                if scaler is not None:
                    scaler.scale(scaled_prior).backward()
                else:
                    scaled_prior.backward()
                prior_loss_val = float(p_loss.detach().item())

            accum_loss += float(loss.detach().item()) + prior_loss_weight * prior_loss_val
            micro_step += 1
            if micro_step % grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                if float(tr_cfg["max_grad_norm"]) > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, float(tr_cfg["max_grad_norm"]))
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                step_loss = accum_loss / grad_accum
                accum_loss = 0.0
                val_l = None
                if int(tr_cfg["val_loss_every"]) > 0 and (global_step % int(tr_cfg["val_loss_every"]) == 0 or global_step == max_steps):
                    val_l = _eval_val()
                    val_history.append({"step": global_step, "val_loss": round(val_l, 6)})
                history.append({
                    "step": global_step,
                    "train_loss": round(step_loss, 6),
                    "val_loss": round(val_l, 6) if val_l is not None else "",
                    "lr": round(float(lr_scheduler.get_last_lr()[0]), 10),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                })
                if int(tr_cfg["save_every"]) > 0 and global_step % int(tr_cfg["save_every"]) == 0 and global_step < max_steps:
                    _save_ckpt(global_step)
                if global_step >= max_steps:
                    break

    _save_ckpt(global_step)
    pd.DataFrame(history).to_csv(out_root / "training_log.csv", index=False)
    plot_lora_loss_curve(history, val_dir / "loss_curve.png", val_history=val_history)
    _release_cuda_memory(unet, optimizer, lr_scheduler, scaler, latent_cache, text_cache)

    # 5. Select best checkpoint (Composite CLIP Prompt+Style anti-overfit OR val_loss) & export safetensors
    choice = str(out_cfg["selected_checkpoint"])
    ev_cfg = cfg["evaluation"]
    select_metric = str(ev_cfg.get("auto_select_metric", "val_loss")).lower()
    quality_rows: list[dict[str, Any]] = []
    base_quality: dict[str, Any] | None = None

    if choice.lower() == "auto" and select_metric == "composite" and ckpt_dirs:
        from diffusers import DPMSolverMultistepScheduler

        sel_prompts = [
            format_shuimo_prompt(p, trigger=str(cfg["project"]["trigger_word"]))
            for p in (ev_cfg.get("selection_prompts") or ev_cfg["benchmark_prompts"][:5])
        ]
        sel_steps = int(ev_cfg.get("selection_inference_steps", 24))
        sel_guidance = float(ev_cfg.get("guidance_scale", 7.0))
        sel_lora_scale = float(ev_cfg.get("selection_lora_scale", 0.75))
        sel_w = int(ev_cfg.get("width", 1024))
        sel_h = int(ev_cfg.get("height", 1024))
        sel_seed = int(ev_cfg.get("eval_seed", 2026))
        sel_neg = str(ev_cfg.get("negative_prompt", ""))
        clip_id = str(ev_cfg.get("clip_model_id", "openai/clip-vit-base-patch32"))
        val_ref_paths = val_df["image_path"].tolist()

        eval_pipe = _from_pretrained_with_variant(
            StableDiffusionXLPipeline,
            source,
            local_only=local_only,
            variant=variant if weight_dtype == torch.float16 else None,
            revision=revision,
            hf_token=hf_token,
            torch_dtype=weight_dtype,
            use_safetensors=True,
        )
        eval_pipe.scheduler = DPMSolverMultistepScheduler.from_config(eval_pipe.scheduler.config, use_karras_sigmas=True)
        if model_cfg.get("vae_fp32_upcast", True):
            eval_pipe.vae.config.force_upcast = True
        if mem_cfg.get("vae_slicing", True) and hasattr(eval_pipe.vae, "enable_slicing"):
            eval_pipe.vae.enable_slicing()
        if mem_cfg.get("vae_tiling", True) and hasattr(eval_pipe.vae, "enable_tiling"):
            eval_pipe.vae.enable_tiling()
        eval_gpu_id = 1 if (resolved_device.type == "cuda" and torch.cuda.device_count() > 1) else 0
        if resolved_device.type == "cuda":
            try:
                eval_pipe.to(torch.device(f"cuda:{eval_gpu_id}"))
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                eval_pipe.enable_model_cpu_offload(gpu_id=eval_gpu_id)
        else:
            eval_pipe.to(resolved_device)
        eval_pipe.set_progress_bar_config(disable=True)

        eval_img_root = out_root / "evaluation_images"
        eval_img_root.mkdir(parents=True, exist_ok=True)
        ckpt_generated: dict[str, list[Path]] = {}

        # Generate Base SDXL reference images for prompt-retention safeguard
        base_out_dir = eval_img_root / "base_sdxl_no_lora"
        base_out_dir.mkdir(parents=True, exist_ok=True)
        base_paths: list[Path] = []
        with torch.inference_mode():
            for idx, p_txt in enumerate(sel_prompts):
                gen = torch.Generator(device="cpu").manual_seed(sel_seed + idx)
                im = eval_pipe(
                    prompt=p_txt,
                    negative_prompt=sel_neg,
                    num_inference_steps=sel_steps,
                    guidance_scale=sel_guidance,
                    width=sel_w,
                    height=sel_h,
                    generator=gen,
                ).images[0]
                p_out = base_out_dir / f"prompt_{idx + 1:02d}.png"
                im.save(p_out)
                base_paths.append(p_out)

            for cname in sorted(ckpt_dirs.keys()):
                c_st = ckpt_dirs[cname] / out_cfg["final_lora_filename"]
                eval_pipe.load_lora_weights(str(c_st.parent), weight_name=c_st.name, adapter_name="shuimo")
                eval_pipe.set_adapters(["shuimo"], adapter_weights=[sel_lora_scale])
                c_out_dir = eval_img_root / cname
                c_out_dir.mkdir(parents=True, exist_ok=True)
                c_paths: list[Path] = []
                for idx, p_txt in enumerate(sel_prompts):
                    gen = torch.Generator(device="cpu").manual_seed(sel_seed + idx)
                    im = eval_pipe(
                        prompt=p_txt,
                        negative_prompt=sel_neg,
                        num_inference_steps=sel_steps,
                        guidance_scale=sel_guidance,
                        width=sel_w,
                        height=sel_h,
                        generator=gen,
                    ).images[0]
                    p_out = c_out_dir / f"prompt_{idx + 1:02d}.png"
                    im.save(p_out)
                    c_paths.append(p_out)
                eval_pipe.unload_lora_weights()
                ckpt_generated[cname] = c_paths

        _release_cuda_memory(eval_pipe)

        base_quality = compute_clip_prompt_and_style_scores(
            base_paths, sel_prompts, val_ref_paths,
            trigger=str(cfg["project"]["trigger_word"]),
            clip_model_id=clip_id,
            device=resolved_device,
        )
        raw_metrics: list[dict[str, Any]] = []
        val_lookup = {f"step_{int(v['step']):04d}": float(v["val_loss"]) for v in val_history}
        for cname, c_paths in ckpt_generated.items():
            sc = compute_clip_prompt_and_style_scores(
                c_paths, sel_prompts, val_ref_paths,
                trigger=str(cfg["project"]["trigger_word"]),
                clip_model_id=clip_id,
                device=resolved_device,
            )
            raw_metrics.append({
                "checkpoint": cname,
                "val_loss": val_lookup.get(cname, float("nan")),
                "clip_prompt_score": sc["clip_prompt_score"],
                "style_similarity": sc["style_similarity"],
            })

        sel_name, quality_rows = select_best_checkpoint_composite(
            raw_metrics,
            prompt_weight=float(ev_cfg.get("prompt_weight", 0.55)),
            style_weight=float(ev_cfg.get("style_weight", 0.45)),
            base_prompt_score=float(base_quality["clip_prompt_score"]),
            min_prompt_retention=float(ev_cfg.get("min_prompt_retention", 0.92)),
        )
        pd.DataFrame(quality_rows).to_csv(val_dir / "checkpoint_quality_metrics.csv", index=False)
        plot_checkpoint_quality_chart(quality_rows, val_dir / "checkpoint_selection_chart.png", base_metrics=base_quality)
    elif choice.lower() == "auto" and val_history:
        best_v = min(val_history, key=lambda r: float(r["val_loss"]))
        sel_name = f"step_{int(best_v['step']):04d}"
        if sel_name not in ckpt_dirs:
            sel_name = sorted(ckpt_dirs.keys())[-1]
    elif choice in ckpt_dirs:
        sel_name = choice
    else:
        sel_name = sorted(ckpt_dirs.keys())[-1]

    src_st = ckpt_dirs[sel_name] / out_cfg["final_lora_filename"]
    final_lora = out_root / out_cfg["final_lora_filename"]
    tensors = load_file(str(src_st))
    with safe_open(str(src_st), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
    meta.update({
        "project_name": str(cfg["project"]["name"]),
        "base_model": str(model_cfg["base_model_id"]),
        "trigger_word": str(cfg["project"]["trigger_word"]),
        "lora_rank": str(lora_cfg["rank"]),
        "lora_alpha": str(lora_cfg["alpha"]),
        "use_dora": str(use_dora),
        "prior_preservation": str(prior_enabled),
        "subject_rebalance": str(rebalance_enabled),
        "selection_metric": select_metric,
        "selected_checkpoint": sel_name,
    })
    save_file(tensors, str(final_lora), metadata=meta)

    if out_cfg.get("cleanup_temp_checkpoints", True) and temp_ckpts.exists():
        shutil.rmtree(temp_ckpts)

    return {
        **preflight_summary,
        "status": "completed",
        "selected_checkpoint": sel_name,
        "final_lora_path": str(final_lora),
        "trainable_params": trainable_count,
        "total_unet_params": total_unet_params,
        "checkpoint_quality": quality_rows,
        "base_quality": base_quality,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classic Shui-mo Style LoRA (SDXL Base 1.0)")
    parser.add_argument("--config", default="configs/lora_sd.yaml", help="Path to lora_sd.yaml")
    parser.add_argument("--dataset-root", default=None, help="Override CLAP_Classic_ShuiMo_Cleaned path")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument("--model-source", default=None, help="Override SDXL Base 1.0 local path or repo ID")
    parser.add_argument("--preflight-only", action="store_true", help="Run dataset/YAML validation without training")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate an exported Classic_ShuiMo_LoRA.safetensors")
    parser.add_argument("--lora-path", default=None, help="Path to Classic_ShuiMo_LoRA.safetensors (for --eval-only)")
    parser.add_argument("--prompt", nargs="+", default=None, help="Optional custom evaluation prompts")
    args = parser.parse_args(argv)

    cfg = load_strict_yaml(args.config)
    if args.eval_only:
        lora_p = args.lora_path or (resolve_project_path(args.output_dir or cfg["output"]["local_output_dir"]) / cfg["output"]["final_lora_filename"])
        result = generate_eval_comparison(
            cfg=cfg,
            lora_path=lora_p,
            output_dir=args.output_dir,
            model_source=args.model_source,
            prompts_override=args.prompt,
        )
    else:
        result = train_lora_sd(
            cfg=cfg,
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            model_source=args.model_source,
            preflight_only=args.preflight_only,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
