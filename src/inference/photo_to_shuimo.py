"""Real-Photo to Classic Shui-mo Ink Wash Painting Converter (SDXL + ControlNet Canny + LoRA).

Converts any real-world landscape/architecture photograph into a traditional Chinese ink wash
(Shui-mo) painting while preserving the original scene geometry and contours via:
  1. Aspect-ratio-preserving SDXL canvas fitting (64-divisible near 1024x1024).
  2. Denoised Canny contour extraction for ControlNet structural conditioning.
  3. Warm Xuan-paper monochrome tonal pre-wash so bright modern skies/colors transform cleanly
     into organic ink washes without photorealistic color bleed.
  4. Shared SDXL Img2Img + ControlNet Canny + Classic Shui-mo LoRA inference.

CLI usage:
    python -m src.inference.photo_to_shuimo \\
        --input path/to/real_photo.jpg \\
        --output outputs/samples/photo_shuimo.png \\
        --lora checkpoints/lora_sd/Classic_ShuiMo_LoRA.safetensors \\
        --prompt "ancient pagoda beside a misty lake"
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

DEFAULT_BASE_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_CONTROLNET_CANNY_ID = "diffusers/controlnet-canny-sdxl-1.0"
FALLBACK_CONTROLNET_CANNY_ID = "diffusers/controlnet-canny-sdxl-1.0-small"
DEFAULT_TRIGGER = "classic_shuimo"

DEFAULT_PHOTO_PROMPT = (
    "classic_shuimo, traditional Chinese ink wash landscape painting, expressive dry-brush strokes, "
    "layered monochrome black and gray ink washes, drifting atmospheric mist, delicate brushwork, "
    "spacious negative space on warm aged Xuan paper"
)

DEFAULT_NEG_PROMPT = (
    "photorealistic, photograph, camera photo, realistic colors, blue sky, bright green grass, "
    "3d render, oil painting, acrylic painting, western watercolor, vivid neon colors, highly saturated, "
    "anime, manga, cartoon, digital illustration, modern cars, watermark, text frame, blurry, low quality"
)


def fit_photo_to_sdxl_size(
    image: Image.Image,
    base_resolution: int = 1024,
    step: int = 64,
    min_dim: int = 512,
    max_dim: int = 1344,
) -> Image.Image:
    """Resize and minimal-center-crop a real photo to the closest 64-divisible SDXL canvas."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    orig_w, orig_h = rgb.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid image dimensions: {orig_w}x{orig_h}")

    target_area = base_resolution * base_resolution
    orig_ratio = orig_w / orig_h
    best_pair = (base_resolution, base_resolution)
    best_score: tuple[float, float] = (float("inf"), float("inf"))

    for bw in range(min_dim, max_dim + 1, step):
        for bh in range(min_dim, max_dim + 1, step):
            area = bw * bh
            if area < int(target_area * 0.80) or area > int(target_area * 1.12):
                continue
            ratio_err = abs(math.log(orig_ratio) - math.log(bw / bh))
            area_err = abs(area - target_area) / target_area
            score = (ratio_err, area_err)
            if score < best_score:
                best_score = score
                best_pair = (bw, bh)

    bw, bh = best_pair
    scale = max(bw / orig_w, bh / orig_h)
    new_w = max(bw, int(round(orig_w * scale)))
    new_h = max(bh, int(round(orig_h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - bw) // 2
    top = (new_h - bh) // 2
    return resized.crop((left, top, left + bw, top + bh))


def extract_canny_edges(
    image: Image.Image,
    low_threshold: int = 80,
    high_threshold: int = 180,
    blur_radius: float = 1.2,
) -> Image.Image:
    """Extract clean architectural & landscape Canny contour lines for SDXL ControlNet.

    Uses OpenCV Canny when `cv2` is installed, and falls back gracefully to a pure-NumPy
    Sobel gradient edge detector so it never crashes in minimal environments.
    """
    rgb = image.convert("RGB")
    if blur_radius > 0.0:
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))

    gray = np.asarray(rgb.convert("L"), dtype=np.uint8)
    lo = int(max(1, min(low_threshold, 254)))
    hi = int(max(lo + 1, min(high_threshold, 255)))

    try:
        import cv2

        edges = cv2.Canny(gray, lo, hi)
    except ImportError:
        # Pure-NumPy Sobel magnitude + hysteresis-like dual threshold fallback
        g = gray.astype(np.float32)
        p = np.pad(g, 1, mode="edge")
        gx = (
            -p[:-2, :-2] + p[:-2, 2:]
            - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
            - p[2:, :-2] + p[2:, 2:]
        )
        gy = (
            -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
            + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
        )
        mag = np.hypot(gx, gy)
        mag = np.clip(mag / max(float(mag.max()), 1e-6) * 255.0, 0.0, 255.0)
        strong = mag >= hi * 0.45
        weak = (mag >= lo * 0.45) & (~strong)
        # Promote weak edges adjacent to strong edges
        sp = np.pad(strong, 1, mode="constant", constant_values=False)
        neigh = (
            sp[:-2, :-2] | sp[:-2, 1:-1] | sp[:-2, 2:]
            | sp[1:-1, :-2] | sp[1:-1, 2:]
            | sp[2:, :-2] | sp[2:, 1:-1] | sp[2:, 2:]
        )
        edges = np.where(strong | (weak & neigh), 255, 0).astype(np.uint8)

    edge_rgb = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(edge_rgb, mode="RGB")


def prepare_xuan_paper_prewash(
    image: Image.Image,
    ink_wash_blend: float = 0.72,
) -> Image.Image:
    """Tone-map a real photo toward warm Xuan-paper monochrome wash before Img2Img denoising.

    Prevents bright blue skies or neon foliage from bleeding through Img2Img latents while
    preserving natural light/shadow hierarchy for authentic Shui-mo ink washes.
    """
    blend = float(max(0.0, min(1.0, ink_wash_blend)))
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    # Perceptual luminance
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # Gentle ink S-curve & highlight lift toward negative Xuan paper space
    lum_adj = np.clip((lum - 0.04) / 0.92, 0.0, 1.0)
    lum_curve = np.power(lum_adj, 0.90)

    # Map [0, 1] luminance -> pine-soot dark ink (#1D2022) to warm aged Xuan paper (#F1ECE1)
    dark_ink = np.array([29.0 / 255.0, 32.0 / 255.0, 34.0 / 255.0], dtype=np.float32)
    xuan_paper = np.array([241.0 / 255.0, 236.0 / 255.0, 225.0 / 255.0], dtype=np.float32)
    wash_rgb = dark_ink[None, None, :] + lum_curve[..., None] * (xuan_paper - dark_ink)[None, None, :]

    # Keep subtle desaturated trace of original tones when blend < 1.0
    desat = lum[..., None] * 0.7 + rgb * 0.3
    out = blend * wash_rgb + (1.0 - blend) * desat
    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


def build_photo_shuimo_prompt(
    user_prompt: str = "",
    trigger: str = DEFAULT_TRIGGER,
) -> str:
    """Format an optional user hint into a Classic Shui-mo painting prompt for Photo-to-Shui-mo."""
    clean = " ".join((user_prompt or "").strip().split())
    trig = trigger.strip().lower()
    if not clean:
        return DEFAULT_PHOTO_PROMPT
    body = " ".join(w for w in clean.split() if w.strip(",.;:").lower() != trig).strip(", ")
    if not body:
        return DEFAULT_PHOTO_PROMPT
    low = body.lower()
    if "ink wash" not in low and "shuimo" not in low:
        return (
            f"{trig}, traditional Chinese ink wash landscape of {body}, "
            "expressive dry-brush strokes, layered black and gray ink washes, "
            "spacious negative space on warm Xuan paper"
        )
    return f"{trig}, {body}".strip()


class PhotoToShuiMoConverter:
    """Reusable SDXL + ControlNet Canny + Classic Shui-mo LoRA Photo-to-Painting converter."""

    def __init__(
        self,
        lora_path: str | Path,
        base_model_id: str = DEFAULT_BASE_MODEL_ID,
        controlnet_id: str = DEFAULT_CONTROLNET_CANNY_ID,
        device: str | torch.device | None = None,
        use_controlnet: bool = True,
        lora_scale: float = 0.75,
    ) -> None:
        from diffusers import (
            ControlNetModel,
            DPMSolverMultistepScheduler,
            StableDiffusionXLControlNetImg2ImgPipeline,
            StableDiffusionXLImg2ImgPipeline,
            StableDiffusionXLPipeline,
        )

        self.lora_path = Path(lora_path)
        if not self.lora_path.is_file():
            raise FileNotFoundError(f"LoRA file not found: {self.lora_path}")

        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.use_controlnet = bool(use_controlnet)

        base_pipe = StableDiffusionXLPipeline.from_pretrained(
            base_model_id,
            torch_dtype=self.dtype,
            variant="fp16" if self.dtype == torch.float16 else None,
            use_safetensors=True,
        )
        base_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            base_pipe.scheduler.config, use_karras_sigmas=True
        )
        base_pipe.vae.config.force_upcast = True
        if hasattr(base_pipe.vae, "enable_slicing"):
            base_pipe.vae.enable_slicing()
        if hasattr(base_pipe.vae, "enable_tiling"):
            base_pipe.vae.enable_tiling()
        base_pipe.load_lora_weights(str(self.lora_path.parent), weight_name=self.lora_path.name, adapter_name="shuimo")
        base_pipe.set_adapters(["shuimo"], adapter_weights=[float(lora_scale)])
        base_pipe.set_progress_bar_config(disable=True)

        self.controlnet = None
        if self.use_controlnet:
            for cn_repo in (controlnet_id, FALLBACK_CONTROLNET_CANNY_ID):
                try:
                    self.controlnet = ControlNetModel.from_pretrained(
                        cn_repo,
                        torch_dtype=self.dtype,
                        use_safetensors=True,
                    )
                    break
                except Exception:
                    continue

        if self.controlnet is not None:
            self.pipe = StableDiffusionXLControlNetImg2ImgPipeline(
                **base_pipe.components,
                controlnet=self.controlnet,
            )
        else:
            self.use_controlnet = False
            self.pipe = StableDiffusionXLImg2ImgPipeline(**base_pipe.components)

        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.to(self.device)

    def convert(
        self,
        photo: Image.Image | str | Path,
        prompt: str = "",
        negative_prompt: str = DEFAULT_NEG_PROMPT,
        strength: float = 0.74,
        controlnet_scale: float = 0.55,
        control_guidance_end: float = 0.85,
        lora_scale: float = 0.75,
        num_inference_steps: int = 28,
        guidance_scale: float = 7.5,
        ink_wash_blend: float = 0.72,
        canny_low: int = 80,
        canny_high: int = 180,
        seed: int | None = None,
    ) -> tuple[Image.Image, Image.Image]:
        """Convert a real photo to a Classic Shui-mo painting; returns (shuimo_image, canny_preview)."""
        pil_in = photo if isinstance(photo, Image.Image) else Image.open(photo)
        fitted = fit_photo_to_sdxl_size(pil_in)
        canny_img = extract_canny_edges(fitted, low_threshold=canny_low, high_threshold=canny_high)
        init_img = prepare_xuan_paper_prewash(fitted, ink_wash_blend=ink_wash_blend)

        final_prompt = build_photo_shuimo_prompt(prompt)
        actual_seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
        gen = torch.Generator(device=self.device).manual_seed(actual_seed)

        self.pipe.set_adapters(["shuimo"], adapter_weights=[float(lora_scale)])
        call_kwargs: dict[str, Any] = {
            "prompt": final_prompt,
            "negative_prompt": negative_prompt,
            "image": init_img,
            "strength": float(max(0.25, min(0.96, strength))),
            "num_inference_steps": int(num_inference_steps),
            "guidance_scale": float(guidance_scale),
            "generator": gen,
        }
        if self.use_controlnet and self.controlnet is not None:
            call_kwargs["control_image"] = canny_img
            call_kwargs["controlnet_conditioning_scale"] = float(max(0.0, min(1.2, controlnet_scale)))
            call_kwargs["control_guidance_end"] = float(max(0.1, min(1.0, control_guidance_end)))

        with torch.no_grad():
            result = self.pipe(**call_kwargs).images[0]
        return result, canny_img


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert a real photograph into Classic Shui-mo ink wash art.")
    parser.add_argument("--input", required=True, help="Path to input photograph")
    parser.add_argument("--output", required=True, help="Path to save output Shui-mo painting")
    parser.add_argument("--lora", default="checkpoints/lora_sd/Classic_ShuiMo_LoRA.safetensors", help="LoRA safetensors path")
    parser.add_argument("--prompt", default="", help="Optional scene description (English)")
    parser.add_argument("--strength", type=float, default=0.74, help="Img2Img stylization strength (0.45-0.92)")
    parser.add_argument("--control-scale", type=float, default=0.55, help="ControlNet Canny structural weight")
    parser.add_argument("--lora-scale", type=float, default=0.75, help="Shui-mo LoRA style intensity")
    parser.add_argument("--steps", type=int, default=28, help="Number of DPM-Solver++ steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-controlnet", action="store_true", help="Disable ControlNet and use pure Img2Img")
    parser.add_argument("--save-canny", default=None, help="Optional path to save Canny contour preview")
    args = parser.parse_args(argv)

    converter = PhotoToShuiMoConverter(
        lora_path=args.lora,
        use_controlnet=not args.no_controlnet,
        lora_scale=args.lora_scale,
    )
    out_img, canny_img = converter.convert(
        photo=args.input,
        prompt=args.prompt,
        strength=args.strength,
        controlnet_scale=args.control_scale,
        lora_scale=args.lora_scale,
        num_inference_steps=args.steps,
        seed=args.seed,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path)
    if args.save_canny:
        cp = Path(args.save_canny)
        cp.parent.mkdir(parents=True, exist_ok=True)
        canny_img.save(cp)
    print(f"Saved Shui-mo painting to: {out_path} ({out_img.size[0]}x{out_img.size[1]})")


if __name__ == "__main__":
    main()
