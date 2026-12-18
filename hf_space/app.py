"""Classic Shui-mo Style LoRA / DoRA (SDXL Base 1.0) — Hugging Face Spaces (ZeroGPU) Web App.

Features:
  - Tab 1 (Text -> Tranh Thuy Mac): Generate 1024px Shui-mo paintings from English prompts.
  - Tab 2 (Anh That -> Tranh Thuy Mac): Transform any real photograph into a Classic Shui-mo
    ink wash painting while preserving real contours via SDXL ControlNet Canny + Xuan-paper
    tonal pre-wash + Classic Shui-mo LoRA/DoRA.

Deploy instructions:
  Upload these 4 files to your Hugging Face Space root (SDK: Gradio, Hardware: ZeroGPU):
    - app.py
    - requirements.txt
    - README.md
    - Classic_ShuiMo_LoRA.safetensors  (v1 step_0300 or upgraded DoRA v2)
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import struct
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import spaces  # Hugging Face ZeroGPU runtime (must be imported before CUDA init)
except ImportError:
    spaces = None

import gradio as gr
import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionXLControlNetImg2ImgPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLPipeline,
)
from PIL import Image, ImageFilter, ImageOps

# Guard against Gradio/Pydantic JSON-schema bool bug ("argument of type 'bool' is not iterable")
try:
    import gradio_client.utils as _gc_utils

    _orig_schema_to_py = _gc_utils._json_schema_to_python_type

    def _safe_schema_to_py(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return _orig_schema_to_py(schema, defs)

    _gc_utils._json_schema_to_python_type = _safe_schema_to_py
except Exception:
    pass

# ==============================================================================
# Configuration & Automatic LoRA / DoRA Metadata Detection
# ==============================================================================
BASE_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
CONTROLNET_CANNY_ID = "diffusers/controlnet-canny-sdxl-1.0"
FALLBACK_CONTROLNET_CANNY_ID = "diffusers/controlnet-canny-sdxl-1.0-small"
TRIGGER = "classic_shuimo"
LORA_FILENAME = "Classic_ShuiMo_LoRAv2.safetensors"
LORA_FALLBACK_FILENAME = "Classic_ShuiMo_LoRA.safetensors"

DEFAULT_NEG_PROMPT = (
    "photorealistic, photograph, 3d render, oil painting, acrylic painting, western watercolor, "
    "vivid neon colors, highly saturated colors, anime, manga, cartoon, digital illustration, "
    "modern buildings, watermark, photo frame, blurry, low quality, distorted"
)

PHOTO_NEG_PROMPT = (
    "photorealistic, photograph, camera photo, realistic colors, blue sky, bright green grass, "
    "3d render, oil painting, acrylic painting, western watercolor, vivid neon colors, highly saturated, "
    "anime, manga, cartoon, digital illustration, modern cars, watermark, photo frame, blurry, low quality"
)

DEFAULT_PHOTO_PROMPT = (
    f"{TRIGGER}, traditional Chinese ink wash landscape painting, expressive dry-brush strokes, "
    "layered monochrome black and gray ink washes, drifting atmospheric mist, delicate brushwork, "
    "spacious negative space on warm aged Xuan paper"
)

ASPECT_SIZES: dict[str, tuple[int, int]] = {
    "Square (1024x1024)": (1024, 1024),
    "Vertical Scroll (896x1152)": (896, 1152),
    "Horizontal Scroll (1152x896)": (1152, 896),
}

EXAMPLES = [
    [
        "classic_shuimo, traditional Chinese ink wash landscape of two white cranes flying above misty pine-covered cliffs and a calm river, spacious negative space, delicate brushwork",
        "Square (1024x1024)",
    ],
    [
        "classic_shuimo, traditional Chinese ink wash landscape of a lone fisherman in a small wooden boat drifting on a quiet misty river, distant mountain silhouettes, expansive Xuan paper",
        "Square (1024x1024)",
    ],
    [
        "classic_shuimo, traditional Chinese ink wash landscape of an ancient wooden temple perched on a towering misty mountain cliff, expressive dry-brush strokes, layered monochrome ink washes",
        "Vertical Scroll (896x1152)",
    ],
    [
        "classic_shuimo, traditional Chinese ink wash landscape of a long stone arch bridge crossing a rushing mountain stream framed by gnarled pine trees, layered ink washes",
        "Horizontal Scroll (1152x896)",
    ],
    [
        "classic_shuimo, traditional Chinese ink wash painting of a solitary robed scholar sitting beneath gnarled pine trees beside a quiet mountain stream, subtle ink gradients",
        "Square (1024x1024)",
    ],
    [
        "classic_shuimo, minimalist Chinese ink wash landscape of distant misty mountain ridges above calm open water, extensive spacious negative space, soft diluted gray ink on Xuan paper",
        "Horizontal Scroll (1152x896)",
    ],
]

# ==============================================================================
# Vietnamese -> English CPU Translator + Automatic Shui-mo Style Prompt Wrapper
# ==============================================================================
_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)
_VI_HINT_WORDS_RE = re.compile(
    r"\b(chua|nui|song|thuyen|ngu phu|hoc gia|thuy mac|rung truc|ho sen|chiec xe|sieu xe|con meo|chim hac|cau da)\b",
    re.IGNORECASE,
)
_STYLE_HINTS = ("ink wash", "sumi-e", "shuimo painting", "brushwork", "xuan paper", "ink painting")
_LANDSCAPE_WORDS_RE = re.compile(
    r"\b(mountain|mountains|cliff|cliffs|peak|peaks|river|lake|pond|sea|ocean|bay|valley|waterfall|forest|"
    r"woods|hill|hills|village|temple|pagoda|pavilion|bridge|boat|fisherman|island|islands|mist|cloud|clouds|"
    r"snow|winter|trail|path|stream|landscape|scenery|bamboo|pine|willow|sunrise|sunset|moon)\b",
    re.IGNORECASE,
)

_VI_POST_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\bOne-Pillar Pagoda\b", "One Pillar Pagoda"),
    (r"\bHa Long Bay\b", "Ha Long Bay limestone karst islands"),
    (r"\bHoan Kiem Lake\b", "Hoan Kiem Lake with Turtle Tower"),
]

_VI_STRIP_REDUNDANT_RE = re.compile(
    r"\b(tranh phong cảnh thủy mặc|tranh thủy mặc|phong cách thủy mặc|thủy mặc)\b",
    re.IGNORECASE,
)


def _looks_vietnamese(text: str) -> bool:
    return bool(_VI_DIACRITIC_RE.search(text) or _VI_HINT_WORDS_RE.search(text))


def _translate_via_google(text: str) -> str | None:
    try:
        from deep_translator import GoogleTranslator

        res = GoogleTranslator(source="vi", target="en").translate(text)
        return str(res).strip() if res else None
    except Exception as exc:
        print(f"[Classic Shui-mo Space] deep-translator fallback: {exc}")
        return None


def _translate_via_mymemory(text: str) -> str | None:
    try:
        q = urllib.parse.quote(text)
        url = f"https://api.mymemory.translated.net/get?q={q}&langpair=vi|en"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        translated = str(data.get("responseData", {}).get("translatedText", "")).strip()
        return translated or None
    except Exception as exc:
        print(f"[Classic Shui-mo Space] MyMemory fallback: {exc}")
        return None


def translate_vi_to_en_if_needed(text: str) -> str:
    """Translate pure Vietnamese cleanly to English (no mixed Vi/En strings) before SDXL."""
    clean = " ".join((text or "").strip().split())
    if not clean or not _looks_vietnamese(clean):
        return clean

    body = " ".join(w for w in clean.split() if w.strip(",.;:").lower() != TRIGGER).strip(", ")
    body = _VI_STRIP_REDUNDANT_RE.sub("", body)
    body = " ".join(body.split()).strip(", ")
    if not body:
        return ""

    translated = _translate_via_google(body) or _translate_via_mymemory(body)
    if translated:
        for pat, repl in _VI_POST_REPLACEMENTS:
            translated = re.sub(pat, repl, translated, flags=re.IGNORECASE)
        return " ".join(translated.split()).strip(", ")
    return body


def _find_lora_path() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here / LORA_FILENAME,
        Path.cwd() / LORA_FILENAME,
        here / LORA_FALLBACK_FILENAME,
        Path.cwd() / LORA_FALLBACK_FILENAME,
        here.parent / "checkpoints" / "lora_sd" / LORA_FILENAME,
        here.parent / "checkpoints" / "lora_sd" / LORA_FALLBACK_FILENAME,
        here.parent / "outputs" / "Classic_ShuiMo_DoRA_v2" / LORA_FALLBACK_FILENAME,
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Khong tim thay '{LORA_FILENAME}' hoac '{LORA_FALLBACK_FILENAME}'. "
        "Hay upload file .safetensors vao thu muc goc cua Hugging Face Space (cung cho voi app.py)."
    )


def _read_lora_metadata(path: Path) -> dict[str, str]:
    try:
        with path.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n).decode("utf-8"))
        return {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
    except Exception:
        return {}


def normalize_prompt(prompt: str, auto_wrap_style: bool = True) -> str:
    """Translate Vietnamese if present, ensure single trigger, and wrap short prompts in Shui-mo brushwork cues."""
    translated = translate_vi_to_en_if_needed(prompt)
    clean = " ".join((translated or "").strip().split())
    if not clean:
        return (
            f"{TRIGGER}, traditional Chinese ink wash landscape of misty mountain peaks "
            "and pine trees, expressive dry-brush strokes, spacious negative space on aged Xuan paper"
        )
    body = " ".join(w for w in clean.split() if w.strip(",.;:").lower() != TRIGGER).strip(", ")
    if not body:
        return (
            f"{TRIGGER}, traditional Chinese ink wash landscape of misty mountain peaks "
            "and pine trees, spacious negative space on aged Xuan paper"
        )
    low = body.lower()
    has_style_cues = any(hint in low for hint in _STYLE_HINTS)
    if auto_wrap_style and not has_style_cues:
        if _LANDSCAPE_WORDS_RE.search(body):
            return (
                f"{TRIGGER}, traditional Chinese ink wash landscape of {body}, "
                "monochrome dry-brush brushwork on aged Xuan paper"
            )
        # Non-landscape object / animal / vehicle / portrait: put subject FIRST and avoid 'landscape'
        return (
            f"{TRIGGER}, {body}, traditional Chinese ink wash painting, "
            "monochrome black ink brushwork on blank aged Xuan paper"
        )
    return f"{TRIGGER}, {body}".strip()


def build_photo_prompt(user_prompt: str) -> str:
    """Translate optional Vietnamese/English scene hint into a rich Shui-mo prompt for Photo-to-Shui-mo."""
    translated = translate_vi_to_en_if_needed(user_prompt)
    clean = " ".join((translated or "").strip().split())
    if not clean:
        return DEFAULT_PHOTO_PROMPT
    body = " ".join(w for w in clean.split() if w.strip(",.;:").lower() != TRIGGER).strip(", ")
    if not body:
        return DEFAULT_PHOTO_PROMPT
    low = body.lower()
    if not any(hint in low for hint in _STYLE_HINTS):
        return (
            f"{TRIGGER}, traditional Chinese ink wash landscape of {body}, "
            "expressive dry-brush strokes, layered black and gray ink washes, "
            "spacious negative space on aged Xuan paper"
        )
    return f"{TRIGGER}, {body}".strip()


def fit_photo_to_sdxl_size(
    image: Image.Image,
    base_resolution: int = 1024,
    step: int = 64,
    min_dim: int = 512,
    max_dim: int = 1344,
) -> Image.Image:
    """Aspect-preserving resize + minimal cover crop to closest 64-divisible SDXL canvas."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    orig_w, orig_h = rgb.size
    target_area = base_resolution * base_resolution
    orig_ratio = orig_w / max(1, orig_h)
    best_pair = (base_resolution, base_resolution)
    best_score = (float("inf"), float("inf"))

    for bw in range(min_dim, max_dim + 1, step):
        for bh in range(min_dim, max_dim + 1, step):
            area = bw * bh
            if area < int(target_area * 0.80) or area > int(target_area * 1.12):
                continue
            score = (abs(math.log(orig_ratio) - math.log(bw / bh)), abs(area - target_area) / target_area)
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
    """Extract clean Canny edges (OpenCV with pure-NumPy Sobel fallback)."""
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
        g = gray.astype(np.float32)
        p = np.pad(g, 1, mode="edge")
        gx = -p[:-2, :-2] + p[:-2, 2:] - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:] - p[2:, :-2] + p[2:, 2:]
        gy = -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:] + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
        mag = np.hypot(gx, gy)
        mag = np.clip(mag / max(float(mag.max()), 1e-6) * 255.0, 0.0, 255.0)
        strong = mag >= hi * 0.45
        weak = (mag >= lo * 0.45) & (~strong)
        sp = np.pad(strong, 1, mode="constant", constant_values=False)
        neigh = (
            sp[:-2, :-2] | sp[:-2, 1:-1] | sp[:-2, 2:]
            | sp[1:-1, :-2] | sp[1:-1, 2:]
            | sp[2:, :-2] | sp[2:, 1:-1] | sp[2:, 2:]
        )
        edges = np.where(strong | (weak & neigh), 255, 0).astype(np.uint8)

    return Image.fromarray(np.stack([edges, edges, edges], axis=-1), mode="RGB")


def prepare_xuan_paper_prewash(image: Image.Image, ink_wash_blend: float = 0.72) -> Image.Image:
    """Tone-map a real photo toward warm aged Xuan-paper ink tones before Img2Img denoising."""
    blend = float(max(0.0, min(1.0, ink_wash_blend)))
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    lum_curve = np.power(np.clip((lum - 0.04) / 0.92, 0.0, 1.0), 0.90)

    dark_ink = np.array([29.0 / 255.0, 32.0 / 255.0, 34.0 / 255.0], dtype=np.float32)
    xuan_paper = np.array([241.0 / 255.0, 236.0 / 255.0, 225.0 / 255.0], dtype=np.float32)
    wash_rgb = dark_ink[None, None, :] + lum_curve[..., None] * (xuan_paper - dark_ink)[None, None, :]

    desat = lum[..., None] * 0.7 + rgb * 0.3
    out = blend * wash_rgb + (1.0 - blend) * desat
    return Image.fromarray(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8), mode="RGB")


# ==============================================================================
# Shared Model Initialization (Zero Duplicate SDXL Weights in RAM/VRAM)
# ==============================================================================
LORA_PATH = _find_lora_path()
LORA_META = _read_lora_metadata(LORA_PATH)
CHECKPOINT_TAG = LORA_META.get("selected_checkpoint", "step_0300")
IS_DORA = LORA_META.get("use_dora", "false").lower() == "true"
ADAPTER_LABEL = "DoRA v2" if IS_DORA else "LoRA"
# Optimal default scale: 0.68 for DoRA v2 (best balance of ancient Xuan-paper texture + crisp subjects like scholars/bridges/temples); 0.72 for v1 step_0300; 0.58 for v1 step_0900
DEFAULT_LORA_SCALE = 0.68 if IS_DORA else (0.58 if "0900" in CHECKPOINT_TAG else 0.72)

IS_ZEROGPU = spaces is not None and os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "true", "yes")
USE_FP16 = IS_ZEROGPU or (spaces is not None) or torch.cuda.is_available()
LOAD_DTYPE = torch.float16 if USE_FP16 else torch.float32

print(
    f"[Classic Shui-mo Space] Loading {BASE_MODEL_ID} + {LORA_PATH.name} "
    f"({ADAPTER_LABEL}, {CHECKPOINT_TAG}, scale={DEFAULT_LORA_SCALE}, dtype={LOAD_DTYPE}, ZeroGPU={IS_ZEROGPU})"
)

txt2img_pipe = StableDiffusionXLPipeline.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=LOAD_DTYPE,
    variant="fp16" if USE_FP16 else None,
    use_safetensors=True,
)
txt2img_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    txt2img_pipe.scheduler.config,
    use_karras_sigmas=True,
)
txt2img_pipe.vae.config.force_upcast = True
if hasattr(txt2img_pipe.vae, "enable_slicing"):
    txt2img_pipe.vae.enable_slicing()
if hasattr(txt2img_pipe.vae, "enable_tiling"):
    txt2img_pipe.vae.enable_tiling()

txt2img_pipe.load_lora_weights(str(LORA_PATH.parent), weight_name=LORA_PATH.name, adapter_name="shuimo")
txt2img_pipe.set_adapters(["shuimo"], adapter_weights=[DEFAULT_LORA_SCALE])
txt2img_pipe.set_progress_bar_config(disable=True)

# Load SDXL Canny ControlNet for Photo-to-Shui-mo (shares all SDXL components by reference!)
controlnet_canny = None
for _cn_id in (CONTROLNET_CANNY_ID, FALLBACK_CONTROLNET_CANNY_ID):
    try:
        controlnet_canny = ControlNetModel.from_pretrained(
            _cn_id,
            torch_dtype=LOAD_DTYPE,
            use_safetensors=True,
        )
        print(f"[Classic Shui-mo Space] Loaded ControlNet Canny: {_cn_id}")
        break
    except Exception as _exc:
        print(f"[Classic Shui-mo Space] Warning: failed to load {_cn_id}: {_exc}")

photo_cn_pipe = (
    StableDiffusionXLControlNetImg2ImgPipeline(**txt2img_pipe.components, controlnet=controlnet_canny)
    if controlnet_canny is not None
    else None
)
if photo_cn_pipe is not None:
    photo_cn_pipe.set_progress_bar_config(disable=True)

photo_img2img_pipe = StableDiffusionXLImg2ImgPipeline(**txt2img_pipe.components)
photo_img2img_pipe.set_progress_bar_config(disable=True)

_gpu_txt2img = spaces.GPU(duration=25) if spaces is not None else (lambda fn: fn)
_gpu_photo = spaces.GPU(duration=30) if spaces is not None else (lambda fn: fn)


@_gpu_txt2img
def generate_painting(prompt: str, aspect_choice: str, lora_scale: float):
    """Tab 1: Prompt -> Classic Shui-mo painting (auto-translates VI and always wraps Shui-mo brushwork)."""
    try:
        target_device = "cuda" if torch.cuda.is_available() else "cpu"
        txt2img_pipe.to(target_device)

        w, h = ASPECT_SIZES.get(aspect_choice, (1024, 1024))
        final_prompt = normalize_prompt(prompt, auto_wrap_style=True)
        seed = random.randint(0, 2**31 - 1)
        gen = torch.Generator(device=target_device).manual_seed(seed)

        txt2img_pipe.set_adapters(["shuimo"], adapter_weights=[float(lora_scale)])
        with torch.no_grad():
            image = txt2img_pipe(
                prompt=final_prompt,
                negative_prompt=DEFAULT_NEG_PROMPT,
                num_inference_steps=25,
                guidance_scale=7.5,
                width=w,
                height=h,
                generator=gen,
            ).images[0]
        return image
    except Exception as exc:
        raise gr.Error(f"Lỗi sinh ảnh: {exc}") from exc


@_gpu_photo
def convert_photo_to_shuimo(
    photo: Image.Image | None,
    strength: float,
    control_scale: float,
    lora_scale: float,
    use_controlnet: bool,
):
    """Tab 2: Real Photo -> Classic Shui-mo ink wash painting (@spaces.GPU directly on handler)."""
    if photo is None:
        raise gr.Error("Vui lòng tải lên 1 bức ảnh thật trước khi bấm chuyển đổi!")
    try:
        target_device = "cuda" if torch.cuda.is_available() else "cpu"
        fitted = fit_photo_to_sdxl_size(photo)
        canny_preview = extract_canny_edges(fitted, low_threshold=80, high_threshold=180)
        prewashed = prepare_xuan_paper_prewash(fitted, ink_wash_blend=0.72)

        seed = random.randint(0, 2**31 - 1)
        gen = torch.Generator(device=target_device).manual_seed(seed)

        use_cn = bool(use_controlnet) and (photo_cn_pipe is not None)
        active_pipe = photo_cn_pipe if use_cn else photo_img2img_pipe
        active_pipe.to(target_device)
        if use_cn and controlnet_canny is not None:
            controlnet_canny.to(target_device)
        active_pipe.set_adapters(["shuimo"], adapter_weights=[float(lora_scale)])

        kwargs = {
            "prompt": DEFAULT_PHOTO_PROMPT,
            "negative_prompt": PHOTO_NEG_PROMPT,
            "image": prewashed,
            "strength": float(max(0.30, min(0.95, strength))),
            "num_inference_steps": 26,
            "guidance_scale": 7.5,
            "generator": gen,
        }
        if use_cn:
            kwargs["control_image"] = canny_preview
            kwargs["controlnet_conditioning_scale"] = float(max(0.0, min(1.1, control_scale)))
            kwargs["control_guidance_end"] = 0.85

        with torch.no_grad():
            result = active_pipe(**kwargs).images[0]
        return result
    except Exception as exc:
        raise gr.Error(f"Lỗi chuyển ảnh: {exc}") from exc


# ==============================================================================
# Clean 2-Tab Gradio Web UI (Text-to-Shui-mo & Photo-to-Shui-mo)
# ==============================================================================
with gr.Blocks(title="Classic Shui-mo Style LoRA (SDXL Base 1.0) — Demo") as demo:
    gr.Markdown(
        "# Classic Shui-mo Style LoRA (SDXL Base 1.0) — Demo\n"
        "*Tranh phong cảnh thủy mặc cổ điển · Trigger: `classic_shuimo` · Checkpoint: `step_0300`*"
    )

    with gr.Tabs():
        # -------------------- TAB 1: TEXT TO SHUI-MO --------------------
        with gr.Tab("Prompt → Tranh thủy mặc"):
            with gr.Row():
                with gr.Column(scale=1):
                    prompt_in = gr.Textbox(
                        label="Mô tả tranh",
                        lines=3,
                        value=EXAMPLES[0][0],
                        placeholder="classic_shuimo, traditional Chinese ink wash landscape of ...",
                    )
                    with gr.Row():
                        aspect_in = gr.Dropdown(
                            choices=list(ASPECT_SIZES.keys()),
                            value="Square (1024x1024)",
                            label="Khổ tranh",
                        )
                        txt_lora_scale = gr.Slider(
                            minimum=0.35,
                            maximum=1.00,
                            value=DEFAULT_LORA_SCALE,
                            step=0.02,
                            label="Cường độ phong cách LoRA",
                        )
                    run_btn = gr.Button("Generate", variant="primary")
                    gr.Examples(
                        examples=EXAMPLES,
                        inputs=[prompt_in, aspect_in],
                    )

                with gr.Column(scale=1):
                    lora_out = gr.Image(
                        label="Classic Shui-mo LoRA (step_0300)",
                        type="pil",
                        height=580,
                    )

            run_btn.click(
                fn=generate_painting,
                inputs=[prompt_in, aspect_in, txt_lora_scale],
                outputs=[lora_out],
            )

        # -------------------- TAB 2: REAL PHOTO TO SHUI-MO --------------------
        with gr.Tab("Chuyển Ảnh Thật → Tranh Thủy Mặc"):
            with gr.Row():
                with gr.Column(scale=1):
                    photo_in = gr.Image(
                        label="Tải lên ảnh chụp thật (phong cảnh, chùa, núi, sông, cầu...)",
                        type="pil",
                        height=360,
                    )
                    strength_sl = gr.Slider(
                        minimum=0.45,
                        maximum=0.92,
                        value=0.74,
                        step=0.02,
                        label="Độ biến đổi sang thủy mặc (Strength — cao hơn = nét mực tự do hơn)",
                    )
                    control_sl = gr.Slider(
                        minimum=0.20,
                        maximum=0.95,
                        value=0.55,
                        step=0.05,
                        label="Độ giữ đường nét bố cục gốc (ControlNet Canny Scale)",
                    )
                    photo_lora_sl = gr.Slider(
                        minimum=0.40,
                        maximum=1.00,
                        value=DEFAULT_LORA_SCALE,
                        step=0.02,
                        label="Cường độ phong cách thủy mặc (LoRA Scale)",
                    )
                    use_cn_chk = gr.Checkbox(
                        value=(photo_cn_pipe is not None),
                        label="Bật ControlNet Canny (giữ sát hình dáng công trình / núi non gốc)",
                    )
                    photo_btn = gr.Button("Chuyển sang Tranh Thủy Mặc", variant="primary")

                with gr.Column(scale=1):
                    photo_out = gr.Image(
                        label="Kết quả Tranh Thủy Mặc",
                        type="pil",
                        height=580,
                    )

            photo_btn.click(
                fn=convert_photo_to_shuimo,
                inputs=[photo_in, strength_sl, control_sl, photo_lora_sl, use_cn_chk],
                outputs=[photo_out],
            )

if __name__ == "__main__":
    demo.queue().launch()
