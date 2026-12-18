"""Inference pipelines for Classic Shui-mo Style LoRA (Text-to-Image & Photo-to-Shui-mo)."""

from .photo_to_shuimo import (
    DEFAULT_CONTROLNET_CANNY_ID,
    DEFAULT_NEG_PROMPT,
    DEFAULT_PHOTO_PROMPT,
    PhotoToShuiMoConverter,
    build_photo_shuimo_prompt,
    extract_canny_edges,
    fit_photo_to_sdxl_size,
    prepare_xuan_paper_prewash,
)

__all__ = [
    "DEFAULT_CONTROLNET_CANNY_ID",
    "DEFAULT_NEG_PROMPT",
    "DEFAULT_PHOTO_PROMPT",
    "PhotoToShuiMoConverter",
    "build_photo_shuimo_prompt",
    "extract_canny_edges",
    "fit_photo_to_sdxl_size",
    "prepare_xuan_paper_prewash",
]
