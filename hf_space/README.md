---
title: Classic Shui-mo Style LoRA (SDXL Base 1.0)
emoji: 🏔️
colorFrom: gray
colorTo: indigo
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
---

# Classic Shui-mo Style LoRA (SDXL Base 1.0)

Web demo sinh tranh phong cảnh thủy mặc cổ điển độ phân giải cao (`1024×1024`, `896×1152`, `1152×896`) được tinh chỉnh bằng kỹ thuật LoRA (`rank=16`, `alpha=8`) trên nền `stabilityai/stable-diffusion-xl-base-1.0` — Phần mở rộng Đề tài 4 (BTL Deep Learning).

- **Global trigger:** `classic_shuimo` (tự động chèn vào đầu prompt)
- **Tập dữ liệu:** `217` cặp ảnh–caption thủy mặc cổ điển tinh lọc từ CLAP (`3.559 → 220 → 217`)
- **Trọng số:** `Classic_ShuiMo_LoRA.safetensors` (`91,38 MB`, `0,9221%` tham số U-Net, DoRA `use_dora=True`, `rank=16`, `alpha=8`)
- **Tính năng:**
  1. **Text → Tranh Thủy Mặc:** Sinh tranh `1024×1024`, cuộn đứng `896×1152`, cuộn ngang `1152×896` với thanh chỉnh cường độ LoRA.
  2. **Ảnh Thật → Tranh Thủy Mặc:** Chuyển ảnh chụp phong cảnh / kiến trúc thật sang tranh mực tàu cổ điển nhờ **SDXL ControlNet Canny + Xuan-paper pre-wash + Img2Img + LoRA**.
