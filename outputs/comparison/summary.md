| Mô hình | Họ | Có điều kiện | FID ↓ | Số ảnh FID | LPIPS ↑ | Ảnh/giây ↑ | Giây/ảnh ↓ | Tham số | Tham số khi sinh | Checkpoint (MB) | Train (giây) | Thiết bị train | Thiết bị đo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VAE | VAE | Không | 64.65 | 10,000 | 0.339 | 44,773 | 2.20e-05 | 1.12M | 1.12M | 12.83 | 20.1 phút | cpu | cuda |
| CVAE | VAE | Có | 55.50 | 10,000 | 0.356 | 43,954 | 2.30e-05 | 1.14M | 1.14M | 13.12 | 22.5 phút | cpu | cuda |
| DCGAN | GAN | Không | 52.66 | 10,000 | - | - | - | 1.73M | - | - | 6.4 phút | - | - |
| CDCGAN | GAN | Có | 40.73 | 10,000 | - | - | - | 1.38M | - | - | 5.6 phút | - | - |
| DDPM | Diffusion | Không | 9.78 | 10,000 | 0.391 | 0.99 | 1.01 | 6.14M | 6.14M | 94.02 | 84.2 phút | - | cuda |
