| Mô hình | Họ | Có điều kiện | FID ↓ | Số ảnh FID | LPIPS ↑ | Ảnh/giây ↑ | Giây/ảnh ↓ | Tham số | Tham số khi sinh | Checkpoint (MB) | Train (giây) | Thiết bị train | Thiết bị đo | Class Acc (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VAE | VAE | Không | 64.66 | 10,000 | 0.339 | 24,997 | 4.00e-05 | 1.12M | 0.43M | 12.83 | 20.1 phút | cpu | cuda | — |
| CVAE | VAE | Có | 55.51 | 10,000 | 0.356 | 24,761 | 4.00e-05 | 1.14M | 0.45M | 13.12 | 22.5 phút | cpu | cuda | 76.80% |
| DCGAN | GAN | Không | 25.65 | 10,000 | 0.385 | 11,061 | 9.00e-05 | 1.73M | 1.07M | 19.82 | 7.7 phút | - | cuda | — |
| CDCGAN | GAN | Có | 20.83 | 10,000 | 0.395 | 8,161 | 1.23e-04 | 1.87M | 1.20M | 21.46 | 9.3 phút | - | cuda | 89.14% |
| DDPM | Diffusion | Không | 9.53 | 10,000 | 0.399 | 1.95 | 0.51 | 6.14M | 6.14M | 94.02 | 84.2 phút | - | cuda | — |

Cùng bộ phân loại CNN đạt **95.57%** trên ảnh thật (Real Test).
