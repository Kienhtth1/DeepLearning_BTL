# Class Consistency trên Fashion-MNIST

| Lớp | Mốc ảnh thật (Real Test) | cDCGAN | CVAE |
|---|---:|---:|---:|
| **Tổng thể** | 95.57% | 89.14% | 76.80% |
| T-shirt/top | 92.60% | 82.40% | 81.60% |
| Trouser | 99.60% | 99.80% | 99.80% |
| Pullover | 93.00% | 76.60% | 93.60% |
| Dress | 96.10% | 92.20% | 85.00% |
| Coat | 94.70% | 83.20% | 28.80% |
| Sandal | 99.40% | 97.80% | 43.00% |
| Shirt | 85.00% | 66.40% | 59.00% |
| Sneaker | 98.50% | 95.00% | 86.20% |
| Bag | 99.80% | 98.80% | 91.00% |
| Ankle boot | 97.00% | 99.20% | 100.00% |

Cùng một ResNet-18 (kèm TTA lật ngang) chấm toàn bộ tập test thật (mốc tham chiếu) và 500 ảnh sinh mỗi lớp cho mỗi mô hình.
