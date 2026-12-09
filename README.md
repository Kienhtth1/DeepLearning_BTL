# BTL Deep Learning - Đề tài 4: Mô hình sinh ảnh VAE, GAN và Diffusion

Cài đặt **VAE**, **DCGAN** và **DDPM (bản nhỏ)** trên cùng một tập dữ liệu, rồi so sánh
**chất lượng ảnh (FID)**, **độ đa dạng** và **chi phí tính toán (tốc độ sinh, số tham số, thời gian train)**.

| | |
|---|---|
| **Đầu vào** | Lúc train: tập ảnh. Lúc sinh: vector nhiễu ngẫu nhiên (+ nhãn lớp nếu conditional) |
| **Đầu ra** | Ảnh mới cùng phân phối với dữ liệu train |
| **Dữ liệu** | Fashion-MNIST 32×32 (mặc định) · CelebA 64×64 · ảnh tranh dân gian / trang phục tự thu thập |
| **Kiến thức** | Autoencoder, VAE, GAN, DDPM, FID |
| **Mở rộng** | Conditional generation · nội suy không gian ẩn · fine-tune Stable Diffusion bằng LoRA |

## Tiến độ

| Phase | Thời gian | Nội dung | Trạng thái |
|---|---|---|---|
| 1 | 08/11 - 11/11 | Khởi tạo dự án & tiền xử lý dữ liệu | ✅ Xong |
| 2 | 12/11 - 20/11 | Train 3 mô hình cơ sở (TV1 VAE, TV2 DCGAN, TV3 DDPM) | ✅ Xong |
| 3 | 21/11 - 27/11 | Mở rộng (CVAE + nội suy không gian ẩn, CDCGAN, LoRA Stable Diffusion) + `fid_score.py`, `benchmark.py` | ✅ Xong |
| 4 | 28/11 - 09/12 | Đánh giá trực diện 5 mô hình (`notebooks/05_evaluation_all.ipynb`) & code freeze | ✅ Xong |
| 5 | 01/12 - 09/12 | Báo cáo & slide | ⏳ |
| **Nộp** | **09/12** | | |

## Kết quả (Fashion-MNIST 32×32, FID trên 10.000 ảnh)

| Mô hình | Họ | FID ↓ | LPIPS (đa dạng) ↑ | Tốc độ sinh (GPU T4) | Tham số |
|---|---|---|---|---|---|
| VAE | VAE | 64,65 | 0,339 | ~44.800 ảnh/s | 1,12M |
| CVAE | VAE (có điều kiện) | 55,50 | 0,356 | ~44.000 ảnh/s | 1,14M |
| DCGAN | GAN | 52,66 | - | - | 1,73M (G + D) |
| CDCGAN | GAN (có điều kiện) | 40,73 | - | - | 1,38M (G + D) |
| DDPM | Diffusion | **9,78** | **0,391** | ~1 ảnh/s (1.000 bước) | 6,14M |

- **Chất lượng:** DDPM > CDCGAN > DCGAN > CVAE > VAE. Đổi lại, DDPM sinh chậm hơn VAE khoảng 45.000 lần.
- **Thêm nhãn lớp** giúp cả VAE (FID giảm 14%) lẫn GAN (giảm 23%) gần như không tốn thêm chi phí.
- Bảng đầy đủ, biểu đồ và ảnh so sánh: `python -m src.evaluation.compare_all` → `outputs/comparison/`, hoặc mở [`notebooks/05_evaluation_all.ipynb`](notebooks/05_evaluation_all.ipynb).

Chi tiết từng phase và checklist: [`docs/PHASE_PLAN.md`](docs/PHASE_PLAN.md) · Quy trình làm việc nhóm: [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md)

## Cài đặt nhanh

```bash
git clone https://github.com/Kienhtth1/DeepLearning_BTL.git
cd DeepLearning_BTL
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py data      # tải Fashion-MNIST, kiểm tra, lưu ảnh mẫu, export ảnh thật cho FID
pytest -q                # chạy kiểm thử
```

Trên **Google Colab**: `!git clone ...`, `%cd DeepLearning_BTL`, `!pip install -r requirements.txt`, `!python main.py data`.

## Cấu trúc thư mục

```
DeepLearning_BTL/
├── main.py                    # điểm chạy chung: data | train | sample | evaluate
├── requirements.txt
├── configs/
│   ├── base.yaml              # cấu hình dữ liệu dùng chung (seed, dataset, batch size...)
│   ├── celeba.yaml            # ghi đè để chạy CelebA 64×64
│   ├── vae.yaml cvae.yaml dcgan.yaml cdcgan.yaml ddpm.yaml lora_sd.yaml   # siêu tham số từng mô hình
├── src/
│   ├── data/                  # ✅ PHASE 1
│   │   ├── data_loader.py     #    get_dataloader() - API dữ liệu duy nhất cho cả nhóm
│   │   ├── transforms.py      #    tiền xử lý chuẩn: resize, crop, chuẩn hoá [-1, 1]
│   │   ├── custom_dataset.py  #    đọc ảnh tự thu thập, tự loại ảnh hỏng
│   │   └── prepare.py         #    kiểm tra dữ liệu + export ảnh thật cho FID
│   ├── models/
│   │   ├── base.py            #    giao diện chung GenerativeModel (training_loss, sample)
│   │   ├── vae.py             #    VAE / CVAE - TV1
│   │   ├── dcgan.py cdcgan.py #    DCGAN / CDCGAN - TV2
│   │   └── ddpm.py            #    DDPM - TV3
│   ├── training/              # train_vae.py, train_dcgan.py, train_cdcgan.py, train_ddpm.py, train_lora_sd.py
│   ├── evaluation/            # fid_score.py, benchmark.py, eval_vae.py, eval_ddpm.py, eval_gan.py,
│   │                          # latent_analysis.py, compare_all.py (Phase 4)
│   └── utils/common.py        # seed, device, đọc config, lưu lưới ảnh
├── notebooks/
│   ├── 01_data_exploration.ipynb   # dữ liệu
│   ├── 02_vae.ipynb 02b_vae_phase3.ipynb 04_ddpm.ipynb 04b_lora_sd.ipynb
│   └── 05_evaluation_all.ipynb     # Phase 4 - so sánh 5 mô hình
├── tests/                     # pytest -q
├── data/                      # KHÔNG commit dữ liệu - xem data/README.md
├── checkpoints/               # file .pth (không commit, lưu Drive)
├── outputs/                   # ảnh sinh, biểu đồ
├── docs/                      # kế hoạch, quy trình nhóm
├── report/                    # report.pdf (Phase 5)
└── slides/                    # presentation.pptx (Phase 5)
```

## Quy ước chung (mọi người phải theo)

1. **Lấy dữ liệu** chỉ qua `get_dataloader` / `get_dataloader_from_config` - không tự viết loader riêng.
2. **Ảnh luôn trong [-1, 1]**, shape `(B, C, H, W)`. Decoder/Generator dùng `Tanh` ở cuối; VAE dùng MSE thay cho BCE.
3. Mô hình kế thừa `src.models.base.GenerativeModel`, có `sample(n)` trả ảnh trong [-1, 1] - để Phase 4 đánh giá chung một đoạn code.
4. **Cùng seed (42) và cùng cách chia train/val** (đã cố định trong code) để so sánh công bằng.
5. Không commit dữ liệu, checkpoint `.pth` - lưu trên Google Drive chung của nhóm.

## Dùng data loader trong code của bạn

```python
from src.data import get_dataloader, denormalize
from src.utils import load_config, set_seed

cfg = load_config("configs/vae.yaml")          # kế thừa base.yaml
set_seed(cfg["seed"])
loader, info = get_dataloader("fashion_mnist", split="train", batch_size=128)
print(info.channels, info.image_size, info.num_classes)   # 1 32 10

for x, y in loader:          # x ∈ [-1, 1], shape (128, 1, 32, 32)
    ...
```

Đổi dataset không cần sửa code:
```bash
python main.py data --config configs/celeba.yaml
python main.py data --set data.name=custom data.custom_subdir=tranh_dan_gian
python main.py data --set data.subset_size=2000 --skip-fid    # debug nhanh
```

## Thành viên

| | Họ tên | Phụ trách chính |
|---|---|---|
| TV1 | _(điền tên)_ | Dữ liệu (Phase 1) · VAE |
| TV2 | _(điền tên)_ | DCGAN |
| TV3 | _(điền tên)_ | DDPM |
