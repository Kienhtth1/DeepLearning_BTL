# Nhóm 19 · Đề tài 4 — Mô hình sinh ảnh VAE, GAN và Diffusion

Học phần Học sâu, Viện Trí tuệ Nhân tạo, Trường Đại học Công nghệ, ĐHQGHN. Nhóm so sánh năm mô hình trên Fashion-MNIST 32×32 và khảo sát sinh ảnh theo nhãn, nội suy không gian ẩn, tinh chỉnh SDXL cho tranh thủy mặc.

[Báo cáo PDF](Nhom19_DeTai04.pdf) · [Slide thuyết trình](https://docs.google.com/presentation/d/1wU_UDks1LkfCGvyKzIX3_fBpngdd9GkbaSAHODECSyI/edit?usp=drivesdk) · [Trọng số trên Google Drive](https://drive.google.com/drive/folders/15fsbGtpXjLhFkZhYWxAnatLU_IK5_TDs) · [Bảng kết quả](notebooks/05_evaluation_all.ipynb) · [Đánh giá có điều kiện](notebooks/05b_conditional.ipynb)

## Cài đặt

Dùng Python 3.11–3.13 và chạy lệnh từ gốc kho. Nhóm đã kiểm tra bằng Python 3.13 trên Windows. Để dùng CUDA, cài cặp PyTorch và torchvision tương thích với GPU trước khi cài các gói còn lại.

```bash
git clone https://github.com/Kienhtth1/DeepLearning_BTL.git
cd DeepLearning_BTL
python -m venv .venv
```

Kích hoạt bằng `.venv\Scripts\Activate.ps1` trên PowerShell hoặc `source .venv/bin/activate` trên Linux/macOS.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q -rs
```

## Tái tạo Bảng 2 trong báo cáo

```bash
python -m src.evaluation.compare_all --report
```

Lệnh trên chỉ đọc các tệp `outputs/*_eval.json`, `*_benchmark.json` và `*_train_log.json`. Có thể chạy trên CPU ngay sau khi cài đặt, không cần tải dữ liệu hay trọng số. Lệnh `python -m src.evaluation.compare_all` xuất lại bảng chi tiết CSV, JSON, Markdown và các biểu đồ trong [outputs/comparison](outputs/comparison).

| Mô hình | Epoch | FID ↓ | LPIPS ↑ | Ảnh/s ↑ | Khi sinh | Tổng | VRAM (MiB) | Train (phút) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VAE | 30 | 64,66 | 0,339 | 33.558,70 | 428.737 | 1.118.081 | 39,07 | 20,05 |
| CVAE | 30 | 55,51 | 0,356 | 32.789,82 | 449.217 | 1.143.681 | 39,53 | 22,53 |
| DCGAN | 23 | 25,65 | 0,385 | 11.060,69 | 1.066.880 | 1.727.809 | 32,29 | 7,70 |
| cDCGAN | 29 | 20,83 | 0,395 | 8.160,56 | 1.198.272 | 1.870.465 | 33,79 | 9,30 |
| DDPM | 24 | 9,53 | 0,399 | 1,95 | 6.137.985 | 6.137.985 | 465,70 | 84,18 |

Mỗi mô hình huấn luyện 30 epoch. Cột Epoch ghi checkpoint được chọn. FID so sánh 10.000 ảnh sinh với 10.000 ảnh test. LPIPS dùng AlexNet trên 2.000 cặp từ 1.000 ảnh sinh. Cột Khi sinh chỉ tính bộ giải mã VAE/CVAE (gồm `fc_dec`), Generator của GAN hoặc toàn bộ SmallUNet. Tốc độ và VRAM phụ thuộc thiết bị, kích thước lô và tải của GPU. Thời gian train đo trên các máy khác nhau.

## Dữ liệu và trọng số

```bash
python main.py data
```

Lần đầu, torchvision tải Fashion-MNIST vào `data/raw/`. Ảnh xám được đổi kích thước từ 28×28 thành 32×32 và chuẩn hóa về [−1, 1]. Chia 54.000 ảnh train và 6.000 ảnh validation với seed 1234. Tập test có 10.000 ảnh, xuất vào `data/processed/fashion_mnist_32/fid_real/`. Seed mặc định khi huấn luyện và lấy mẫu là 42. Dùng `--skip-fid` nếu chỉ cần xem ảnh. Xem [hướng dẫn dữ liệu](data/README.md) cho CelebA và ảnh riêng.

Tải năm tệp `*_best.pth` từ [Checkpoint_DL](https://drive.google.com/drive/folders/15fsbGtpXjLhFkZhYWxAnatLU_IK5_TDs) vào đúng vị trí dưới đây. Không cần `ddpm_last.pth`. Tệp LoRA là tùy chọn.

```text
checkpoints/
├── vae_best.pth
├── cvae_best.pth
├── dcgan_best.pth
├── cdcgan_best.pth
├── ddpm_best.pth
└── lora_sd/Classic_ShuiMo_LoRA.safetensors
```

Các tệp trọng số được giữ ngoài Git. Nếu đóng gói LoRA thành ZIP, chỉ lưu bản tải về hoặc chia sẻ qua Drive.

### Bộ dữ liệu CLAP cho LoRA

Bộ CLAP đã lọc được cung cấp riêng, ngoài kho Git. Nếu chỉ chạy năm mô hình Fashion-MNIST hoặc xem kết quả đã lưu, bạn có thể bỏ qua phần này.

Giải nén và đặt thư mục `CLAP_Classic_ShuiMo_Cleaned/` **ngay tại gốc dự án**, cùng cấp với `main.py`, `configs/` và `data/`. Giữ nguyên cấu trúc sau để [cấu hình LoRA](configs/lora_sd.yaml) và [notebook 04b](notebooks/04b_lora_sd.ipynb) tìm được dữ liệu.

```text
DeepLearning_BTL/
├── main.py
├── configs/
├── data/
└── CLAP_Classic_ShuiMo_Cleaned/
    ├── accepted/
    │   └── images/                         # 220 ảnh JPG
    ├── normalized/
    │   └── captions/                       # 220 chú thích TXT
    └── metadata/
        ├── caption_audit_metadata.csv
        └── scroll_dedup_decisions.json
```

Nếu sau khi giải nén có hai thư mục `CLAP_Classic_ShuiMo_Cleaned/` lồng nhau, chuyển thư mục bên trong ra gốc dự án. Từ thư mục chứa `main.py`, kiểm tra dữ liệu trước khi huấn luyện bằng lệnh sau.

```bash
python -m src.training.train_lora_sd --preflight-only --output-dir runs/clap_preflight
```

Khi kiểm tra thành công, chương trình trả về `preflight_passed` và ghi danh sách chia tập vào `runs/clap_preflight/dataset_manifest.csv`. Giữ đủ 220 cặp ảnh và chú thích. Cấu hình mặc định tự loại 3 mẫu cần xem xét, còn 195 cặp huấn luyện và 22 cặp xác thực.

Nếu lưu dữ liệu ở nơi khác, thêm `--dataset-root "đường_dẫn/CLAP_Classic_ShuiMo_Cleaned"` vào cả lệnh kiểm tra và lệnh huấn luyện. Với notebook 04b, đặt `dataset.dataset_root_local` trong `configs/lora_sd.yaml` trỏ tới thư mục trực tiếp chứa `metadata/`.

## Huấn luyện và sinh ảnh

Mỗi lệnh train dưới đây chạy từ đầu và có thể thay checkpoint, log và ảnh cùng tên. Giữ bản kết quả nộp bài riêng nếu chạy lại.

```bash
python main.py train --config configs/vae.yaml
python main.py train --config configs/cvae.yaml
python main.py train --config configs/dcgan.yaml
python main.py train --config configs/cdcgan.yaml
python main.py train --config configs/ddpm.yaml
```

Để sinh ảnh từ checkpoint tốt nhất, thay tên cấu hình tương ứng. Với cDCGAN, có thể chỉ định nhãn từ 0 đến 9.

```bash
python main.py sample --config configs/vae.yaml --n-samples 16
python main.py sample --config configs/cdcgan.yaml --class-id 8 --n-samples 16
python main.py sample --config configs/ddpm.yaml --n-samples 16
```

## Đo lại từ trọng số

Cần chạy `python main.py data` trước. Lần đầu cần Internet để tải trọng số Inception-v3 và AlexNet. Nên dùng GPU, đặc biệt với DDPM có 1.000 bước khử nhiễu.

```bash
python -m src.evaluation.eval_vae --ckpt checkpoints/vae_best.pth
python -m src.evaluation.eval_vae --ckpt checkpoints/cvae_best.pth
python -m src.evaluation.eval_gan --model dcgan
python -m src.evaluation.eval_gan --model cdcgan
python -m src.evaluation.eval_ddpm --ckpt checkpoints/ddpm_best.pth
python -m src.evaluation.compare_all --report
```

Các lệnh đánh giá ghi lại `*_eval.json` và `*_benchmark.json` trong `outputs/`. Muốn chỉ đo FID, dùng `python main.py evaluate --all` cho các checkpoint có sẵn hoặc `python main.py evaluate --config configs/cvae.yaml` cho một mô hình. Kết quả riêng trong `outputs/fid_results.json` không được ghép vào Bảng 2.

### Sinh có điều kiện và nội suy

[Notebook 05b](notebooks/05b_conditional.ipynb) hiển thị lưới ảnh, [độ khớp theo lớp](outputs/conditional/class_consistency.md) và ma trận nhầm lẫn của CVAE và cDCGAN. ResNet-18 nhận diện đúng 95,57% ảnh thật, 76,80% ảnh CVAE và 89,14% ảnh cDCGAN (500 ảnh sinh/lớp).

```bash
python -m src.evaluation.eval_conditional --n-per-class 500 --epochs 40
python -m src.evaluation.latent_analysis --ckpt checkpoints/vae_best.pth
python -m src.evaluation.latent_analysis --ckpt checkpoints/cvae_best.pth
python -m src.evaluation.gan_latent_analysis --model dcgan
python -m src.evaluation.gan_latent_analysis --model cdcgan
```

Lệnh đầu tự huấn luyện ResNet-18 nếu thiếu `checkpoints/fmnist_classifier.pth`. Tệp này chưa có trong thư mục Drive. Điểm đo với bộ phân loại huấn luyện lại có thể khác. Trong notebook, cần chủ động bật `RUN_EVAL` và bật thêm `TRAIN_CLASSIFIER` nếu thiếu bộ phân loại.

### SDXL và LoRA

- [Thí nghiệm trong báo cáo và slide](https://github.com/Kienhtth1/DeepLearning_BTL/blob/bba86616827d184d4cd49bc9321450d999dfe983/outputs/lora_sd_train_log.json) chạy 1.350 bước. Nhóm chọn ảnh ở `step_0300` theo quan sát. [Bản xuất trên Drive](https://drive.google.com/drive/folders/1C-c3mEN6ZUpmH0GOSP6accDg2SoSD7hq) ghi `step_0900` trong `training_summary.md`.
- [Thí nghiệm mới trong main](outputs/lora_sd_train_log.json) dùng DoRA, 900 bước, chọn `step_0450`. [Notebook 04b](notebooks/04b_lora_sd.ipynb) mặc định đọc kết quả của lần này. Ba mốc trên không thể dùng thay thế cho nhau để tái lập đúng ảnh.

Để huấn luyện phiên bản mới, chuẩn bị GPU, SDXL Base 1.0 và [kiểm tra bộ dữ liệu CLAP](#bộ-dữ-liệu-clap-cho-lora). Pytest bỏ qua kiểm thử tích hợp CLAP nếu thiếu bộ dữ liệu tại vị trí mặc định.

```bash
python -m src.training.train_lora_sd --config configs/lora_sd.yaml
```

## Chạy notebook

Mở [notebooks](notebooks) trong Jupyter hoặc VS Code, chọn kernel từ `.venv` và dùng **Restart Kernel and Run All** cho từng notebook. Để giữ nguyên các đầu ra đã lưu trong Git, chạy trên bản sao nếu cần lưu kết quả mới.

| Notebook | Nội dung |
|---|---|
| 01 | Khảo sát Fashion-MNIST, tự tải ảnh khi thiếu |
| 02, 02b | VAE, CVAE, tái tạo, nội suy, phân tích mã ẩn và đánh giá |
| 03, 03b | DCGAN, cDCGAN, huấn luyện và benchmark |
| 04, 04b | DDPM, EMA và SDXL với adapter |
| 05, 05b | Bảng tổng hợp, sinh ảnh theo nhãn và phân tích lỗi |
| [06](notebooks/06_slide_report_figures.ipynb) | Tạo 8 hình cho slide trong `runs/slide_figures/` và chuẩn bị hình báo cáo trong `runs/report_figures/`. Dùng `PNG_ONLY = True` nếu chỉ đọc PNG. |

Mặc định các notebook không huấn luyện lại. Các ô đã lưu hiển thị kết quả từ lần chạy của nhóm. Khi chạy lại 02, 03 và 03b với checkpoint, ảnh xem trước được tạo trong thư mục tạm. Nếu chủ động bật đánh giá hoặc nội suy mới trên Fashion-MNIST, kết quả thử nằm trong `runs/`.

## Thuyết trình và phân công công việc

| Thành viên | MSSV | Phụ trách |
|---|---|---|
| Trần Trung Kiên | 24022375 | Dữ liệu, VAE, CVAE và phân tích không gian ẩn |
| Vũ Tuấn Nghĩa | 24022418 | DCGAN, cDCGAN, FID, kiểm định nhãn và tổng hợp kết quả |
| Dương Đức Minh | 24022400 | DDPM, tốc độ, bộ nhớ, LPIPS và LoRA |

[Quy trình làm việc nhóm](docs/CONTRIBUTING.md) · [Kế hoạch dự án](docs/PHASE_PLAN.md)
