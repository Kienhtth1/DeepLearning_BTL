# BTL Deep Learning - Đề tài 4: Mô hình sinh ảnh VAE, GAN và Diffusion

Cài đặt **VAE**, **DCGAN** và **DDPM (bản nhỏ)** trên cùng một tập dữ liệu, rồi so sánh
**chất lượng ảnh (FID)**, **độ đa dạng** và **chi phí tính toán (tốc độ sinh, số tham số, thời gian train)**.

| | |
|---|---|
| **Đầu vào** | Lúc train: tập ảnh. Lúc sinh: vector nhiễu ngẫu nhiên |
| **Đầu ra** | Ảnh mới cùng phân phối với dữ liệu train |
| **Dữ liệu** | Fashion-MNIST 32×32 (mặc định) · CelebA 64×64 · tranh phong cảnh thủy mặc tự thu thập |
| **Kiến thức** | Autoencoder, VAE, GAN, DDPM, FID |
| **Mở rộng** | Conditional generation · nội suy không gian ẩn · fine-tune Stable Diffusion bằng LoRA |

## Kết quả (Fashion-MNIST 32×32, FID trên 10.000 ảnh)

| Mô hình | Họ | FID ↓ | LPIPS (đa dạng) ↑ | Tốc độ sinh (GPU T4) | Tham số |
|---|---|---|---|---|---|
| VAE | VAE | 64,65 | 0,339 | ~44.800 ảnh/s | 1,12M |
| CVAE | VAE (có điều kiện) | 55,50 | 0,356 | ~44.000 ảnh/s | 1,14M |
| DCGAN | GAN | 38,39 | 0,385 | ~11.300 ảnh/s | 1,73M (G + D), G = 1,07M |
| CDCGAN | GAN (có điều kiện) | 34,80 | 0,388 | ~10.000 ảnh/s | 1,87M (G + D), G = 1,20M |
| DDPM | Diffusion | **9,78** | **0,391** | ~1 ảnh/s (1.000 bước) | 6,14M |

- **Chất lượng:** DDPM > CDCGAN > DCGAN > CVAE > VAE. Đổi lại, DDPM sinh chậm hơn GAN khoảng 11.000 lần và chậm hơn VAE khoảng 45.000 lần.
- **Độ đa dạng:** GAN (0,385-0,388) gần bằng DDPM (0,391), không có dấu hiệu mode collapse; VAE thấp nhất.
- **Thêm nhãn lớp** giúp cả VAE (FID giảm 14%) lẫn GAN (giảm 9%) gần như không tốn thêm chi phí.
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
├── main.py                   
├── requirements.txt
├── configs/
│   ├── base.yaml             
│   ├── celeba.yaml            
│   ├── vae.yaml cvae.yaml dcgan.yaml cdcgan.yaml ddpm.yaml lora_sd.yaml   
├── src/
│   ├── data/                 
│   │   ├── data_loader.py    
│   │   ├── transforms.py     
│   │   ├── custom_dataset.py  
│   │   └── prepare.py         
│   ├── models/
│   │   ├── base.py           
│   │   ├── vae.py             
│   │   ├── dcgan.py cdcgan.py 
│   │   └── ddpm.py            
│   ├── training/              
│   ├── evaluation/            
│   ├── inference/             
│   └── utils/common.py       
├── hf_space/                  
├── notebooks/
│   ├── 01_data_exploration.ipynb   
│   ├── 02_vae.ipynb 02b_vae_phase3.ipynb 04_ddpm.ipynb 04b_lora_sd.ipynb
│   └── 05_evaluation_all.ipynb     
├── tests/                     
├── data/                      
├── checkpoints/               
├── outputs/                   
├── docs/                      
├── report/                    
└── slides/                    
```

## Quy ước chung

1. **Lấy dữ liệu** chỉ qua `get_dataloader` / `get_dataloader_from_config` - không tự viết loader riêng.
2. **Ảnh luôn trong [-1, 1]**, shape `(B, C, H, W)`. Decoder/Generator dùng `Tanh` ở cuối; VAE dùng MSE thay cho BCE.
3. Mô hình kế thừa `src.models.base.GenerativeModel`, có `sample(n)` trả ảnh trong [-1, 1] - để Phase 4 đánh giá chung một đoạn code.
4. **Cùng seed (42) và cùng cách chia train/val** để so sánh công bằng.
5. Không commit dữ liệu, checkpoint `.pth` - lưu trên Google Drive chung của nhóm.

## Dùng data loader trong code của bạn

```python
from src.data import get_dataloader, denormalize
from src.utils import load_config, set_seed

cfg = load_config("configs/vae.yaml")          
set_seed(cfg["seed"])
loader, info = get_dataloader("fashion_mnist", split="train", batch_size=128)
print(info.channels, info.image_size, info.num_classes)   # 1 32 10

for x, y in loader:          # x ∈ [-1, 1], shape (128, 1, 32, 32)
    ...
```

Đổi dataset
```bash
python main.py data --config configs/celeba.yaml
python main.py data --set data.name=custom data.custom_subdir=tranh_dan_gian
python main.py data --set data.subset_size=2000 --skip-fid    
```

## Thành viên

| Họ tên | Phụ trách chính |
|---|---|
| _Trần Trung Kiên_ | Dữ liệu (Phase 1) · VAE |
| _Vũ Tuấn Nghĩa_ | DCGAN · Conditional Generation · Tính điểm FID |
| _Dương Đức Minh_ | DDPM nhỏ · Fine-tune Stable Diffusion với LoRA · Đo tốc độ sinh & chi phí tính toán |
