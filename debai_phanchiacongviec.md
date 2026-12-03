# Đề tài 4. Mô hình sinh ảnh: VAE, GAN và Diffusion

## 1. Tổng quan đề tài

**Mô tả:** Cài đặt ba loại mô hình sinh trên cùng một tập dữ liệu, rồi so sánh chất lượng ảnh, độ đa dạng và chi phí tính toán.

* **Đầu vào:** Lúc huấn luyện là tập ảnh; lúc sinh là vector nhiễu ngẫu nhiên (có thể kèm nhãn lớp nếu làm conditional).
* **Đầu ra:** Ảnh mới được sinh ra, cùng phân phối với dữ liệu huấn luyện.
* **Dữ liệu:** CelebA ($64 \times 64$), Fashion-MNIST, hoặc ảnh tranh dân gian / trang phục truyền thống tự thu thập.
* **Kiến thức liên quan:** Autoencoder, VAE, GAN, DDPM, FID.
* **Yêu cầu tối thiểu:** Mỗi thành viên cài một mô hình (VAE, DCGAN, DDPM nhỏ); so sánh bằng FID, tốc độ sinh và độ đa dạng.
* **Mở rộng:** Conditional generation; nội suy trong không gian ẩn; fine-tune Stable Diffusion bằng LoRA theo một phong cách riêng.
* **Phân công gợi ý:** Mỗi người một mô hình; cả nhóm cùng làm phần đánh giá.

---

## 2. Bảng tổng hợp phân công công việc

| Thành viên | Mô hình đảm nhận | Phần mở rộng đảm nhận | Phân công phụ trách chung |
| :--- | :--- | :--- | :--- |
| **Thành viên 1** | VAE | Nội suy không gian ẩn (Latent space interpolation) | Tiền xử lý dữ liệu & Chuẩn hóa đầu vào |
| **Thành viên 2** | DCGAN | Conditional Generation | Cài đặt & Tính toán điểm FID |
| **Thành viên 3** | DDPM nhỏ | Fine-tune Stable Diffusion với LoRA | Đo tốc độ sinh & Chi phí tính toán |

---

## 3. Kế hoạch và tiến độ thực hiện

| Giai đoạn | Thời gian | Nội dung công việc | Sản phẩm đầu ra (Deliverables) | Phụ trách |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | 08/11 – 11/11 | Khởi tạo dự án & Tiền xử lý dữ liệu | `data_loader.py`, dataset hoàn chỉnh | **TV1** + Cả nhóm |
| **Phase 2** | 12/11 – 20/11 | Train 3 mô hình cơ sở | Checkpoint `.pth` VAE, DCGAN, DDPM | **TV1** (VAE), **TV2** (GAN), **TV3** (Diffusion) |
| **Phase 3** | 21/11 – 27/11 | Làm Phần mở rộng & Code tính FID/Speed | Interpolation, CGAN, LoRA, `fid_score.py`, `benchmark.py` | Chia theo chuyên môn |
| **Phase 4** | 28/11 – 30/11 | Đánh giá trực diện & Code Freeze | Notebook `05_evaluation_all.ipynb`, `main.py` | **Cả nhóm** |
| **Phase 5** | 01/12 – 04/12 | Viết báo cáo & Làm Slide thuyết trình | `report.pdf`, `presentation.pptx` | **Cả nhóm** |
| **DỰ PHÒNG** | **05/12 – 08/12** | **Khoảng đệm an toàn / Fix lỗi phát sinh** | **Dự phòng sự cố train chậm / sửa báo cáo** | **Cả nhóm** |
| **HẠN NỘP** | **09/12** | **Nộp bài chính thức** | **Bàn giao 100%** | **Cả nhóm** |