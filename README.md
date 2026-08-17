# Phát hiện cháy rừng trên ảnh vệ tinh Sentinel-2 đa phổ

> **Wildfire Detection on Sentinel-2 Multispectral Satellite Imagery**
>
> Đồ án cuối kỳ môn **Xử lý ảnh số** — Nhóm 11
>
> | Họ tên | MSSV |
> |---|---|
> | Trần Quang Toản | 23110158 |
> | Trần Văn Tưởng | 23110170 |
>
> Giảng viên hướng dẫn: ThS. Võ Lê Phúc Hậu

## Mục lục

1. [Giới thiệu đề tài](#1-giới-thiệu-đề-tài)
2. [Tổng quan lý thuyết xử lý ảnh](#2-tổng-quan-lý-thuyết-xử-lý-ảnh)
3. [Mô tả bài toán và dataset](#3-mô-tả-bài-toán-và-dataset)
4. [Phương pháp đề xuất](#4-phương-pháp-đề-xuất)
5. [Thực nghiệm và kết quả](#5-thực-nghiệm-và-kết-quả)
6. [Demo ứng dụng web](#6-demo-ứng-dụng-web)
7. [Kết luận và hướng phát triển](#7-kết-luận-và-hướng-phát-triển)
8. [Cài đặt và hướng dẫn chạy](#8-cài-đặt-và-hướng-dẫn-chạy)
9. [Cấu trúc project](#9-cấu-trúc-project)
10. [Tài liệu tham khảo](#10-tài-liệu-tham-khảo)

## 1. Giới thiệu đề tài

Biến đổi khí hậu làm gia tăng tần suất và cường độ cháy rừng trên toàn cầu. Việc phát hiện và khoanh vùng cháy sớm, chính xác từ ảnh vệ tinh là yếu tố then chốt giúp cơ quan chức năng triển khai ứng cứu kịp thời, đánh giá thiệt hại và lập kế hoạch phục hồi.

### 1.1. Mục tiêu

- Xây dựng pipeline xử lý ảnh đa phổ Sentinel-2: đọc dữ liệu → chuẩn hóa → tăng cường → mô hình.
- Triển khai và so sánh 3 baseline truyền thống (V1 Otsu, V2 NBR cố định, V3 NBR + NDWI) và 2 model deep learning (U-Net, UPerNet).
- Đánh giá định lượng bằng IoU, Dice/F1, Precision, Recall.
- Ước tính diện tích cháy với hiệu chỉnh vĩ độ.
- Demo web bằng Streamlit; so sánh với paper gốc IGARSS 2023.

**Input:** ảnh Sentinel-2 L2A định dạng GeoTIFF, 12 band đa phổ, kích thước bất kỳ.
**Output:** mask nhị phân (1 = cháy, 0 = không cháy) + tổng diện tích cháy (m²/ha/km²) + danh sách từng cụm cháy.

### 1.2. Đóng góp của nhóm

- Baseline truyền thống 3 phiên bản cải tiến có hệ thống, đo lường được; đề xuất **V3 = NBR + NDWI** (đo lường cháy + loại mặt nước).
- **Vượt kết quả paper gốc** ở cấu hình tương đương: UPerNet đạt F1 91.06%, U-Net đạt F1 87.64% (paper UPerNet-scratch: 82.33%).
- Mô-đun ước tính diện tích có hiệu chỉnh vĩ độ, làm việc đúng ở mọi vĩ độ.
- Web app tương tác cho phép upload ảnh Sentinel-2.

## 2. Tổng quan lý thuyết xử lý ảnh

### 2.1. Kỹ thuật xử lý ảnh nền tảng được sử dụng

| Kỹ thuật | Vai trò trong đồ án |
|---|---|
| Lọc Gaussian 5×5 | Giảm nhiễu band NIR, SWIR2, Green trước khi tính chỉ số |
| Histogram Equalization | Kéo giãn giá trị NBR trước Otsu (baseline V1) |
| Thresholding (Otsu / cố định) | Chuyển ảnh chỉ số thành mask nhị phân |
| Morphology (Opening 3×3, Closing 5×5) | Loại đốm nhiễu lẻ tẻ, lấp lỗ trong vùng cháy |
| Tách kênh | Trích B8 (NIR), B12 (SWIR2), B3 (Green) từ tensor 12 band |

### 2.2. Ảnh viễn thám đa phổ Sentinel-2

Sentinel-2 (ESA, từ 2015) thu nhận ảnh ở 13 dải phổ, trong đó 12 band được dùng trong dataset. Khác biệt cốt lõi so với ảnh RGB là các dải hồng ngoại **NIR (B8)** và **SWIR (B11, B12)** — mang thông tin về thực vật khỏe, thực vật cháy, đất ẩm, mặt nước mà mắt thường không nhìn thấy.

### 2.3. Chỉ số phổ cho phát hiện cháy

```
NBR  = (NIR − SWIR2) / (NIR + SWIR2 + ε)     # Rừng khỏe: +0.5..+0.8 | Vùng cháy: −0.2..−0.5
NDWI = (Green − NIR) / (Green + NIR + ε)     # Mặt nước: > 0 | Đất khô, thực vật: < 0
```

### 2.4. Học sâu cho phân vùng ảnh

- **U-Net** (MICCAI 2015): encoder-decoder đối xứng với skip connection, mạnh trên dataset nhỏ.
- **UPerNet** (ECCV 2018): ResNet-50 + Pyramid Spatial Pooling + FPN decoder — kiến trúc của paper gốc IGARSS 2023.

## 3. Mô tả bài toán và dataset

### 3.1. Dataset Wildfires-CEMS

Nguồn: [Hugging Face `links-ads/wildfires-cems`](https://huggingface.co/datasets/links-ads/wildfires-cems) (Arnaudo et al., IGARSS 2023). Các vụ cháy thực tại châu Âu do Copernicus EMS kích hoạt, ground truth do chuyên gia viễn thám khoanh vẽ thủ công; chia tập đảm bảo không trùng sự kiện EMSR.

| Tập | Số sample | Số EMSR | % có cháy | % pixel cháy |
|---|---|---|---|---|
| Train | 281 | 129 | 99.3% | 22.69% |
| Validation | 53 | 15 | 90.6% | 13.44% |
| Test | 99 | 27 | 88.9% | 8.71% |
| **Tổng** | **433** | **171** | 95.8% | 18.17% |

Mỗi sample gồm: `S2L2A.tif` (12-band input), `DEL.tif` (mask GT), `GRA.tif` (DEM), `ESA_LC.tif` (lớp phủ), `CM.tif` (cloud mask). Tổng dung lượng ~18.4 GB.

Tỷ lệ pixel cháy giảm dần từ train (22.69%) xuống test (8.71%) — tập test nhiều ảnh cháy nhỏ và không cháy hơn, mô phỏng đúng tình huống triển khai thực tế.

### 3.2. Kiểm chứng dữ liệu đầu vào

Pipeline không giả định mà **kiểm chứng thứ tự band** bằng sanity-check định lượng: NBR trung bình vùng cháy = −0.221, vùng không cháy = +0.331 (mẫu EMSR207) — đúng cơ sở vật lý "cháy làm giảm NIR, tăng SWIR", xác nhận band đã đọc đúng thứ tự.

## 4. Phương pháp đề xuất

### 4.1. Tiền xử lý dữ liệu

- **Chuẩn hóa:** clip reflectance về [0, 1.5] rồi chia 1.5 → [0, 1].
- **Augmentation (chỉ train):** random crop 256×256, lật ngang/dọc (p=0.5), xoay 0°/90°/180°/270°. **Không dùng ColorJitter** vì giá trị phổ hồng ngoại mang ý nghĩa vật lý.

### 4.2. Phương pháp truyền thống (Baseline)

| Phiên bản | Pipeline | Kết quả test |
|---|---|---|
| V1 | NBR → Histogram Equalize → **Otsu** → Morphology | F1 = 25.85% — thất bại (Otsu không hiểu ngữ nghĩa "cháy") |
| V2 | NBR < **−0.10** (grid search trên val) → Morphology | F1 = 55.90% — còn nhầm sông hồ thành cháy |
| **V3** | **NBR < −0.10 AND NOT (NDWI > 0)** → Morphology | **F1 = 78.94%** — NDWI loại mặt nước, precision tăng gần 2 lần |

### 4.3. Phương pháp Deep Learning

| Model | Kiến trúc | Tham số |
|---|---|---|
| U-Net | Encoder-decoder 4 mức (64→1024 kênh), skip connection, `in_channels=12` | 31.04M |
| UPerNet | ResNet-50 + PSP + FPN (thư viện SMP), train from scratch | 37.31M |

Cấu hình chung để so sánh công bằng: patch 256×256, loss **BCE + Dice (50/50)**, optimizer Adam (lr 5e-4, weight decay 1e-5), early stopping.

**Sliding window inference:** trượt cửa sổ 256×256 với stride 128 (chồng lấp 50%), trung bình probability từng pixel → ngưỡng 0.5 → mask. Nhờ đó áp dụng được cho ảnh kích thước bất kỳ.

### 4.4. Pipeline tổng thể

```
INPUT (GeoTIFF 12 band)
  → TIỀN XỬ LÝ (clip, normalize, augmentation)
  → SLIDING WINDOW (256×256, stride 128)
  → MODEL (V3 | U-Net | UPerNet)
  → HẬU XỬ LÝ (threshold 0.5, connected components)
  → TÍNH DIỆN TÍCH (hiệu chỉnh vĩ độ → m²/ha/km²)
  → OUTPUT (mask + bảng diện tích từng cụm)
```

## 5. Thực nghiệm và kết quả

### 5.1. Kết quả segmentation trên test set (toàn ảnh, mức pixel)

| Model | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Baseline V1 (Otsu) | 15.12% | 89.06% | 25.85% | 14.84% |
| Baseline V2 (NBR) | 44.30% | 75.71% | 55.90% | 38.79% |
| Baseline V3 (NBR + NDWI) | 82.53% | 75.66% | 78.94% | 65.22% |
| U-Net (v2) | 81.16% | **95.25%** | 87.64% | 78.00% |
| **UPerNet (v2)** | **90.49%** | 91.64% | **91.06%** | **83.59%** |

### 5.2. So sánh với paper gốc IGARSS 2023

| Phương pháp | F1 | IoU | Pretrained |
|---|---|---|---|
| Paper — UPerNet RN50 scratch | 82.33% | 70.94% | Không |
| Paper — SegFormer B3 scratch | 89.01% | 80.22% | Không |
| Paper — UPerNet RN50 MTL pretrained | 91.86% | 84.94% | Có |
| **Nhóm — U-Net (v2)** | 87.64% | 78.00% | Không |
| **Nhóm — UPerNet (v2)** | **91.06%** | **83.59%** | **Không** |

UPerNet của nhóm vượt mọi cấu hình train-from-scratch của paper, tiệm cận trần pretrained-đa-nhiệm mà không cần pretrained.

### 5.3. Phân tích theo từng ảnh

- **U-Net** ổn định nhất theo từng ảnh (IoU per-image 0.680, vượt UPerNet có ý nghĩa thống kê — Wilcoxon p = 0.012) và **vượt trội ở đám cháy nhỏ** (<1% diện tích: Dice 0.546 so với 0.346).
- **UPerNet** khoanh chính xác hơn ở đám cháy vừa–lớn, đạt độ chính xác pixel cao nhất.
- Cả hai model học sâu đều vượt baseline V3 (p < 0.0001).

### 5.4. Phân loại có/không cháy cấp ảnh (156 patches)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline V3 | 85.26% | 75.00% | 96.92% | 84.56% |
| U-Net (v2) | 92.95% | 85.53% | **100%** | 92.20% |
| **UPerNet (v2)** | **98.72%** | **100%** | 96.92% | **98.44%** |

UPerNet không báo nhầm patch nào (0 FP); U-Net không bỏ sót đám cháy nào (0 FN). Ưu tiên không bỏ sót → U-Net; ưu tiên ít báo động giả → UPerNet.

### 5.5. Ước tính diện tích cháy (88 ảnh test có cháy)

Diện tích = số pixel cháy × diện tích thật mỗi pixel, chuyển từ độ sang mét có hiệu chỉnh vĩ độ:

```
dx = |Δlng| × 111,320 × cos(vĩ độ trung tâm)
dy = |Δlat| × 110,540
pixel_area = dx × dy
```

| Model | MAE (ha) | Sai số trung vị |
|---|---|---|
| Baseline V3 | 434.13 | 21.6% |
| U-Net | 321.37 | **13.7%** |
| **UPerNet** | **166.49** | 15.4% |

UPerNet hiệu chuẩn tốt nhất (R² = 0.989, bias ≈ 0) — phù hợp cho ước tính tổng diện tích. Mô-đun được kiểm chứng cả với vụ cháy ở Bắc Cực (Greenland, 67.84°N): pixel size sau hiệu chỉnh 98.81 m², sai khác <2% so với danh nghĩa.

## 6. Demo ứng dụng web

Web app xây dựng bằng **Streamlit + Plotly**:

- Chọn ảnh mẫu từ tập test (99 ảnh) hoặc upload ảnh `.tif` 12 band.
- Chọn model: Baseline V3, U-Net, UPerNet, hoặc so sánh cả 3.
- Hiển thị tương tác: RGB nền, mask cháy overlay đỏ, bounding box vàng từng cụm, hover xem chi tiết.
- Bảng tổng diện tích + bảng chi tiết từng cụm (vị trí, kích thước, số pixel); tùy chọn xem Ground Truth.
- **Validation 3 lớp** cho file upload: đuôi file `.tif/.tiff` → đúng 12 band → dải giá trị reflectance hợp lệ; giới hạn 2000×2000 pixel.

```bash
streamlit run 17_web_app.py
```

## 7. Kết luận và hướng phát triển

### 7.1. Kết luận

- Lựa chọn model phụ thuộc mục tiêu: **UPerNet** — độ chính xác pixel cao nhất (F1 91.06%) và ước tính diện tích tốt nhất (MAE 166 ha); **U-Net** — ổn định theo từng ảnh, vượt trội phát hiện cháy nhỏ/sớm.
- **Baseline V3 (NBR + NDWI)** là lựa chọn cho hệ thống chi phí thấp: F1 = 78.94% chỉ với CPU.

### 7.2. Hạn chế

- Dataset chỉ 281 ảnh train; ground truth khoanh tay có thể không pixel-precise.
- Cả 3 phương pháp đều suy giảm trên ảnh cháy rất nhỏ (<1%): Dice chỉ 0.35–0.55.

### 7.3. Hướng phát triển

- Encoder pretrained (ImageNet / SSL4EO-S12); Multitask learning (segmentation + lớp phủ đất).
- dNBR với cặp ảnh trước–sau cháy; mở rộng dataset; ablation study theo band.
- Docker hóa web app, triển khai production.

## 8. Cài đặt và hướng dẫn chạy

### 8.1. Cài môi trường

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
```

> Nếu có GPU NVIDIA, cài PyTorch bản CUDA trước để tăng tốc train (xem [pytorch.org](https://pytorch.org/get-started/locally/)). Không có GPU vẫn chạy được baseline V3 và inference trên CPU.

### 8.2. Tải dataset

```bash
python run.py
```

hoặc tải trực tiếp từ [Hugging Face `links-ads/wildfires-cems`](https://huggingface.co/datasets/links-ads/wildfires-cems) và giải nén vào thư mục `wildfires-cems/`.

> ⚠️ Dataset (~18.4 GB) và model weights (`best_model.pt`) **không kèm theo repo** do vượt giới hạn dung lượng của GitHub. Chạy script train để tạo lại weights.

### 8.3. Chạy theo thứ tự

```bash
python 01_explore_data.py             # Khám phá dữ liệu
python 02_preprocessing.py            # Kiểm tra pipeline tiền xử lý
python 07_baseline_traditional.py     # Baseline V1 (Otsu)
python 07b_baseline_improved.py       # Baseline V2 (NBR cố định)
python 07c_baseline_v3.py             # Baseline V3 (NBR + NDWI)
python 08_train_unet_v2.py            # Train U-Net
python 12_train_upernet_v2.py         # Train UPerNet
python 18_danh_gia_tong_hop.py        # Đánh giá tổng hợp + kiểm định thống kê
python 14_thong_ke_dien_tich_test.py  # Thống kê sai số diện tích
streamlit run 17_web_app.py           # Web app demo
```

## 9. Cấu trúc project

```
├── 01_explore_data.py            # EDA — khám phá dữ liệu
├── 02_preprocessing.py           # Pipeline tiền xử lý
├── 05_read_multispectral.py      # Đọc ảnh đa phổ + metadata địa lý
├── 06_dataloader.py              # Dataset/DataLoader + augmentation
├── 07_baseline_traditional.py    # Baseline V1 (Otsu)
├── 07b_baseline_improved.py      # Baseline V2 (NBR ngưỡng cố định)
├── 07c_baseline_v3.py            # Baseline V3 (NBR + NDWI) — đề xuất chính
├── 08_train_unet.py              # Train U-Net (v1)
├── 08_train_unet_v2.py           # Train U-Net (v2)
├── 09_compare_models.py          # So sánh các phương pháp
├── 10_classification_test.py     # Phân loại có/không cháy cấp ảnh
├── 12_train_upernet_segformer.py # Train UPerNet / SegFormer
├── 12_train_upernet_v2.py        # Train UPerNet (v2)
├── 13_tinh_dien_tich.py          # Ước tính diện tích cháy
├── 14_thong_ke_dien_tich_test.py # Thống kê sai số diện tích trên test
├── 16_thong_ke_chi_tiet.py       # Thống kê chi tiết theo mức độ cháy
├── 17_web_app.py                 # Web app Streamlit
├── 18_danh_gia_tong_hop.py       # Đánh giá tổng hợp + kiểm định thống kê
├── ket_qua_*/                    # Kết quả: ảnh minh họa, confusion matrix, số liệu
├── wildfires-cems/               # Dataset (không kèm repo — tự tải)
├── requirements.txt
└── BaoCao_PhatHienChayRung_Nhom11_FINAL.docx   # Báo cáo đầy đủ
```

## 10. Tài liệu tham khảo

1. L. Arnaudo, R. Ferrari, F. Cermelli, *Robust Burned Area Delineation through Multitask Learning*, IEEE IGARSS 2023.
2. O. Ronneberger, P. Fischer, T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
3. T. Xiao et al., *Unified Perceptual Parsing for Scene Understanding*, ECCV 2018.
4. C. H. Key, N. C. Benson, *Landscape Assessment (LA)*, USDA Forest Service, 2006.
5. S. K. McFeeters, *The Use of NDWI in the Delineation of Open Water Features*, Int. J. Remote Sensing, 1996.
6. N. Otsu, *A Threshold Selection Method from Gray-Level Histograms*, IEEE Trans. SMC, 1979.
7. European Space Agency, *Sentinel-2 User Handbook*, 2015.
8. [Copernicus Emergency Management Service](https://emergency.copernicus.eu/mapping)
9. [Segmentation Models PyTorch](https://github.com/qubvel/segmentation_models.pytorch)
