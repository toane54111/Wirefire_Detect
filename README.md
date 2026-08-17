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

## 1. Giới thiệu

Biến đổi khí hậu làm gia tăng tần suất và cường độ cháy rừng trên toàn cầu. Việc phát hiện và khoanh vùng cháy sớm, chính xác từ ảnh vệ tinh là yếu tố then chốt giúp cơ quan chức năng ứng cứu kịp thời, đánh giá thiệt hại và lập kế hoạch phục hồi.

Đồ án xây dựng hệ thống phát hiện vùng cháy rừng từ ảnh vệ tinh **Sentinel-2 Level 2A** (12 band đa phổ), so sánh **phương pháp xử lý ảnh truyền thống** với **deep learning**:

- **Input:** ảnh GeoTIFF 12 band, kích thước bất kỳ.
- **Output chính:** mask phân vùng nhị phân (1 = pixel cháy, 0 = không cháy).
- **Output phụ:** tổng diện tích cháy (m²/ha/km², có hiệu chỉnh vĩ độ) và danh sách từng cụm cháy với vị trí, kích thước.

### Đóng góp chính

- Xây dựng baseline truyền thống 3 phiên bản (V1 → V2 → V3) cải tiến có hệ thống; đề xuất **V3 = NBR + NDWI** (đo lường cháy + loại mặt nước).
- Huấn luyện và so sánh công bằng **U-Net** và **UPerNet** trên cùng cấu hình.
- **Vượt kết quả paper gốc IGARSS 2023** ở cấu hình tương đương: UPerNet đạt F1 91.06%, U-Net đạt F1 87.64% (paper UPerNet-scratch: 82.33%).
- Mô-đun ước tính diện tích cháy có hiệu chỉnh vĩ độ, hoạt động đúng ở mọi vĩ độ.
- Web app Streamlit tương tác cho phép upload ảnh Sentinel-2.

## 2. Dataset

**Wildfires-CEMS** — [Hugging Face `links-ads/wildfires-cems`](https://huggingface.co/datasets/links-ads/wildfires-cems) (Arnaudo et al., IGARSS 2023). Các vụ cháy thực tại châu Âu do Copernicus EMS kích hoạt, ground truth do chuyên gia viễn thám khoanh vẽ.

| Tập | Số sample | Số sự kiện EMSR | % pixel cháy |
|---|---|---|---|
| Train | 281 | 129 | 22.69% |
| Validation | 53 | 15 | 13.44% |
| Test | 99 | 27 | 8.71% |
| **Tổng** | **433** | **171** | 18.17% |

Mỗi sample gồm: `S2L2A.tif` (12-band input), `DEL.tif` (mask GT), `GRA.tif` (DEM), `ESA_LC.tif` (lớp phủ), `CM.tif` (cloud mask). Tổng dung lượng ~18.4 GB.

> ⚠️ Dataset **không kèm theo repo** (quá lớn). Tải bằng script `run.py` hoặc trực tiếp từ Hugging Face, giải nén vào thư mục `wildfires-cems/`.

## 3. Phương pháp

### 3.1. Tiền xử lý

- Đọc ảnh bằng `rasterio`, kiểm chứng thứ tự band bằng sanity-check NBR (vùng cháy NBR ≈ −0.22, vùng không cháy ≈ +0.33).
- Chuẩn hóa: clip giá trị reflectance về [0, 1.5] rồi chia 1.5 → [0, 1].
- Augmentation (chỉ train): random crop 256×256, lật ngang/dọc, xoay bội số 90°. **Không dùng ColorJitter** vì giá trị phổ hồng ngoại mang ý nghĩa vật lý.

### 3.2. Baseline truyền thống (3 phiên bản)

| Phiên bản | Phương pháp | Ý tưởng |
|---|---|---|
| V1 | Otsu thresholding trên NBR | Gaussian 5×5 → NBR → Histogram Equalize → Otsu → Morphology |
| V2 | NBR < −0.10 (ngưỡng cố định) | Chọn ngưỡng bằng grid search trên tập validation |
| **V3** | **NBR + NDWI** (đề xuất chính) | Thêm mặt nạ nước `NDWI > 0` loại bỏ sông hồ khỏi vùng dự đoán |

Chỉ số phổ sử dụng:

```
NBR  = (NIR − SWIR2) / (NIR + SWIR2 + ε)     # B8, B12 — đo lường cháy
NDWI = (Green − NIR) / (Green + NIR + ε)     # B3, B8  — phát hiện mặt nước
```

### 3.3. Deep Learning

| Model | Kiến trúc | Tham số | Ghi chú |
|---|---|---|---|
| **U-Net** | Encoder-decoder + skip connection, 4 mức (64→1024 kênh) | 31.04M | `in_channels=12`, train from scratch |
| **UPerNet** | ResNet-50 + PSP module + FPN decoder | 37.31M | Kiến trúc của paper gốc, train from scratch (SMP) |

Cấu hình huấn luyện chung: patch 256×256, loss **BCE + Dice (50/50)**, optimizer Adam (lr 5e-4, weight decay 1e-5), early stopping.

**Inference bằng sliding window**: trượt cửa sổ 256×256 với stride 128 (chồng lấp 50%), trung bình probability tại mỗi pixel → áp ngưỡng 0.5 → mask nhị phân. Nhờ đó model áp dụng được cho ảnh kích thước bất kỳ.

### 3.4. Pipeline tổng thể

```
INPUT (GeoTIFF 12 band)
  → TIỀN XỬ LÝ (clip, normalize, augmentation)
  → SLIDING WINDOW (256×256, stride 128)
  → MODEL (V3 | U-Net | UPerNet)
  → HẬU XỬ LÝ (threshold 0.5, connected components)
  → TÍNH DIỆN TÍCH (hiệu chỉnh vĩ độ → m²/ha/km²)
  → OUTPUT (mask + bảng diện tích từng cụm)
```

## 4. Kết quả

### 4.1. Segmentation trên test set (đánh giá toàn ảnh, mức pixel)

| Model | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Baseline V1 (Otsu) | 15.12% | 89.06% | 25.85% | 14.84% |
| Baseline V2 (NBR) | 44.30% | 75.71% | 55.90% | 38.79% |
| Baseline V3 (NBR + NDWI) | 82.53% | 75.66% | 78.94% | 65.22% |
| U-Net (v2) | 81.16% | **95.25%** | 87.64% | 78.00% |
| **UPerNet (v2)** | **90.49%** | 91.64% | **91.06%** | **83.59%** |

### 4.2. So sánh với paper gốc IGARSS 2023

| Phương pháp | F1 | IoU | Pretrained |
|---|---|---|---|
| Paper — UPerNet RN50 scratch | 82.33% | 70.94% | Không |
| Paper — SegFormer B3 scratch | 89.01% | 80.22% | Không |
| Paper — UPerNet RN50 MTL pretrained | 91.86% | 84.94% | Có |
| **Nhóm — U-Net (v2)** | 87.64% | 78.00% | Không |
| **Nhóm — UPerNet (v2)** | **91.06%** | **83.59%** | **Không** |

UPerNet của nhóm vượt mọi cấu hình train-from-scratch của paper, tiệm cận trần pretrained-đa-nhiệm (91.86%) mà không cần pretrained.

### 4.3. Phân tích theo từng ảnh

- **U-Net** ổn định nhất theo từng ảnh (IoU per-image 0.680, vượt UPerNet có ý nghĩa thống kê, Wilcoxon p = 0.012) và **vượt trội ở đám cháy nhỏ** (<1% diện tích: Dice 0.546 so với 0.346).
- **UPerNet** khoanh chính xác hơn ở đám cháy vừa–lớn và đạt độ chính xác pixel cao nhất.

### 4.4. Phân loại có/không cháy cấp ảnh (156 patches)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline V3 | 85.26% | 75.00% | 96.92% | 84.56% |
| U-Net (v2) | 92.95% | 85.53% | **100%** | 92.20% |
| **UPerNet (v2)** | **98.72%** | **100%** | 96.92% | **98.44%** |

UPerNet không báo nhầm patch nào (0 false positive); U-Net không bỏ sót đám cháy nào (0 false negative). Ưu tiên không bỏ sót → U-Net; ưu tiên ít báo động giả → UPerNet.

### 4.5. Ước tính diện tích cháy (88 ảnh test có cháy)

Diện tích = số pixel cháy × diện tích thật mỗi pixel, chuyển từ độ sang mét với hiệu chỉnh vĩ độ:

```
dx = |Δlng| × 111,320 × cos(vĩ độ trung tâm)
dy = |Δlat| × 110,540
```

| Model | MAE (ha) | Sai số trung vị |
|---|---|---|
| Baseline V3 | 434.13 | 21.6% |
| U-Net | 321.37 | **13.7%** |
| **UPerNet** | **166.49** | 15.4% |

UPerNet hiệu chuẩn tốt nhất (R² = 0.989, bias ≈ 0), phù hợp cho ước tính tổng diện tích.

## 5. Demo web app

Web app xây dựng bằng **Streamlit + Plotly**:

- Chọn ảnh mẫu từ tập test hoặc upload ảnh `.tif` 12 band.
- Chọn model: Baseline V3, U-Net, UPerNet, hoặc so sánh cả 3.
- Hiển thị tương tác: RGB nền, mask cháy overlay đỏ, bounding box từng cụm, hover xem chi tiết.
- Bảng tổng diện tích + chi tiết từng cụm cháy; tùy chọn so sánh với Ground Truth.
- Validation 3 lớp cho file upload (đuôi file, số band, dải giá trị reflectance).

```bash
streamlit run 17_web_app.py
```

## 6. Cấu trúc project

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

## 7. Hướng dẫn chạy

### Cài đặt

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
```

> Nếu có GPU NVIDIA, cài PyTorch bản CUDA trước để tăng tốc train (xem [pytorch.org](https://pytorch.org/get-started/locally/)). Không có GPU vẫn chạy được baseline V3 và inference trên CPU.

### Tải dataset

```bash
python run.py
```

hoặc tải trực tiếp từ [Hugging Face `links-ads/wildfires-cems`](https://huggingface.co/datasets/links-ads/wildfires-cems) và giải nén vào `wildfires-cems/`.

### Chạy theo thứ tự

```bash
python 01_explore_data.py             # Khám phá dữ liệu
python 07_baseline_traditional.py     # Baseline V1
python 07b_baseline_improved.py       # Baseline V2
python 07c_baseline_v3.py             # Baseline V3
python 08_train_unet_v2.py            # Train U-Net
python 12_train_upernet_v2.py         # Train UPerNet
python 18_danh_gia_tong_hop.py        # Đánh giá tổng hợp
python 14_thong_ke_dien_tich_test.py  # Thống kê diện tích
streamlit run 17_web_app.py           # Web app demo
```

> Model weights (`best_model.pt`) không kèm repo do vượt giới hạn 100MB của GitHub — chạy script train để tạo lại, hoặc liên hệ nhóm.

## 8. Tài liệu tham khảo

1. L. Arnaudo, R. Ferrari, F. Cermelli, *Robust Burned Area Delineation through Multitask Learning*, IEEE IGARSS 2023.
2. O. Ronneberger, P. Fischer, T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
3. T. Xiao et al., *Unified Perceptual Parsing for Scene Understanding*, ECCV 2018.
4. C. H. Key, N. C. Benson, *Landscape Assessment (LA)*, USDA Forest Service, 2006.
5. S. K. McFeeters, *The Use of NDWI in the Delineation of Open Water Features*, Int. J. Remote Sensing, 1996.
6. N. Otsu, *A Threshold Selection Method from Gray-Level Histograms*, IEEE Trans. SMC, 1979.
7. European Space Agency, *Sentinel-2 User Handbook*, 2015.
8. [Copernicus Emergency Management Service](https://emergency.copernicus.eu/mapping)
9. [Segmentation Models PyTorch](https://github.com/qubvel/segmentation_models.pytorch)
