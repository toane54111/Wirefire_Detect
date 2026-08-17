# Phát hiện cháy rừng trên ảnh vệ tinh Sentinel-2 đa phổ

Hệ thống phát hiện và khoanh vùng cháy rừng từ ảnh vệ tinh **Sentinel-2 L2A 12 band đa phổ**, so sánh phương pháp xử lý ảnh truyền thống (NBR + NDWI) với deep learning (U-Net, UPerNet), kèm mô-đun ước tính diện tích cháy và web app demo.

## Mục lục

1. [Giới thiệu & bài toán](#1-giới-thiệu--bài-toán)
2. [Dữ liệu & đọc ảnh](#2-dữ-liệu--đọc-ảnh)
3. [Tiền xử lý & tăng cường dữ liệu](#3-tiền-xử-lý--tăng-cường-dữ-liệu)
4. [Phương pháp truyền thống (Baseline)](#4-phương-pháp-truyền-thống-baseline)
5. [Phương pháp học sâu](#5-phương-pháp-học-sâu)
6. [Kết quả & so sánh](#6-kết-quả--so-sánh)
7. [Demo & kết luận](#7-demo--kết-luận)
8. [Cài đặt & hướng dẫn chạy](#8-cài-đặt--hướng-dẫn-chạy)
9. [Cấu trúc project](#9-cấu-trúc-project)
10. [Tài liệu tham khảo](#10-tài-liệu-tham-khảo)

## 1. Giới thiệu & bài toán

### 1.1. Bối cảnh — vì sao cần phát hiện cháy từ vệ tinh

- Cháy rừng gia tăng do biến đổi khí hậu, hạn hán, nhiệt độ cao: Úc cháy **18 triệu ha** (2019–2020), châu Âu **>500.000 ha** (2023).
- Giám sát mặt đất: chậm, bỏ sót vùng hẻo lánh, thiếu cái nhìn tổng thể.
- Ảnh vệ tinh đa phổ: quan sát diện rộng, định kỳ (**~5 ngày/chu kỳ**), khách quan.
- Band hồng ngoại (NIR, SWIR) rất nhạy với dấu vết cháy — điều mắt thường không thấy được.

### 1.2. Mục tiêu

1. Xây dựng pipeline xử lý ảnh đa phổ Sentinel-2: đọc dữ liệu → chuẩn hóa → tăng cường → mô hình học sâu.
2. Triển khai và so sánh 3 baseline (V1 Otsu, V2 NBR cố định, V3 NBR + NDWI) và 2 model deep learning (U-Net, UPerNet).
3. Đánh giá định lượng bằng IoU, Dice/F1-score, Precision, Recall.
4. Xây dựng mô-đun ước tính diện tích cháy với hiệu chỉnh vĩ độ.
5. Triển khai demo web bằng Streamlit.
6. So sánh kết quả với paper gốc IGARSS 2023.

### 1.3. Đầu vào – đầu ra

| INPUT | OUTPUT |
|---|---|
| Ảnh Sentinel-2 L2A, 12 band đa phổ (GeoTIFF, float32) | Mask nhị phân cùng kích thước (1 = cháy, 0 = không) |
| Kích thước bất kỳ — tới ~1977×1442 pixel | Tổng diện tích cháy (m², ha) có hiệu chỉnh vĩ độ |
| Giá trị reflectance ≈ [0; 2.0] | Số cụm cháy riêng biệt + bounding box |

→ Bản chất: bài toán **phân vùng nhị phân (semantic segmentation)** kèm đo đạc diện tích.

### 1.4. Pipeline tổng thể

![Sơ đồ pipeline tổng thể](docs/pipeline_tong_the.png)

## 2. Dữ liệu & đọc ảnh

### 2.1. Sentinel-2 L2A — 12 band đa phổ

Sentinel-2 là chòm vệ tinh quan sát Trái Đất của ESA (từ 2015), cảm biến MSI thu 13 dải phổ, trong đó 12 band dùng trong dataset (L2A bỏ B10 Cirrus). Khác biệt cốt lõi so với ảnh RGB: có **NIR + SWIR** — NIR cao ở rừng khỏe, SWIR cao ở vùng cháy.

| Band | Tên | Bước sóng (nm) | Độ phân giải (m) | Vai trò |
|---|---|---|---|---|
| B1 | Coastal Aerosol | 443 | 60 | Hiệu chỉnh khí quyển |
| B2 | Blue | 490 | 10 | Kênh xanh dương (RGB) |
| **B3** | **Green** | **560** | **10** | Kênh xanh lá (RGB), **NDWI** |
| B4 | Red | 665 | 10 | Kênh đỏ (RGB), NDVI |
| B5–B7 | Red Edge 1–3 | 705–783 | 20 | Sức khỏe thực vật |
| **B8** | **NIR** | **842** | **10** | **Tính NBR**, NDVI |
| B8A | Narrow NIR | 865 | 20 | Bổ trợ phân tích |
| B9 | Water Vapor | 945 | 60 | Hơi nước |
| B11 | SWIR 1 | 1610 | 20 | Nhạy với cháy |
| **B12** | **SWIR 2** | **2190** | **20** | **Tính NBR** |

![12 band của mẫu EMSR207 — band tính chỉ số tô đỏ](ket_qua_doc_input/luoi_12_band_EMSR207_AOI01_01.png)

**Chỉ số phổ sử dụng:**

```
NBR  = (NIR − SWIR2) / (NIR + SWIR2)     # Cháy → NBR thấp (mất NIR, tăng SWIR)
NDWI = (Green − NIR) / (Green + NIR)     # Nước → NDWI > 0 (loại nhầm lẫn)
```

### 2.2. Dataset Wildfires-CEMS (IGARSS 2023)

- Nguồn: [Hugging Face `links-ads/wildfires-cems`](https://huggingface.co/datasets/links-ads/wildfires-cems)
- **433 ảnh · 171 sự kiện cháy thật ở châu Âu**; ground truth do chuyên gia Copernicus EMS khoanh tay.
- Chia theo **sự kiện (EMSR)** — đảm bảo cùng một vụ cháy không nằm cả ở train và test.

| Tập | Số ảnh | Sự kiện | Tỉ lệ | % pixel cháy |
|---|---|---|---|---|
| Train | 281 | 129 | 65% | 22.69% |
| Validation | 53 | 15 | 12% | 13.44% |
| Test | 99 | 27 | 23% | 8.71% |
| **TỔNG** | **433** | **171** | **100%** | 18.17% |

Tỉ lệ pixel cháy **giảm dần** từ train xuống test — tập test nhiều ảnh cháy nhỏ và không cháy hơn, mô phỏng đúng tình huống triển khai thực tế.

Phân bố số ảnh theo mức độ cháy (cả dataset): <1%: **34** · 1–10%: **135** · 10–30%: **147** · 30–50%: **77** · >50%: **22** ảnh.

![Phân bố ảnh theo mức độ cháy](ket_qua_thong_ke_chi_tiet/bar_phan_loai_muc_do.png)

### 2.3. Đọc ảnh & kiểm chứng thứ tự band

- Đọc bằng **rasterio** — 12 band float32 (so với ảnh RGB: 3 kênh uint8 [0–255]).
- Trích xuất đầy đủ metadata địa lý: CRS, affine transform, dtype, bounds — phục vụ tính diện tích cháy.
- **Kiểm chứng thứ tự band bằng vật lý** (mẫu EMSR207, Bồ Đào Nha — 1977×1442, WGS84, 39.83°N, ≈98.98 m²/pixel):
  - NBR vùng cháy: **−0.221**
  - NBR vùng không cháy: **+0.331**
  - Vùng cháy có NBR thấp hơn rõ rệt → đúng cơ sở vật lý "cháy làm giảm NIR, tăng SWIR" → band đã đọc đúng thứ tự.

![RGB · NDVI · NDWI · NBR · Mask GT · Overlay (mẫu EMSR207)](ket_qua_doc_input/chi_so_phai_sinh_EMSR207_AOI01_01.png)

## 3. Tiền xử lý & tăng cường dữ liệu

### 3.1. Chuẩn hóa giá trị pixel

| Bước | Thao tác | Ý nghĩa |
|---|---|---|
| 01 — Clip outlier | → [0, 1.5] | Loại giá trị pixel nhiễu (mây, tuyết) vượt ngưỡng 1.5 |
| 02 — Chuẩn hóa | ÷ 1.5 → [0, 1] | Đưa mọi pixel về dải chuẩn |
| 03 — Kiểm tra size | H × W × 12 | Ảnh đầu vào và mask GT khớp kích thước |

**KHÔNG dùng mean/std ImageNet** — vì đây là ảnh đa phổ, không phải RGB.

![Histogram trước và sau chuẩn hóa](ket_qua_doc_input/histogram_chuan_hoa_EMSR207_AOI01_01.png)

### 3.2. Tăng cường dữ liệu (Augmentation)

Train chỉ có **281 ảnh** so với 31 triệu tham số của U-Net → cần augmentation chống overfit (chỉ áp dụng cho train, online):

- Random crop 256×256, lật ngang/dọc (p=0.5), xoay 90°/180°/270° và kết hợp.
- Ảnh vệ tinh không có chiều cố định → lật/xoay hoàn toàn hợp lệ; chỉ xoay bội số 90° (không nội suy).
- **KHÔNG dùng ColorJitter** — phá vỡ quan hệ phổ giữa các band hồng ngoại.

![Minh họa augmentation hình học](ket_qua_augmentation/minh_hoa_augmentation.png)

## 4. Phương pháp truyền thống (Baseline)

### 4.1. Tiến hóa V1 → V2 → V3

| Phiên bản | Phương pháp | Precision | F1 | Vấn đề |
|---|---|---|---|---|
| V1 | Otsu trên NBR | 15.12% | 25.85% | Không nhận biết ngữ nghĩa "cháy" — đô thị, đất trống, nước nông có NBR thấp tương tự |
| V2 | NBR < −0.10 (cố định) | 44.30% | 55.90% | Mặt nước có NIR và SWIR2 đều rất thấp → vẫn nhầm là cháy |
| **V3** | **NBR + NDWI loại nước** | **82.54%** | **78.95%** | Vẫn nhầm một số đô thị/đất trống |

### 4.2. Baseline V3 — NBR + NDWI (đề xuất chính)

```
1. Tách kênh: NIR(B8), SWIR2(B12), Green(B3)
2. Lọc Gaussian 5×5
3. NBR  = (NIR − SWIR2) / (NIR + SWIR2)
   NDWI = (Green − NIR) / (Green + NIR)
4. fire  = NBR < −0.10
   water = NDWI > 0
   mask  = fire AND (NOT water)
5. Morphology: Open 3×3 → Close 5×5
```

- **F1 = 78.95%** trên test (mức pixel) — chạy được trên **CPU**, chi phí thấp.
- Hạn chế: không học được ngữ cảnh không gian.

## 5. Phương pháp học sâu

### 5.1. Vì sao chọn U-Net & UPerNet?

| | Đặc điểm | Lý do chọn |
|---|---|---|
| **U-Net** | CNN nhẹ, kinh điển | Skip connection giữ chi tiết; mạnh trên dữ liệu nhỏ; 31M tham số |
| **UPerNet** | CNN đa tỷ lệ | PPM + FPN; là kiến trúc của paper gốc → đối chiếu trực tiếp |
| Không chọn | YOLO / Mask R-CNN | Detection bằng hộp bao — không hợp vùng cháy hình dạng tùy ý |
| Không chọn | SVM/RF từng pixel | Bỏ qua ngữ cảnh không gian |

### 5.2. U-Net (Ronneberger et al., MICCAI 2015)

Cấu trúc hình chữ U: **Encoder** (trích đặc trưng, thu nhỏ dần) → **Skip connections** (giữ chi tiết độ phân giải cao, chống mất mát vùng biên) → **Decoder** (khôi phục độ phân giải, dự đoán từng pixel).

```
Input [12, 256, 256]
  ↓ Encoder (64 → 128 → 256 → 512 → 1024)
  ↓ Skip connections
  ↑ Decoder (1024 → 512 → 256 → 128 → 64)
Output [1, 256, 256]
```

| Tham số | Giá trị |
|---|---|
| in_channels | 12 (Sentinel-2 đa phổ) |
| Số tham số | 31.04 triệu |
| Patch size | 256×256 |
| Batch size | 4 |
| Epochs | 80 (early stop 47, best epoch 32) |
| Optimizer | Adam (lr 5e-4, weight decay 1e-5) |
| LR schedule | Warmup + Cosine annealing |
| Loss | BCE + Dice (50-50 combo) |

Kết quả: **Test Dice 88.98%, IoU 81.77%** (đánh giá theo patch).

![Biểu đồ training U-Net: Loss, Dice, LR schedule](ket_qua_unet_v2/training_history.png)

### 5.3. UPerNet (Xiao et al., ECCV 2018)

Kiến trúc của paper gốc IGARSS 2023, gồm 4 thành phần:

- **Backbone ResNet-50**: 4 feature maps ở scale 1/4, 1/8, 1/16, 1/32.
- **PSP Module**: pooling 4 kích thước (1×1, 2×2, 3×3, 6×6) → context toàn cục đa quy mô.
- **FPN Decoder**: top-down + lateral connections, fuse 4 scale.
- **Seg Head**: 2 conv 3×3 + upsampling → mask kích thước gốc.

Triển khai bằng `segmentation_models_pytorch` (SMP), `encoder_weights=None` — **train from scratch** để so sánh công bằng với U-Net.

| Tham số | Giá trị |
|---|---|
| in_channels | 12 (Sentinel-2 đa phổ) |
| Encoder | ResNet-50 (scratch) |
| Số tham số | 37.31 triệu |
| Patch size | 256×256 |
| Batch size | 4 |
| Epochs | 60 (early stop 42, best epoch 27) |
| Optimizer | Adam (lr 5e-4, weight decay 1e-5) |
| Loss | BCE + Dice (50-50 combo) |

Kết quả: **Test Dice 84.81%, IoU 77.71%** (đánh giá theo patch) — hội tụ ổn định, không phân kỳ.

![Biểu đồ training UPerNet: Loss, Dice, LR schedule](ket_qua_upernet_v2/training_history.png)

## 6. Kết quả & so sánh

### 6.1. Segmentation — mức pixel (toàn bộ test set)

| Model | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Baseline V3 | 0.8254 | 0.7566 | 0.7895 | 0.6522 |
| U-Net | 0.8116 | **0.9525** | 0.8764 | 0.7800 |
| **UPerNet** | **0.9049** | 0.9164 | **0.9106** | **0.8359** |

- **UPerNet cao nhất ở mức pixel**: F1 91.06% · IoU 83.59%, Precision/Recall cân bằng (0.905/0.916).
- U-Net: Recall 0.953 nhưng Precision 0.812 → hơi báo dư.
- Cả 3 phương pháp được đánh giá **full-image theo cùng quy trình** (sliding window 256×256, chồng lấp 50%, ngưỡng 0.5) → so sánh công bằng.

### 6.2. Theo từng ảnh — độ ổn định (88 ảnh test có cháy)

| Model | IoU mean±std | IoU 95% CI | Dice mean±std |
|---|---|---|---|
| Baseline V3 | 0.5421±0.258 | [0.488, 0.595] | 0.6610±0.255 |
| **U-Net** | **0.6800±0.252** | [0.627, 0.732] | **0.7768±0.221** |
| UPerNet | 0.6366±0.303 | [0.574, 0.699] | 0.7243±0.293 |

- U-Net IoU per-image **0.680 (cao nhất)** và ổn định hơn (std 0.252 < 0.303).
- Wilcoxon signed-rank p = 0.012 → khác biệt có ý nghĩa thống kê (Cohen's d = 0.241, hiệu ứng nhỏ).

![Boxplot phân bố IoU theo từng ảnh của 3 phương pháp](ket_qua_danh_gia_tong_hop/boxplot_iou_3model.png)

### 6.3. Vì sao hai cách đo trái chiều?

- Cháy nhỏ (<1%): U-Net **0.55** ≫ UPerNet 0.35. Cháy lớn: UPerNet nhỉnh hơn.
- Pixel-level bị đám cháy lớn chi phối (nhiều pixel) → UPerNet thắng; per-image cân bằng mọi ảnh → U-Net thắng.
- **U-Net giỏi cháy nhỏ/sớm; UPerNet giỏi khoanh cháy lớn.**

![Dice trung bình theo mức độ cháy](ket_qua_danh_gia_tong_hop/dice_theo_muc_do.png)

**Minh họa — đám cháy NHỎ (EMSR298), U-Net thắng:**

![So sánh trên đám cháy nhỏ EMSR298](ket_qua_so_sanh/so_sanh_EMSR298_AOI02_01.png)

**Minh họa — đám cháy LỚN (EMSR302), UPerNet thắng:**

![So sánh trên đám cháy lớn EMSR302](ket_qua_so_sanh/so_sanh_EMSR302_AOI01_01.png)

### 6.4. Đối chiếu với paper gốc (IGARSS 2023)

| Phương pháp | F1 (%) | Pretrained |
|---|---|---|
| Baseline V3 (nhóm) | 78.95 | – |
| Paper UPerNet (scratch) | 82.33 | Không |
| U-Net (nhóm) | 87.64 | Không |
| Paper SegFormer (scratch) | 89.01 | Không |
| **UPerNet (nhóm)** | **91.06** | **Không** |
| Paper MTL (pretrained) | 91.86 | Có |

Cả hai model của nhóm **vượt mọi cấu hình from-scratch của paper**; UPerNet 91.06% tiệm cận trần pretrained-MTL (91.86%) — mà **không cần pretrained**.

### 6.5. Phân loại có/không cháy (156 patch)

| Model | Accuracy | F1 |
|---|---|---|
| Baseline V3 | 85.26% | 84.56% |
| U-Net | 92.95% | 92.20% |
| **UPerNet** | **98.72%** | **98.44%** |

- **UPerNet: Precision 100%** — 0 báo nhầm, chỉ sót 2/65 patch cháy.
- **U-Net: Recall 100%** — bắt hết cháy, nhưng 11 báo nhầm (Precision 85.5%).
- Nhất quán với câu chuyện precision–recall ở phần segmentation.

| Baseline V3 | U-Net (0 bỏ sót) | UPerNet (0 báo nhầm) |
|---|---|---|
| ![CM V3](ket_qua_classification/cm_classification_Baseline_V3.png) | ![CM U-Net](ket_qua_classification/cm_classification_U-Net.png) | ![CM UPerNet](ket_qua_classification/cm_classification_UPerNet.png) |

### 6.6. Ước tính diện tích cháy

Diện tích cháy = số pixel cháy × diện tích thật 1 pixel. Sentinel-2 dùng CRS WGS84 (đơn vị độ) → xấp xỉ địa cầu có **hiệu chỉnh vĩ độ**:

```
dx_m = |Δlng| × 111,320 × cos(lat_center)   # chiều rộng pixel Đông–Tây (m)
dy_m = |Δlat| × 110,540                     # chiều rộng pixel Bắc–Nam (m)
pixel_area_m² = dx_m × dy_m

Diện tích cháy = Σ pixel cháy × pixel_area_m²
```

| Model | MAE (ha) | Sai số TB | Sai số trung vị | R² | Bias (ha) |
|---|---|---|---|---|---|
| Baseline V3 | 434.13 | 128.5% | 21.6% | 0.893 | −166 (thiếu) |
| U-Net | 321.37 | 43.2% | **13.7%** | 0.944 | +273 (dư) |
| **UPerNet** | **166.49** | **27.0%** | 15.4% | **0.989** | **+18 (≈0)** |

- **UPerNet chính xác nhất**: MAE 166.49 ha, R² = 0.989, bias ≈ 0 — gần như không thiên lệch.
- U-Net over-predict (+273 ha, 67% ảnh ước tính cao) nhưng sai số trung vị thấp nhất (13.7%).
- Wilcoxon ghép cặp U-Net vs UPerNet: p = 0.276 → per-image tương đương; ưu thế MAE của UPerNet đến từ việc không over-predict ở đám cháy lớn.

![Minh họa ước tính diện tích cháy](ket_qua_dien_tich/minh_hoa/dien_tich_EMSR207_AOI01_02.png)

**Diện tích dự đoán vs thực tế** — càng bám đường y = x càng chính xác, UPerNet sát nhất:

![Scatter plot GT vs predicted](ket_qua_dien_tich/scatter_gt_vs_predicted.png)

## 7. Demo & kết luận

### 7.1. Web app (Streamlit + Plotly)

![Giao diện web demo — so sánh cả 3 model](docs/web_app_demo.png)

- Chọn ảnh mẫu từ tập test hoặc upload ảnh `.tif` 12 band.
- Chọn model hoặc **so sánh cả 3** cùng lúc.
- Overlay mask cháy + bounding box từng cụm; hover xem diện tích từng cụm.
- Validation đầu vào 3 lớp: đuôi file → đúng 12 band → dải giá trị reflectance hợp lệ.

```bash
streamlit run 17_web_app.py
```

### 7.2. Kết luận — không có model thắng tuyệt đối

| UPerNet | U-Net |
|---|---|
| Độ chính xác pixel cao nhất (F1 91.06%, IoU 83.59%) | Ổn định hơn theo từng ảnh (IoU 0.680, p = 0.012) |
| Ước tính diện tích tốt nhất (MAE 166 ha, R² 0.99) | Vượt trội ở phát hiện cháy nhỏ/sớm |
| Phân loại 98.72%, Precision 100% (0 báo nhầm) | Recall 100% khi phân loại (0 bỏ sót) |
| Giỏi khoanh đám cháy lớn | Phù hợp cảnh báo sớm |

→ **Lựa chọn mô hình phụ thuộc mục tiêu sử dụng.** Baseline V3 vẫn là lựa chọn tốt cho hệ thống chi phí thấp (F1 79%, chạy CPU).

### 7.3. Hướng phát triển

1. **Pretrained encoder** — SSL4EO-S12 trên Sentinel-2 (paper cho +9 điểm F1).
2. **Học đa nhiệm (MTL)** — segmentation + phân loại lớp phủ đồng thời.
3. **Ensemble U-Net + UPerNet** — kết hợp ưu thế cháy nhỏ & cháy lớn.
4. **dNBR (ảnh trước–sau)** — chính xác hơn cho mức độ thiêu rụi.
5. **Khắc phục SegFormer** — warmup + gradient clipping.
6. **Lọc mây (cloud mask)** — tận dụng `CM.tif` có sẵn trong dataset.

## 8. Cài đặt & hướng dẫn chạy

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
├── 08_train_unet_v2.py           # Train U-Net
├── 12_train_upernet_v2.py        # Train UPerNet
├── 09_compare_models.py          # So sánh các phương pháp
├── 10_classification_test.py     # Phân loại có/không cháy cấp ảnh
├── 13_tinh_dien_tich.py          # Ước tính diện tích cháy
├── 14_thong_ke_dien_tich_test.py # Thống kê sai số diện tích trên test
├── 16_thong_ke_chi_tiet.py       # Thống kê chi tiết theo mức độ cháy
├── 17_web_app.py                 # Web app Streamlit
├── 18_danh_gia_tong_hop.py       # Đánh giá tổng hợp + kiểm định thống kê
├── docs/                         # Hình minh họa cho README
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
