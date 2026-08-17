# Phát hiện cháy rừng trên ảnh vệ tinh

Đồ án cuối kỳ môn Xử lý ảnh số.

## Giai đoạn 2 — Dataset và tiền xử lý

### Bước 1: Cài môi trường

Tạo môi trường ảo (khuyến khích) và cài thư viện:

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

Để dùng GPU RTX 3060, cài PyTorch bản CUDA trước (xem chú thích trong requirements.txt).

### Bước 2: Tải dataset

Dùng Kaggle API (cần file kaggle.json từ tài khoản Kaggle):

```bash
kaggle datasets download -d abdelghaniaaba/wildfire-prediction-dataset
unzip wildfire-prediction-dataset.zip -d ./data
```

Sau khi giải nén, cấu trúc phải như sau:

```
data/
 ├── train/
 │    ├── wildfire/
 │    └── nowildfire/
 ├── valid/
 │    ├── wildfire/
 │    └── nowildfire/
 └── test/
      ├── wildfire/
      └── nowildfire/
```

Nếu tên thư mục khác (vd: "valid" thành "validation"), hãy sửa lại
biến SPLITS trong code cho khớp.

### Bước 3: Chạy

```bash
python 01_explore_data.py    # khám phá dữ liệu, xem ảnh mẫu
python 02_preprocessing.py   # kiểm tra pipeline tiền xử lý
```

Nếu `02_preprocessing.py` in ra kích thước batch [32, 3, 224, 224]
và báo "Pipeline hoạt động tốt" thì nhóm đã sẵn sàng sang Giai đoạn 4.

## Các giai đoạn tiếp theo
- Giai đoạn 3: Baseline xử lý ảnh truyền thống (ngưỡng màu, NBR, SVM)
- Giai đoạn 4: CNN phân loại (transfer learning)
- Giai đoạn 5: U-Net segmentation + ước tính diện tích
- Giai đoạn 6: Web app Streamlit + báo cáo
