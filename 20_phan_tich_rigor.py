"""
PHÂN TÍCH SỐ LIỆU CHẶT CHẼ BỔ SUNG (cho phần cô soi kỹ số liệu)

Đọc 2 file CSV đã sinh sẵn:
  - ket_qua_danh_gia_tong_hop/per_image.csv      (từ file 18: IoU/Dice từng ảnh)
  - ket_qua_dien_tich/thong_ke_dien_tich.csv     (từ file 14: diện tích từng ảnh)

Tính thêm các chỉ số mà báo cáo nên có để chặt chẽ:
  A. DIỆN TÍCH:
     - R² (hệ số xác định) giữa GT và dự đoán -> đo độ khớp tuyến tính
     - Bias có dấu (mean signed error) -> model over hay under-predict
     - % số ảnh bị over-predict
     - Bland-Altman: mean diff ± 1.96·std (giới hạn đồng thuận)
     - Kiểm định Wilcoxon ghép cặp |sai số| giữa U-Net và UPerNet
  B. SEGMENTATION:
     - Kiểm định Wilcoxon ghép cặp IoU: V3 vs U-Net, V3 vs UPerNet
     - Cohen's d (effect size) U-Net vs UPerNet

KHÔNG cần GPU/model. CHẠY:
  python 20_phan_tich_rigor.py
"""

from pathlib import Path
import csv
import numpy as np
from scipy import stats as sps

DIR_SEG = Path("./ket_qua_danh_gia_tong_hop/per_image.csv")
DIR_AREA = Path("./ket_qua_dien_tich/thong_ke_dien_tich.csv")
OUT = Path("./ket_qua_danh_gia_tong_hop/rigor_bo_sung.txt")


def doc_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return None


def r2_score(gt, pred):
    gt, pred = np.asarray(gt), np.asarray(pred)
    ss_res = np.sum((gt - pred) ** 2)
    ss_tot = np.sum((gt - gt.mean()) ** 2)
    return 1 - ss_res / (ss_tot + 1e-12)


lines = []
def p(s=""):
    print(s); lines.append(s)


# ============================================================
# A. DIỆN TÍCH
# ============================================================
p("=" * 64)
p("A. PHÂN TÍCH DIỆN TÍCH (chỉ ảnh GT > 0)")
p("=" * 64)

rows = doc_csv(DIR_AREA)
gt = np.array([to_float(r["gt_ha"]) for r in rows])
valid = gt > 0
gt_v = gt[valid]

area_pred = {}
for key, name in [("v3", "Baseline V3"), ("unet", "U-Net"), ("upernet", "UPerNet")]:
    pred = np.array([to_float(r[f"{key}_ha"]) for r in rows])[valid]
    area_pred[key] = pred
    diff = pred - gt_v                       # >0 = over-predict
    r2 = r2_score(gt_v, pred)
    bias = diff.mean()
    pct_over = (diff > 0).mean() * 100
    ba_mean = diff.mean()
    ba_lo, ba_hi = ba_mean - 1.96 * diff.std(), ba_mean + 1.96 * diff.std()
    p(f"\n{name}:")
    p(f"  R² (GT vs pred)         : {r2:.4f}")
    p(f"  Bias có dấu (TB pred-GT): {bias:+.1f} ha  "
      f"({'OVER-predict' if bias > 0 else 'UNDER-predict'})")
    p(f"  % ảnh bị over-predict    : {pct_over:.1f}%")
    p(f"  Bland-Altman 95%        : [{ba_lo:+.1f}, {ba_hi:+.1f}] ha")

# Wilcoxon ghép cặp |sai số| U-Net vs UPerNet
err_u = np.abs(area_pred["unet"] - gt_v)
err_p = np.abs(area_pred["upernet"] - gt_v)
try:
    stat, pval = sps.wilcoxon(err_u, err_p)
    ket = ("UPerNet sai số NHỎ HƠN có ý nghĩa" if err_p.mean() < err_u.mean()
           else "U-Net sai số nhỏ hơn có ý nghĩa") if pval < 0.05 \
          else "KHÔNG đủ bằng chứng khác biệt"
    p(f"\nWilcoxon |sai số diện tích| U-Net vs UPerNet:")
    p(f"  stat={stat:.1f}, p-value={pval:.4f} -> {ket} (p{'<' if pval<0.05 else '>='}0.05)")
except Exception as e:
    p(f"\n[Wilcoxon diện tích lỗi] {e}")


# ============================================================
# B. SEGMENTATION
# ============================================================
p("\n" + "=" * 64)
p("B. SEGMENTATION (IoU từng ảnh, chỉ ảnh GT > 0)")
p("=" * 64)

rows = doc_csv(DIR_SEG)
iou = {m: [] for m in ["V3", "U-Net", "UPerNet"]}
for r in rows:
    vals = {m: to_float(r.get(f"{m}_iou", "")) for m in iou}
    if all(v is not None for v in vals.values()):
        for m in iou:
            iou[m].append(vals[m])
for m in iou:
    iou[m] = np.array(iou[m])

p(f"\nSố ảnh ghép cặp được: {len(iou['V3'])}")
for a, b in [("V3", "U-Net"), ("V3", "UPerNet")]:
    try:
        stat, pval = sps.wilcoxon(iou[a], iou[b])
        better = b if iou[b].mean() > iou[a].mean() else a
        p(f"  Wilcoxon {a} vs {b}: p={pval:.4f} -> "
          f"{better} cao hơn {'(có ý nghĩa)' if pval < 0.05 else '(không ý nghĩa)'}")
    except Exception as e:
        p(f"  [{a} vs {b} lỗi] {e}")

# Cohen's d U-Net vs UPerNet (paired)
d = iou["U-Net"] - iou["UPerNet"]
cohen_d = d.mean() / (d.std() + 1e-12)
p(f"  Cohen's d (U-Net - UPerNet, paired): {cohen_d:.3f} "
  f"({'nhỏ' if abs(cohen_d)<0.5 else 'vừa' if abs(cohen_d)<0.8 else 'lớn'})")

OUT.parent.mkdir(exist_ok=True, parents=True)
OUT.write_text("\n".join(lines), encoding="utf-8")
p(f"\nĐã lưu: {OUT}")
