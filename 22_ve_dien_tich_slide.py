"""
VẼ BIỂU ĐỒ VUÔNG CHO PHẦN ƯỚC TÍNH DIỆN TÍCH CHÁY (để add vào slide)

Đọc ket_qua_dien_tich/thong_ke_dien_tich.csv (từ file 14) và vẽ MỘT biểu đồ
scatter VUÔNG: diện tích dự đoán (trục y) vs diện tích thật GT (trục x) cho
cả 3 model, kèm đường lý tưởng y = x. Điểm càng bám đường y = x càng chính xác.

MAE và R² được tính trực tiếp từ dữ liệu và ghi vào chú thích (legend) để
khớp số với báo cáo.

CÁCH CHẠY:
  python 22_ve_dien_tich_slide.py
OUTPUT:
  ket_qua_dien_tich/scatter_dien_tich_vuong.png   (vuông, ~7x7 inch)
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = Path("./ket_qua_dien_tich/thong_ke_dien_tich.csv")
OUT = Path("./ket_qua_dien_tich/scatter_dien_tich_vuong.png")

# model -> (cột trong csv, nhãn, màu)
MODELS = [
    ("v3_ha",      "Baseline V3", "#E0584F"),
    ("unet_ha",    "U-Net",       "#3B82C4"),
    ("upernet_ha", "UPerNet",     "#46A85F"),
]


def to_float(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def r2_score(gt, pred):
    gt, pred = np.asarray(gt), np.asarray(pred)
    ss_res = np.sum((gt - pred) ** 2)
    ss_tot = np.sum((gt - gt.mean()) ** 2)
    return 1 - ss_res / (ss_tot + 1e-12)


def main():
    if not CSV.exists():
        print(f"[LỖI] Không thấy {CSV}. Hãy chạy 14_thong_ke_dien_tich_test.py trước.")
        return

    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    gt = np.array([to_float(r["gt_ha"]) for r in rows])
    valid = gt > 0
    gt_v = gt[valid]
    n = int(valid.sum())

    # giới hạn trục: vuông, bằng nhau cho x và y
    allvals = [gt_v]
    series = []
    for col, name, color in MODELS:
        pred = np.array([to_float(r[col]) for r in rows])[valid]
        mae = np.mean(np.abs(pred - gt_v))
        r2 = r2_score(gt_v, pred)
        series.append((pred, name, color, mae, r2))
        allvals.append(pred)
    hi = max(np.max(v) for v in allvals)
    lim = (np.ceil(hi / 2500) * 2500)  # làm tròn lên bội 2500

    fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=130)
    fig.patch.set_facecolor("white")

    # đường lý tưởng y = x
    ax.plot([0, lim], [0, lim], ls="--", color="#888888", lw=1.6,
            label="y = x (lý tưởng)", zorder=1)

    for pred, name, color, mae, r2 in series:
        ax.scatter(gt_v, pred, s=46, color=color, alpha=0.6, edgecolors="white",
                   linewidths=0.5, zorder=3,
                   label=f"{name}  ·  MAE {mae:.0f} ha  ·  R² {r2:.3f}")

    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Diện tích thật – Ground Truth (ha)", fontsize=12)
    ax.set_ylabel("Diện tích dự đoán (ha)", fontsize=12)
    ax.set_title(f"Ước tính diện tích cháy · {n} ảnh test (GT > 0)",
                 fontsize=13.5, fontweight="bold", pad=12)
    ax.grid(True, color="#E5E5E5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", fontsize=10.5, framealpha=0.95,
              edgecolor="#DDDDDD", title="Càng bám đường y = x càng chính xác",
              title_fontsize=10)

    plt.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=130, bbox_inches="tight", facecolor="white", pad_inches=0.12)
    plt.close()
    print(f"Đã lưu: {OUT}")
    for _, name, _, mae, r2 in series:
        print(f"  {name:12s}  MAE {mae:7.2f} ha   R² {r2:.4f}")


if __name__ == "__main__":
    main()