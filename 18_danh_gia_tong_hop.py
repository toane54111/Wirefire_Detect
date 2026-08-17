"""
GIAI ĐOẠN 5+ - ĐÁNH GIÁ TỔNG HỢP 3 MODEL TRÊN TOÀN ẢNH (FULL IMAGE)
Đề tài: Phát hiện cháy rừng trên ảnh vệ tinh

VÌ SAO CÓ FILE NÀY (đọc kỹ - đây là điểm cô muốn "làm số liệu cho kỹ hơn"):

Trong các file trước, số liệu của 3 model KHÔNG được đo cùng một cách:
  - Baseline V3  : đo trên ẢNH NGUYÊN KÍCH THƯỚC (full image)
  - U-Net/UPerNet: Test Dice 85-86% lại đo trên PATCH 256x256 (center crop)
    -> tức là chỉ nhìn phần giữa ảnh, bỏ qua rìa.

So sánh "patch của model học sâu" với "full image của baseline" là KHÔNG công bằng
và là lỗi dễ bị hỏi khi bảo vệ. File này sửa triệt để: đo CẢ BA model trên
TOÀN BỘ ảnh test bằng sliding window, theo cùng một quy trình, cùng một metric.

NGOÀI RA file này bổ sung các số liệu mà báo cáo đang thiếu:
  1. Precision / Recall / F1 / IoU mức PIXEL cho cả U-Net và UPerNet
     (trước đây chỉ baseline mới có; giờ bảng so sánh đầy đủ 3 model)
  2. Confusion matrix mức pixel cho từng model
  3. IoU/Dice trung bình theo từng ảnh + độ lệch chuẩn + KHOẢNG TIN CẬY 95%
     (bootstrap) -> thể hiện độ rigor thống kê
  4. Phân tầng kết quả theo MỨC ĐỘ CHÁY (ảnh cháy ít / vừa / nhiều)
     -> trả lời trực tiếp "vì sao model tốt/xấu ở đâu"
  5. Kiểm định ý nghĩa thống kê (Wilcoxon signed-rank) giữa U-Net và UPerNet
     -> trả lời "chênh 1% Dice có thật sự khác nhau không?"
  6. Phân biệt 2 cách đo cho ảnh KHÔNG cháy (GT rỗng):
       - View A: chỉ ảnh có GT>0  (chất lượng khoanh vùng)
       - View B: pixel-level toàn bộ (bắt được false positive trên ảnh không cháy)

CÁCH CHẠY:
  python 18_danh_gia_tong_hop.py

YÊU CẦU: đã chạy xong file 08 (U-Net) và 12 (UPerNet) để có best_model.pt.
"""

from pathlib import Path
import csv
import time

import numpy as np
import torch
import rasterio
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from scipy import stats as sps

from importlib import import_module
import sys
sys.path.insert(0, str(Path(__file__).parent))

ts = import_module("13_tinh_dien_tich")
dataloader = import_module("06_dataloader")
baseline_v3 = import_module("07c_baseline_v3")
unet_module = import_module("08_train_unet")
thong_ke14 = import_module("14_thong_ke_dien_tich_test")

CEMSDataset = dataloader.CEMSDataset
chuan_hoa = dataloader.chuan_hoa
du_doan_v3 = baseline_v3.du_doan_v3
UNet = unet_module.UNet
predict_sliding = thong_ke14.predict_sliding


# ============================================================
# CẤU HÌNH
# ============================================================
OUTPUT_DIR = Path("./ket_qua_danh_gia_tong_hop")
OUTPUT_DIR.mkdir(exist_ok=True)
UNET_CHECKPOINT    = Path("./ket_qua_unet_v2/best_model.pt")
UPERNET_CHECKPOINT = Path("./ket_qua_upernet_v2/best_model.pt")
PATCH_SIZE = 256
EPS = 1e-8

MODELS = ["V3", "U-Net", "UPerNet"]

# Phân tầng theo tỷ lệ pixel cháy của GT (giống file 16)
def phan_tang(ti_le):
    if ti_le == 0:            return "Khong chay"
    if ti_le < 0.01:          return "Rat it (<1%)"
    if ti_le < 0.10:          return "It (1-10%)"
    if ti_le < 0.30:          return "Vua (10-30%)"
    if ti_le < 0.50:          return "Nhieu (30-50%)"
    return "Rat nhieu (>50%)"

CAC_TANG = ["Rat it (<1%)", "It (1-10%)", "Vua (10-30%)",
            "Nhieu (30-50%)", "Rat nhieu (>50%)"]


# ============================================================
# METRIC TIỆN ÍCH
# ============================================================
def pixel_counts(pred, gt):
    """Trả về (TP, FP, FN, TN) ở mức pixel cho 1 ảnh."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    tn = int(np.logical_and(~p, ~g).sum())
    return tp, fp, fn, tn


def iou_dice_per_image(pred, gt):
    """IoU và Dice cho 1 ảnh. Trả None nếu GT rỗng (không xác định)."""
    inter = int(np.logical_and(pred.astype(bool), gt.astype(bool)).sum())
    ps = int(pred.sum()); gs = int(gt.sum())
    if gs == 0:
        return None, None  # ảnh không cháy: IoU/Dice không xác định
    iou = inter / (ps + gs - inter + EPS)
    dice = 2 * inter / (ps + gs + EPS)
    return iou, dice


def bootstrap_ci(values, n_boot=5000, alpha=0.05, seed=0):
    """Khoảng tin cậy 95% bằng bootstrap percentile (không cần giả định phân phối)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    n = len(values)
    for i in range(n_boot):
        sample = values[rng.integers(0, n, n)]
        means[i] = sample.mean()
    lo = np.percentile(means, 100 * alpha / 2)
    hi = np.percentile(means, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


# ============================================================
# LOAD MODEL
# ============================================================
def load_models(device):
    ck_u = torch.load(UNET_CHECKPOINT, weights_only=False, map_location=device)
    m_unet = UNet(in_channels=12, num_classes=1).to(device)
    m_unet.load_state_dict(ck_u["model_state_dict"]); m_unet.eval()

    ck_p = torch.load(UPERNET_CHECKPOINT, weights_only=False, map_location=device)
    m_uper = smp.UPerNet(encoder_name="resnet50", encoder_weights=None,
                         in_channels=12, classes=1).to(device)
    m_uper.load_state_dict(ck_p["model_state_dict"]); m_uper.eval()
    return m_unet, m_uper


# ============================================================
# CHẠY 1 ẢNH QUA CẢ 3 MODEL
# ============================================================
def du_doan_3_model(image_raw, m_unet, m_uper, device):
    mask_v3, _, _, _ = du_doan_v3(image_raw)            # full image
    image_norm = chuan_hoa(image_raw)
    mask_unet = predict_sliding(m_unet, image_norm, device, PATCH_SIZE)
    mask_uper = predict_sliding(m_uper, image_norm, device, PATCH_SIZE)
    return {"V3": mask_v3, "U-Net": mask_unet, "UPerNet": mask_uper}


# ============================================================
# VẼ
# ============================================================
def ve_confusion(cm, title, out_path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["KhongChay", "Chay"])
    ax.set_yticklabels(["KhongChay", "Chay"])
    ax.set_xlabel("Prediction"); ax.set_ylabel("Ground Truth")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            c = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color=c, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def ve_boxplot_iou(per_image_iou, out_path):
    """Boxplot phân bố IoU theo ảnh cho 3 model -> thấy độ ổn định."""
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [per_image_iou[m] for m in MODELS]
    bp = ax.boxplot(data, labels=MODELS, patch_artist=True, showmeans=True)
    for patch, color in zip(bp["boxes"], ["#E74C3C", "#3498DB", "#2ECC71"]):
        patch.set_facecolor(color); patch.set_alpha(0.6)
    ax.set_ylabel("IoU theo từng ảnh (chỉ ảnh có GT>0)")
    ax.set_title("Phân bố IoU theo ảnh · 3 model (test set)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def ve_bar_phan_tang(dice_theo_tang, out_path):
    """Bar chart Dice trung bình theo mức độ cháy, cho 3 model."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(CAC_TANG)); width = 0.25
    colors = {"V3": "#E74C3C", "U-Net": "#3498DB", "UPerNet": "#2ECC71"}
    for i, m in enumerate(MODELS):
        vals = [np.mean(dice_theo_tang[m][t]) if dice_theo_tang[m][t] else 0
                for t in CAC_TANG]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=m,
                      color=colors[m], alpha=0.85)
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                        f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(CAC_TANG, rotation=12, ha="right")
    ax.set_ylabel("Dice trung bình"); ax.set_ylim(0, 1)
    ax.set_title("Dice theo mức độ cháy của ảnh (phân tầng) · test set")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


# ============================================================
# MAIN
# ============================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 64)
    print("ĐÁNH GIÁ TỔNG HỢP 3 MODEL TRÊN TOÀN ẢNH (full-image, fair)")
    print("=" * 64)
    print(f"Thiết bị: {device}")

    for ck in [UNET_CHECKPOINT, UPERNET_CHECKPOINT]:
        if not ck.exists():
            print(f"[LỖI] Thiếu checkpoint: {ck}. Hãy chạy file 08 và 12 trước.")
            return

    m_unet, m_uper = load_models(device)
    test_ds = CEMSDataset("test", full_image=True)
    print(f"Số ảnh test: {len(test_ds)}\n")

    # Tích lũy
    pix = {m: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for m in MODELS}
    per_image_iou = {m: [] for m in MODELS}   # chỉ ảnh GT>0
    per_image_dice = {m: [] for m in MODELS}
    dice_theo_tang = {m: {t: [] for t in CAC_TANG} for m in MODELS}
    rows = []

    start = time.time()
    for idx in range(len(test_ds)):
        _, _, path = test_ds[idx]
        sd = Path(path)
        s2 = next(sd.glob("*_S2L2A.tif"))
        de = next(sd.glob("*_DEL.tif"))
        with rasterio.open(s2) as src:
            image_raw = src.read().astype(np.float32)
        with rasterio.open(de) as src:
            gt = src.read(1).astype(np.uint8)

        gt_ratio = float((gt > 0).mean())
        tang = phan_tang(gt_ratio)

        preds = du_doan_3_model(image_raw, m_unet, m_uper, device)

        row = {"idx": idx, "name": sd.name, "gt_ratio_pct": gt_ratio * 100,
               "tang": tang}
        for m in MODELS:
            tp, fp, fn, tn = pixel_counts(preds[m], gt)
            pix[m]["tp"] += tp; pix[m]["fp"] += fp
            pix[m]["fn"] += fn; pix[m]["tn"] += tn
            iou, dice = iou_dice_per_image(preds[m], gt)
            row[f"{m}_iou"] = iou if iou is not None else ""
            row[f"{m}_dice"] = dice if dice is not None else ""
            if iou is not None:
                per_image_iou[m].append(iou)
                per_image_dice[m].append(dice)
                if tang in dice_theo_tang[m]:
                    dice_theo_tang[m][tang].append(dice)
        rows.append(row)

        if idx < 5 or (idx + 1) % 20 == 0:
            print(f"  [{idx + 1}/{len(test_ds)}] {sd.name[:28]:28s} "
                  f"GT={gt_ratio*100:5.1f}% ({tang})")

    print(f"\nXong {len(test_ds)} ảnh trong {(time.time()-start)/60:.1f} phút.\n")

    # ---------- BẢNG 1: PIXEL-LEVEL (toàn bộ ảnh, gồm cả ảnh không cháy) ----------
    print("=" * 64)
    print("BẢNG 1 · METRIC PIXEL-LEVEL (toàn bộ test, gồm ảnh không cháy)")
    print("=" * 64)
    print(f"{'Model':<10}{'Precision':>11}{'Recall':>9}{'F1':>9}{'IoU(px)':>10}")
    print("-" * 64)
    bang1 = {}
    for m in MODELS:
        tp, fp, fn = pix[m]["tp"], pix[m]["fp"], pix[m]["fn"]
        prec = tp / (tp + fp + EPS)
        rec = tp / (tp + fn + EPS)
        f1 = 2 * prec * rec / (prec + rec + EPS)
        iou_px = tp / (tp + fp + fn + EPS)
        bang1[m] = dict(precision=prec, recall=rec, f1=f1, iou_px=iou_px)
        print(f"{m:<10}{prec:>11.4f}{rec:>9.4f}{f1:>9.4f}{iou_px:>10.4f}")
        cm = np.array([[pix[m]["tn"], pix[m]["fp"]],
                       [pix[m]["fn"], pix[m]["tp"]]])
        ve_confusion(cm, f"Confusion (pixel) · {m}",
                     OUTPUT_DIR / f"cm_pixel_{m.replace('-', '')}.png")

    # ---------- BẢNG 2: PER-IMAGE IoU/Dice + CI 95% (chỉ ảnh GT>0) ----------
    print("\n" + "=" * 64)
    print("BẢNG 2 · IoU/Dice TRUNG BÌNH THEO ẢNH (chỉ ảnh có GT>0)")
    print("=" * 64)
    n_valid = len(per_image_iou["V3"])
    print(f"Số ảnh có GT>0: {n_valid}")
    print(f"{'Model':<10}{'IoU mean±std':>18}{'IoU 95%CI':>20}"
          f"{'Dice mean±std':>18}")
    print("-" * 70)
    bang2 = {}
    for m in MODELS:
        ious = per_image_iou[m]; dices = per_image_dice[m]
        iou_lo, iou_hi = bootstrap_ci(ious)
        bang2[m] = dict(iou_mean=np.mean(ious), iou_std=np.std(ious),
                        iou_ci=(iou_lo, iou_hi),
                        dice_mean=np.mean(dices), dice_std=np.std(dices))
        print(f"{m:<10}{np.mean(ious):>10.4f}±{np.std(ious):<6.3f}"
              f"[{iou_lo:.3f}, {iou_hi:.3f}]    "
              f"{np.mean(dices):>8.4f}±{np.std(dices):<6.3f}")

    # ---------- KIỂM ĐỊNH Ý NGHĨA: U-Net vs UPerNet ----------
    print("\n" + "=" * 64)
    print("KIỂM ĐỊNH THỐNG KÊ · U-Net vs UPerNet (Wilcoxon signed-rank)")
    print("=" * 64)
    a = np.array(per_image_iou["U-Net"]); b = np.array(per_image_iou["UPerNet"])
    try:
        stat, pval = sps.wilcoxon(a, b)
        ket_luan = ("KHÁC BIỆT có ý nghĩa (p<0.05)" if pval < 0.05
                    else "KHÔNG đủ bằng chứng khác biệt (p>=0.05)")
        print(f"  Chênh lệch IoU trung bình (UPerNet - U-Net): "
              f"{(b.mean()-a.mean()):+.4f}")
        print(f"  Wilcoxon statistic = {stat:.1f}, p-value = {pval:.4f}")
        print(f"  => {ket_luan}")
    except Exception as e:
        pval = float("nan"); ket_luan = f"không chạy được ({e})"
        print(f"  [Cảnh báo] {e}")

    # ---------- BẢNG 3: PHÂN TẦNG THEO MỨC ĐỘ CHÁY ----------
    print("\n" + "=" * 64)
    print("BẢNG 3 · Dice TRUNG BÌNH THEO MỨC ĐỘ CHÁY (phân tầng)")
    print("=" * 64)
    header = f"{'Mức độ':<18}" + "".join(f"{m:>10}" for m in MODELS) + f"{'#ảnh':>7}"
    print(header); print("-" * len(header))
    for t in CAC_TANG:
        n_t = len(dice_theo_tang["V3"][t])
        line = f"{t:<18}"
        for m in MODELS:
            vals = dice_theo_tang[m][t]
            line += f"{(np.mean(vals) if vals else float('nan')):>10.3f}"
        line += f"{n_t:>7}"
        print(line)

    # ---------- LƯU FILE ----------
    ve_boxplot_iou(per_image_iou, OUTPUT_DIR / "boxplot_iou_3model.png")
    ve_bar_phan_tang(dice_theo_tang, OUTPUT_DIR / "dice_theo_muc_do.png")

    with open(OUTPUT_DIR / "per_image.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    with open(OUTPUT_DIR / "ket_qua_so.txt", "w", encoding="utf-8") as f:
        f.write("ĐÁNH GIÁ TỔNG HỢP 3 MODEL TRÊN TOÀN ẢNH (full-image)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Số ảnh test: {len(test_ds)} | Số ảnh có GT>0: {n_valid}\n\n")
        f.write("BẢNG 1 - PIXEL-LEVEL (toàn bộ test):\n")
        f.write(f"{'Model':<10}{'Precision':>11}{'Recall':>9}{'F1':>9}{'IoU(px)':>10}\n")
        for m in MODELS:
            b1 = bang1[m]
            f.write(f"{m:<10}{b1['precision']:>11.4f}{b1['recall']:>9.4f}"
                    f"{b1['f1']:>9.4f}{b1['iou_px']:>10.4f}\n")
        f.write("\nBẢNG 2 - PER-IMAGE (chỉ ảnh GT>0):\n")
        for m in MODELS:
            b2 = bang2[m]
            f.write(f"{m:<10} IoU={b2['iou_mean']:.4f}±{b2['iou_std']:.3f} "
                    f"CI95=[{b2['iou_ci'][0]:.3f},{b2['iou_ci'][1]:.3f}] "
                    f"Dice={b2['dice_mean']:.4f}±{b2['dice_std']:.3f}\n")
        f.write(f"\nWilcoxon U-Net vs UPerNet: p={pval:.4f} -> {ket_luan}\n")
        f.write("\nBẢNG 3 - Dice theo mức độ cháy:\n")
        f.write(f"{'Mức độ':<18}" + "".join(f"{m:>10}" for m in MODELS)
                + f"{'#ảnh':>7}\n")
        for t in CAC_TANG:
            n_t = len(dice_theo_tang["V3"][t])
            line = f"{t:<18}"
            for m in MODELS:
                vals = dice_theo_tang[m][t]
                line += f"{(np.mean(vals) if vals else float('nan')):>10.3f}"
            f.write(line + f"{n_t:>7}\n")

    print(f"\nXong! Tất cả ở: {OUTPUT_DIR.resolve()}")
    print("  - ket_qua_so.txt          (bảng cho báo cáo)")
    print("  - per_image.csv           (số liệu từng ảnh)")
    print("  - cm_pixel_*.png          (3 confusion matrix)")
    print("  - boxplot_iou_3model.png  (độ ổn định)")
    print("  - dice_theo_muc_do.png    (phân tầng)")


if __name__ == "__main__":
    main()
