"""
MINH HOẠ CÁC PHÉP TĂNG CƯỜNG DỮ LIỆU (cho báo cáo)

Sinh MỘT hình lưới 2x4 (gần vuông, không bị dài) minh họa các phép augmentation
mà nhóm dùng khi huấn luyện:
    Ảnh gốc | Random crop 256 | Lật ngang | Lật dọc
    Xoay 90° | Xoay 180° | Xoay 270° | Kết hợp ngẫu nhiên

Mỗi ô ghi rõ tên phương pháp. Phép lật/xoay áp dụng trên patch 256x256
(đúng cái model thực sự nhìn thấy) để thấy rõ tác dụng; ô "Ảnh gốc" vẽ cả
khung đỏ đánh dấu vị trí được crop.

CÁCH CHẠY:
  python 21_minh_hoa_augmentation.py
  # tuỳ chọn: đổi SAMPLE_IDX hoặc SEED bên dưới để lấy mẫu/khung crop khác
"""

from pathlib import Path

import numpy as np
import rasterio
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from importlib import import_module
import sys
sys.path.insert(0, str(Path(__file__).parent))

dataloader = import_module("06_dataloader")
CEMSDataset = dataloader.CEMSDataset

# ============================================================
# CẤU HÌNH
# ============================================================
OUTPUT_DIR = Path("./ket_qua_augmentation")
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLE_IDX = 1        # chọn ảnh test nào (đổi nếu muốn mẫu khác)
PATCH_SIZE = 256
SEED = 42             # cố định vị trí crop để tái lập
EPS = 1e-8


def stretch_rgb(image_raw):
    """Tạo ảnh RGB hiển thị từ 12 band: B4(Red,idx3) B3(Green,idx2) B2(Blue,idx1)."""
    def _st(a):
        a = a.astype(np.float32)
        lo, hi = np.percentile(a, 2), np.percentile(a, 98)
        return np.clip((a - lo) / (hi - lo + EPS), 0, 1)
    return np.stack([_st(image_raw[3]), _st(image_raw[2]), _st(image_raw[1])],
                    axis=-1)


def chon_vi_tri_crop(mask, patch_size, rng):
    """Ưu tiên crop quanh vùng cháy để patch có nội dung rõ; nếu không có thì ngẫu nhiên."""
    h, w = mask.shape
    if h < patch_size or w < patch_size:
        return 0, 0
    ys, xs = np.where(mask > 0)
    if len(ys) > 0:
        cy, cx = int(ys.mean()), int(xs.mean())
        top = np.clip(cy - patch_size // 2, 0, h - patch_size)
        left = np.clip(cx - patch_size // 2, 0, w - patch_size)
    else:
        top = rng.integers(0, h - patch_size + 1)
        left = rng.integers(0, w - patch_size + 1)
    return int(top), int(left)


def main():
    rng = np.random.default_rng(SEED)

    test_ds = CEMSDataset("test", full_image=True)
    _, _, path = test_ds[SAMPLE_IDX]
    sample_dir = Path(path)
    s2_file = next(sample_dir.glob("*_S2L2A.tif"))
    del_file = next(sample_dir.glob("*_DEL.tif"))
    with rasterio.open(s2_file) as src:
        image_raw = src.read().astype(np.float32)
    with rasterio.open(del_file) as src:
        mask_gt = src.read(1).astype(np.uint8)

    rgb_full = stretch_rgb(image_raw)
    top, left = chon_vi_tri_crop(mask_gt, PATCH_SIZE, rng)
    patch = rgb_full[top:top + PATCH_SIZE, left:left + PATCH_SIZE]

    # Các phép augmentation trên patch
    augmentations = [
        ("Lật ngang", np.fliplr(patch)),
        ("Lật dọc", np.flipud(patch)),
        ("Xoay 90°", np.rot90(patch, k=1)),
        ("Xoay 180°", np.rot90(patch, k=2)),
        ("Xoay 270°", np.rot90(patch, k=3)),
    ]
    # Kết hợp ngẫu nhiên (như pipeline online): lật + xoay ngẫu nhiên
    combo = patch.copy()
    if rng.random() > 0.5:
        combo = np.fliplr(combo)
    if rng.random() > 0.5:
        combo = np.flipud(combo)
    combo = np.rot90(combo, k=int(rng.integers(0, 4)))

    # ----- Vẽ lưới 2x4 -----
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    fig.suptitle("Minh hoạ các phép tăng cường dữ liệu (geometric augmentation)",
                 fontsize=14, y=0.98)
    axes = axes.ravel()

    # Ô 0: ảnh gốc + khung crop
    axes[0].imshow(rgb_full)
    rect = mpatches.Rectangle((left, top), PATCH_SIZE, PATCH_SIZE,
                              linewidth=2.2, edgecolor="red", facecolor="none")
    axes[0].add_patch(rect)
    axes[0].set_title("Ảnh gốc (khung đỏ = vùng crop)", fontsize=11)

    # Ô 1: random crop
    axes[1].imshow(patch)
    axes[1].set_title("Random crop 256×256", fontsize=11)

    # Ô 2..6: các phép
    for i, (ten, img) in enumerate(augmentations, start=2):
        axes[i].imshow(img)
        axes[i].set_title(ten, fontsize=11)

    # Ô 7: kết hợp
    axes[7].imshow(combo)
    axes[7].set_title("\nKết hợp ngẫu nhiên(lật + xoay, mỗi epoch khác nhau)",
                      fontsize=11)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out = OUTPUT_DIR / "minh_hoa_augmentation.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Đã lưu: {out}")
    print(f"  Mẫu dùng : {sample_dir.name}")
    print(f"  Vị trí crop: top={top}, left={left}")


if __name__ == "__main__":
    main()
