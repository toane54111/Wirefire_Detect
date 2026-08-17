"""
ĐỌC ẢNH ĐẦU VÀO CHI TIẾT - PHỤC VỤ CHƯƠNG 2.1 / 3.2 BÁO CÁO
Đề tài: Phát hiện cháy rừng trên ảnh vệ tinh

MỤC TIÊU (đúng phần cô bảo "trình bày thêm chi tiết đọc ảnh đầu vào"):
  1. In BẢNG METADATA của ảnh GeoTIFF (chứng minh đọc ảnh đúng cách):
     CRS, transform, dtype, số band, kích thước, bounds, vĩ độ, pixel size (m).
  2. Vẽ LƯỚI 12 BAND riêng lẻ (cho thấy "đa phổ" thực sự là gì).
  3. KIỂM CHỨNG THỨ TỰ BAND: chứng minh index 7 = B8 NIR, index 11 = B12 SWIR2
     bằng cách so NBR trung bình trên vùng cháy vs không cháy (theo mask GT).
     -> đây là lập luận quan trọng: ta KHÔNG giả định thứ tự band, ta KIỂM CHỨNG.
  4. Vẽ HISTOGRAM giá trị pixel trước/sau chuẩn hóa (làm rõ dải reflectance thật).
  5. Vẽ các chỉ số phái sinh: NBR, NDVI, NDWI + GT overlay.

CÁCH CHẠY:
  python 19_doc_input_chi_tiet.py
  python 19_doc_input_chi_tiet.py EMSR218/AOI01/EMSR218_AOI01_01   # chỉ định mẫu

GHI CHÚ: Sentinel-2 L2A có 12 band (KHÔNG có B10 Cirrus - band này bị loại ở mức L2A),
nên file .tif là 12 band chứ không phải 13.
"""

from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
import rasterio


# ============================================================
# CẤU HÌNH
# ============================================================
DATA_ROOT = Path("./wildfires-cems")
OUTPUT_DIR = Path("./ket_qua_doc_input")
OUTPUT_DIR.mkdir(exist_ok=True)
EPS = 1e-8

# Bản đồ band: (index trong mảng [0..11], mã band, tên, bước sóng nm, độ phân giải)
BAND_INFO = [
    (0,  "B1",  "Coastal/Aerosol", 443,  "60m"),
    (1,  "B2",  "Blue",            490,  "10m"),
    (2,  "B3",  "Green",           560,  "10m"),
    (3,  "B4",  "Red",             665,  "10m"),
    (4,  "B5",  "Red Edge 1",      705,  "20m"),
    (5,  "B6",  "Red Edge 2",      740,  "20m"),
    (6,  "B7",  "Red Edge 3",      783,  "20m"),
    (7,  "B8",  "NIR",             842,  "10m"),
    (8,  "B8A", "Narrow NIR",      865,  "20m"),
    (9,  "B9",  "Water Vapor",     945,  "60m"),
    (10, "B11", "SWIR 1",          1610, "20m"),
    (11, "B12", "SWIR 2",          2190, "20m"),
]

IDX_GREEN, IDX_RED, IDX_NIR, IDX_SWIR2 = 2, 3, 7, 11


# ============================================================
# CHỌN MẪU
# ============================================================
def chon_sample():
    """Cho phép chỉ định mẫu qua argv; mặc định lấy mẫu test đầu tiên."""
    if len(sys.argv) > 1:
        cand = DATA_ROOT / "train" / sys.argv[1]
        if not cand.exists():
            cand = DATA_ROOT / "test" / sys.argv[1]
        if cand.exists():
            return cand
        print(f"[Cảnh báo] Không thấy {sys.argv[1]}, sẽ tự tìm mẫu test.")
    # Tự tìm mẫu test đầu tiên đủ S2 + DEL
    for split in ["test", "train"]:
        sdir = DATA_ROOT / split
        if not sdir.exists():
            continue
        for emsr in sorted(sdir.iterdir()):
            if not emsr.is_dir(): continue
            for aoi in sorted(emsr.iterdir()):
                if not aoi.is_dir(): continue
                for s in sorted(aoi.iterdir()):
                    if s.is_dir() and list(s.glob("*_S2L2A.tif")) \
                            and list(s.glob("*_DEL.tif")):
                        return s
    return None


# ============================================================
# 1. IN BẢNG METADATA
# ============================================================
def in_metadata(s2_path, del_path):
    print("=" * 64)
    print("1. METADATA ẢNH ĐẦU VÀO (đọc bằng rasterio)")
    print("=" * 64)
    with rasterio.open(s2_path) as src:
        crs = src.crs
        tr = src.transform
        bounds = src.bounds
        arr = src.read()
        center_lat = (bounds.top + bounds.bottom) / 2

        # pixel size sang mét
        if crs is not None and crs.is_geographic:
            lat_rad = np.radians(center_lat)
            dx_m = abs(tr.a) * 111_320 * np.cos(lat_rad)
            dy_m = abs(tr.e) * 110_540
        else:
            dx_m, dy_m = abs(tr.a), abs(tr.e)

        print(f"  File           : {s2_path.name}")
        print(f"  Số band        : {src.count}  (Sentinel-2 L2A, không có B10 Cirrus)")
        print(f"  Kích thước     : {src.width} x {src.height} pixel")
        print(f"  Kiểu dữ liệu   : {src.dtypes[0]}")
        print(f"  CRS            : {crs}")
        print(f"  Đơn vị CRS     : {'độ (geographic)' if (crs and crs.is_geographic) else 'mét (projected)'}")
        print(f"  Nodata         : {src.nodata}")
        print(f"  Bounds         : {bounds}")
        print(f"  Vĩ độ trung tâm: {center_lat:.4f}°")
        print(f"  Pixel size     : {dx_m:.2f} m x {dy_m:.2f} m = {dx_m*dy_m:.2f} m²/pixel")
        print(f"  Giá trị pixel  : min={arr.min():.4f}  max={arr.max():.4f}  "
              f"mean={arr.mean():.4f}")
        print(f"  -> Dải reflectance ~[0, {arr.max():.1f}]: dữ liệu lưu reflectance "
              f"dạng thập phân (KHÔNG nhân 10000).")

    with rasterio.open(del_path) as src:
        mask = src.read(1)
        print(f"\n  Mask GT        : {del_path.name}")
        print(f"  Giá trị mask   : {np.unique(mask).tolist()}  (0=không cháy, 1=cháy)")
        print(f"  Tỷ lệ pixel cháy: {(mask > 0).mean()*100:.2f}%")
    return arr, mask


# ============================================================
# 2. LƯỚI 12 BAND
# ============================================================
def _stretch(a, p=2):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, p), np.percentile(a, 100 - p)
    return np.clip((a - lo) / (hi - lo + EPS), 0, 1)


def ve_luoi_12_band(arr, ten):
    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    fig.suptitle(f"12 band Sentinel-2 L2A · {ten}", fontsize=15)
    for ax, (idx, code, name, wl, res) in zip(axes.ravel(), BAND_INFO):
        ax.imshow(_stretch(arr[idx]), cmap="gray")
        nhan = f"[{idx}] {code} · {name}\n{wl} nm · {res}"
        # tô màu tiêu đề cho 4 band quan trọng
        mau = "red" if idx in (IDX_GREEN, IDX_RED, IDX_NIR, IDX_SWIR2) else "black"
        ax.set_title(nhan, fontsize=9, color=mau)
        ax.axis("off")
    plt.tight_layout()
    out = OUTPUT_DIR / f"luoi_12_band_{ten}.png"
    plt.savefig(out, dpi=110, bbox_inches="tight"); plt.close()
    print(f"\n  Đã lưu lưới 12 band: {out}")


# ============================================================
# 3. KIỂM CHỨNG THỨ TỰ BAND (quan trọng cho báo cáo)
# ============================================================
def kiem_chung_band(arr, mask):
    print("\n" + "=" * 64)
    print("3. KIỂM CHỨNG THỨ TỰ BAND (không giả định, mà chứng minh)")
    print("=" * 64)
    nir = arr[IDX_NIR].astype(np.float32)
    swir2 = arr[IDX_SWIR2].astype(np.float32)
    nbr = (nir - swir2) / (nir + swir2 + EPS)
    fire = mask > 0
    if fire.sum() == 0:
        print("  (Ảnh này không có pixel cháy -> chọn ảnh khác để kiểm chứng.)")
        return nbr
    nbr_fire = nbr[fire].mean()
    nbr_nofire = nbr[~fire].mean()
    print(f"  NBR trung bình trên vùng CHÁY     (theo mask): {nbr_fire:+.3f}")
    print(f"  NBR trung bình trên vùng KHÔNG cháy          : {nbr_nofire:+.3f}")
    print(f"  Chênh lệch                                   : {nbr_nofire - nbr_fire:+.3f}")
    if nbr_fire < nbr_nofire:
        print("  => ĐÚNG: vùng cháy có NBR thấp hơn rõ rệt. Điều này xác nhận")
        print("     index 7 thật sự là NIR (B8) và index 11 là SWIR2 (B12).")
        print("     Nếu thứ tự band sai, NBR sẽ không phân biệt được cháy/không.")
    else:
        print("  => CẢNH BÁO: NBR vùng cháy KHÔNG thấp hơn -> kiểm tra lại thứ tự band!")
    return nbr


# ============================================================
# 4. HISTOGRAM TRƯỚC/SAU CHUẨN HÓA
# ============================================================
def ve_histogram_chuan_hoa(arr, ten):
    raw = arr.ravel()
    norm = (np.clip(arr, 0.0, 1.5) / 1.5).ravel()  # giống chuan_hoa() ở file 06
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(raw, bins=80, color="#888", edgecolor="black", alpha=0.8)
    axes[0].set_title("Trước chuẩn hóa (reflectance gốc)")
    axes[0].set_xlabel("Giá trị pixel"); axes[0].set_ylabel("Số pixel")
    axes[0].axvline(1.5, color="red", ls="--", label="ngưỡng clip = 1.5")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].hist(norm, bins=80, color="#2E86C1", edgecolor="black", alpha=0.8)
    axes[1].set_title("Sau chuẩn hóa: clip[0,1.5] rồi chia 1.5 -> [0,1]")
    axes[1].set_xlabel("Giá trị pixel"); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / f"histogram_chuan_hoa_{ten}.png"
    plt.savefig(out, dpi=110, bbox_inches="tight"); plt.close()
    print(f"  Đã lưu histogram chuẩn hóa: {out}")


# ============================================================
# 5. CÁC CHỈ SỐ PHÁI SINH + GT
# ============================================================
def ve_chi_so(arr, mask, nbr, ten):
    nir = arr[IDX_NIR].astype(np.float32)
    red = arr[IDX_RED].astype(np.float32)
    green = arr[IDX_GREEN].astype(np.float32)
    ndvi = (nir - red) / (nir + red + EPS)
    ndwi = (green - nir) / (green + nir + EPS)
    rgb = np.stack([_stretch(arr[IDX_RED]), _stretch(arr[IDX_GREEN]),
                    _stretch(arr[1])], axis=-1)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"Đọc input + chỉ số phái sinh · {ten}", fontsize=14)
    axes[0, 0].imshow(rgb); axes[0, 0].set_title("RGB (B4-B3-B2)"); axes[0, 0].axis("off")
    im1 = axes[0, 1].imshow(ndvi, cmap="RdYlGn", vmin=-0.5, vmax=1)
    axes[0, 1].set_title("NDVI (thực vật)"); axes[0, 1].axis("off")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)
    im2 = axes[0, 2].imshow(ndwi, cmap="BrBG", vmin=-0.5, vmax=0.5)
    axes[0, 2].set_title("NDWI (>0 = nước)"); axes[0, 2].axis("off")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)
    im3 = axes[1, 0].imshow(nbr, cmap="RdYlGn", vmin=-0.5, vmax=1)
    axes[1, 0].set_title("NBR (chỉ số cháy)"); axes[1, 0].axis("off")
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)
    axes[1, 1].imshow(mask, cmap="hot"); axes[1, 1].set_title("Mask GT")
    axes[1, 1].axis("off")
    # overlay GT lên RGB
    over = rgb.copy()
    over[mask > 0] = [1, 0, 0]
    axes[1, 2].imshow(over); axes[1, 2].set_title("GT overlay lên RGB")
    axes[1, 2].axis("off")
    plt.tight_layout()
    out = OUTPUT_DIR / f"chi_so_phai_sinh_{ten}.png"
    plt.savefig(out, dpi=110, bbox_inches="tight"); plt.close()
    print(f"  Đã lưu chỉ số phái sinh: {out}")


# ============================================================
# MAIN
# ============================================================
def main():
    sample = chon_sample()
    if sample is None:
        print("[LỖI] Không tìm thấy mẫu nào. Kiểm tra DATA_ROOT.")
        return
    s2 = next(sample.glob("*_S2L2A.tif"))
    de = next(sample.glob("*_DEL.tif"))
    ten = sample.name
    print(f"Mẫu phân tích: {sample}\n")

    arr, mask = in_metadata(s2, de)
    ve_luoi_12_band(arr, ten)
    nbr = kiem_chung_band(arr, mask)
    print("\n4 & 5. Vẽ hình minh họa...")
    ve_histogram_chuan_hoa(arr, ten)
    ve_chi_so(arr, mask, nbr, ten)

    print(f"\nXong! Mở thư mục '{OUTPUT_DIR}' để lấy hình cho báo cáo:")
    print(f"  - luoi_12_band_{ten}.png          (Chương 3: 12 band đa phổ)")
    print(f"  - histogram_chuan_hoa_{ten}.png   (Chương 4.1: trước/sau chuẩn hóa)")
    print(f"  - chi_so_phai_sinh_{ten}.png      (Chương 2/4: NBR/NDVI/NDWI + GT)")
    print(f"  + bảng metadata in ở trên (copy vào Chương 3.2)")


if __name__ == "__main__":
    main()
