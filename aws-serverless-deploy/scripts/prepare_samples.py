"""Prepare Sentinel-2 L2A sample GeoTIFFs and manifest for AWS S3 & local demo.

Copies 4 representative test scenes from D:/Toane/XLAS/Python/wildfires-cems/test/
(read-only) and generates an invalid 3-band GeoTIFF for DLQ/CloudWatch alarm testing.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds

_RASTERIO_PROJ_DATA = Path(rasterio.__file__).parent / "proj_data"
if _RASTERIO_PROJ_DATA.exists():
    os.environ["PROJ_DATA"] = str(_RASTERIO_PROJ_DATA)
    os.environ["PROJ_LIB"] = str(_RASTERIO_PROJ_DATA)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "worker"))
from inference_core import MIN_PIXELS_CLUSTER, compute_components  # noqa: E402
SAMPLE_DIR = PROJECT_ROOT / "sample_data"
DEMO_CACHE_DIR = PROJECT_ROOT / "frontend" / "demo_cache"
API_MANIFEST_PATH = PROJECT_ROOT / "backend" / "api" / "sample_manifest.json"
XLAS_TEST_ROOT = Path(r"D:\Toane\XLAS\Python\wildfires-cems\test")

METERS_PER_DEGREE_LAT = 110_540.0
METERS_PER_DEGREE_LON_EQUATOR = 111_320.0

SELECTED_SCENES = [
    {
        "id": "EMSR239_AOI01_01",
        "rel_dir": Path("EMSR239") / "AOI01" / "EMSR239_AOI01_01",
        "title_vi": "Cháy rừng quy mô lớn (EMSR239)",
        "title_en": "Large Wildfire Event (EMSR239)",
        "desc_vi": "Ảnh Sentinel-2 L2A 12 band với diện tích cháy lớn (~1,158 ha) — kích hoạt cảnh báo sớm Amazon SNS.",
        "desc_en": "12-band Sentinel-2 L2A scene with large burned area (~1,158 ha) — triggers Amazon SNS early warning.",
        "category": "large_fire",
    },
    {
        "id": "EMSR248_AOI04_01",
        "rel_dir": Path("EMSR248") / "AOI04" / "EMSR248_AOI04_01",
        "title_vi": "Cháy rừng quy mô trung bình (EMSR248)",
        "title_en": "Medium Wildfire Event (EMSR248)",
        "desc_vi": "Vùng cháy phân cụm rõ nét (~603 ha) — phù hợp kiểm tra khoanh vùng từng cụm cháy.",
        "desc_en": "Medium wildfire scene (~603 ha) with clear burned clusters — ideal for cluster area breakdown.",
        "category": "medium_fire",
    },
    {
        "id": "EMSR290_AOI03_01",
        "rel_dir": Path("EMSR290") / "AOI03" / "EMSR290_AOI03_01",
        "title_vi": "Cháy rừng diện tích nhỏ (EMSR290)",
        "title_en": "Small Wildfire Event (EMSR290)",
        "desc_vi": "Đám cháy nhỏ (~35.7 ha), kiểm chứng khả năng phát hiện sớm vượt ngưỡng cảnh báo 10 ha.",
        "desc_en": "Small wildfire (~35.7 ha), validating early detection above the 10 ha alert threshold.",
        "category": "small_fire",
    },
    {
        "id": "EMSR214_AOI06_04",
        "rel_dir": Path("EMSR214") / "AOI06" / "EMSR214_AOI06_04",
        "title_vi": "Ảnh không cháy / Đô thị - Đất trống (EMSR214)",
        "title_en": "Non-Fire Urban & Bare Soil Case Study (EMSR214)",
        "desc_vi": "Ảnh 0 ha cháy thật: Baseline V3 báo giả ~310 ha, trong khi U-Net ONNX lọc nhiễu dưới ngưỡng cảnh báo (<10 ha).",
        "desc_en": "Zero-burn ground truth: Baseline V3 falsely flags ~310 ha, whereas U-Net ONNX stays below the 10 ha alert threshold.",
        "category": "non_fire",
    },
]


def compute_geo_info(tif_path: Path) -> tuple[float, int, int, float | None, float | None, list[float] | None]:
    """Read pixel area (m2), width, height, WGS84 center coordinates, and WGS84 bounds."""
    with rasterio.open(tif_path) as src:
        transform = src.transform
        crs = src.crs
        bounds = src.bounds
        dx = abs(transform.a)
        dy = abs(transform.e)

        if crs is None:
            pixel_area = 100.0
            center_lat, center_lon, bounds_wgs84 = None, None, None
        else:
            if crs.is_geographic:
                center_lat = (bounds.top + bounds.bottom) / 2.0
                center_lon = (bounds.left + bounds.right) / 2.0
                bounds_wgs84 = [
                    round(float(bounds.left), 5),
                    round(float(bounds.bottom), 5),
                    round(float(bounds.right), 5),
                    round(float(bounds.top), 5),
                ]
                dx_m = dx * METERS_PER_DEGREE_LON_EQUATOR * np.cos(np.radians(center_lat))
                dy_m = dy * METERS_PER_DEGREE_LAT
                pixel_area = float(dx_m * dy_m)
            else:
                pixel_area = float(dx * dy)
                w, s, e, n = transform_bounds(crs, "EPSG:4326", *bounds)
                center_lon = float((w + e) / 2.0)
                center_lat = float((s + n) / 2.0)
                bounds_wgs84 = [round(float(w), 5), round(float(s), 5), round(float(e), 5), round(float(n), 5)]

        return pixel_area, int(src.width), int(src.height), center_lat, center_lon, bounds_wgs84


def save_gt_preview_png(del_path: Path, out_png: Path) -> tuple[int, int, int]:
    """Save Ground Truth DEL mask as a green transparent RGBA overlay PNG."""
    with rasterio.open(del_path) as src:
        mask = src.read(1)
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask > 0] = [16, 185, 129, 140]  # Emerald green semi-transparent
    binary = (mask > 0).astype(np.uint8)
    eroded = np.zeros_like(binary)
    if binary.any():
        import cv2  # local import keeps module importable without OpenCV
        eroded = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=2)
    rgba[(binary > 0) & (eroded == 0)] = [16, 185, 129, 255]
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")
    return int((mask > 0).sum()), h, w


def create_invalid_3band_geotiff(out_path: Path) -> None:
    """Create a deliberate 3-band RGB GeoTIFF (~50 KB) to test validation & SQS DLQ."""
    rng = np.random.default_rng(123)
    data = rng.uniform(0.05, 0.85, size=(3, 128, 128)).astype(np.float32)
    transform = from_bounds(106.6, 10.7, 106.7, 10.8, 128, 128)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=3,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        compress="lzw",
    ) as dst:
        dst.write(data)


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    samples = []
    for item in SELECTED_SCENES:
        src_dir = XLAS_TEST_ROOT / item["rel_dir"]
        s2_src = next(src_dir.glob("*_S2L2A.tif"))
        del_src = next(src_dir.glob("*_DEL.tif"))

        dst_tif = SAMPLE_DIR / s2_src.name
        if not dst_tif.exists() or dst_tif.stat().st_size != s2_src.stat().st_size:
            shutil.copy2(s2_src, dst_tif)

        pixel_area_m2, width, height, center_lat, center_lon, bounds_wgs84 = compute_geo_info(dst_tif)
        gt_png_name = f"gt_{item['id']}.png"
        gt_pixels, _, _ = save_gt_preview_png(del_src, DEMO_CACHE_DIR / gt_png_name)
        gt_ha = round((gt_pixels * pixel_area_m2) / 10_000.0, 2)

        # Ground-truth burn clusters, computed with the exact same rule as the models
        # (connected components, 8-connectivity, >= 100 px ~ 1 ha) for a fair comparison.
        with rasterio.open(del_src) as src:
            gt_mask = (src.read(1) > 0).astype(np.uint8)
        gt_clusters = compute_components(gt_mask, pixel_area_m2, min_pixels=MIN_PIXELS_CLUSTER)
        samples.append(
            {
                "id": item["id"],
                "filename": dst_tif.name,
                "s3_key": f"samples/{dst_tif.name}",
                "size_mb": round(dst_tif.stat().st_size / (1024 * 1024), 2),
                "width": width,
                "height": height,
                "bands": 12,
                "pixel_area_m2": round(pixel_area_m2, 2),
                "center_lat": round(center_lat, 5) if center_lat is not None else None,
                "center_lon": round(center_lon, 5) if center_lon is not None else None,
                "bounds_wgs84": bounds_wgs84,
                "gt_pixels": gt_pixels,
                "gt_ha": gt_ha,
                "gt_cluster_count": len(gt_clusters),
                "gt_clusters": gt_clusters[:50],
                "gt_preview_file": gt_png_name,
                "category": item["category"],
                "is_error_test": False,
                "title_vi": item["title_vi"],
                "title_en": item["title_en"],
                "desc_vi": item["desc_vi"],
                "desc_en": item["desc_en"],
            }
        )

    # Deliberate invalid 3-band file for SQS DLQ + CloudWatch Alarm lab validation
    invalid_path = SAMPLE_DIR / "invalid_3band_corrupted.tif"
    create_invalid_3band_geotiff(invalid_path)
    samples.append(
        {
            "id": "INVALID_3BAND_TEST",
            "filename": invalid_path.name,
            "s3_key": f"samples/{invalid_path.name}",
            "size_mb": round(invalid_path.stat().st_size / (1024 * 1024), 4),
            "width": 128,
            "height": 128,
            "bands": 3,
            "pixel_area_m2": None,
            "center_lat": 10.75,
            "center_lon": 106.65,
            "gt_pixels": 0,
            "gt_ha": None,
            "gt_preview_file": None,
            "category": "error_test",
            "is_error_test": True,
            "title_vi": "Ảnh lỗi 3 band (Kiểm thử SQS DLQ & Alarm)",
            "title_en": "Invalid 3-Band GeoTIFF (SQS DLQ & Alarm Test)",
            "desc_vi": "File RGB 3 band cố tình tạo lỗi để kiểm chứng Worker từ chối file sai chuẩn và đẩy sự kiện vào Dead-Letter Queue.",
            "desc_en": "Deliberate 3-band RGB GeoTIFF used to verify strict input validation, SQS DLQ routing, and CloudWatch Alarm.",
        }
    )

    manifest = {"samples": samples}
    manifest_json = json.dumps(manifest, indent=2, ensure_ascii=False)
    (SAMPLE_DIR / "manifest.json").write_text(manifest_json, encoding="utf-8")
    API_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    API_MANIFEST_PATH.write_text(manifest_json, encoding="utf-8")
    print(f"Prepared {len(samples)} sample entries in {SAMPLE_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
