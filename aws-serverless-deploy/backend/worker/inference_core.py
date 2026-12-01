"""PyTorch-free Sentinel-2 wildfire inference core for AWS Lambda Container.

Ports preprocessing, Baseline V3 (NBR + NDWI), sliding-window U-Net & UPerNet
ONNX inference, latitude-adjusted burned area estimation, and PNG overlay
rendering from D:/Toane/XLAS/Python without requiring PyTorch or Matplotlib.
"""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import rasterio
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds

_RASTERIO_PROJ_DATA = Path(rasterio.__file__).parent / "proj_data"
if _RASTERIO_PROJ_DATA.exists():
    os.environ["PROJ_DATA"] = str(_RASTERIO_PROJ_DATA)
    os.environ["PROJ_LIB"] = str(_RASTERIO_PROJ_DATA)

# ============================================================
# CONSTANTS (matched with XLAS project)
# ============================================================
MAX_IMAGE_SIZE = 2000
MIN_PIXELS_CLUSTER = 100
DEFAULT_PIXEL_AREA_M2 = 100.0
PATCH_SIZE = 256
SLIDING_STRIDE = int(os.environ.get("INFERENCE_STRIDE", "240"))
BATCH_SIZE = int(os.environ.get("INFERENCE_BATCH_SIZE", "4"))

NBR_THRESHOLD = -0.10
NDWI_THRESHOLD = 0.0

B3_GREEN_IDX = 2
B8_NIR_IDX = 7
B12_SWIR2_IDX = 11

METERS_PER_DEGREE_LAT = 110_540.0
METERS_PER_DEGREE_LON_EQUATOR = 111_320.0
EPS = 1e-8

VALID_MODEL_MODES = {"all", "unet", "upernet", "v3", "both"}


class ValidationError(ValueError):
    """Raised when an uploaded GeoTIFF violates Sentinel-2 12-band constraints."""


def create_ort_session(model_path: str | Path) -> ort.InferenceSession:
    """Create a CPU-optimized ONNX Runtime session for Sentinel-2 segmentation."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_cpu_mem_arena = False
    opts.intra_op_num_threads = int(os.environ.get("ORT_INTRA_THREADS", "2"))
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _extract_geo_metadata(src: rasterio.DatasetReader) -> dict[str, Any]:
    """Compute true pixel area (m2), WGS84 center coordinates, and WGS84 bounds."""
    transform = src.transform
    crs = src.crs
    bounds = src.bounds

    dx = abs(transform.a)
    dy = abs(transform.e)

    if crs is None:
        return {
            "pixel_area_m2": DEFAULT_PIXEL_AREA_M2,
            "center_lat": None,
            "center_lon": None,
            "bounds_wgs84": None,
            "crs": None,
        }

    if crs.is_geographic:
        center_lat = float((bounds.top + bounds.bottom) / 2.0)
        center_lon = float((bounds.left + bounds.right) / 2.0)
        bounds_wgs84 = [
            round(float(bounds.left), 5),
            round(float(bounds.bottom), 5),
            round(float(bounds.right), 5),
            round(float(bounds.top), 5),
        ]
        dx_m = dx * METERS_PER_DEGREE_LON_EQUATOR * np.cos(np.radians(center_lat))
        dy_m = dy * METERS_PER_DEGREE_LAT
        pixel_area_m2 = float(dx_m * dy_m)
    else:
        pixel_area_m2 = float(dx * dy)
        try:
            w, s, e, n = transform_bounds(crs, "EPSG:4326", *bounds)
            center_lon = float((w + e) / 2.0)
            center_lat = float((s + n) / 2.0)
            bounds_wgs84 = [round(float(w), 5), round(float(s), 5), round(float(e), 5), round(float(n), 5)]
        except Exception:
            center_lat, center_lon = None, None
            bounds_wgs84 = None

    if pixel_area_m2 <= 0 or not np.isfinite(pixel_area_m2):
        pixel_area_m2 = DEFAULT_PIXEL_AREA_M2

    return {
        "pixel_area_m2": pixel_area_m2,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "bounds_wgs84": bounds_wgs84,
        "crs": str(crs),
    }


def validate_and_load_geotiff(
    file_bytes_or_path: bytes | bytearray | str | Path,
    filename: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate 3-layer Sentinel-2 L2A GeoTIFF rules and return (image_raw, metadata)."""
    resolved_name = filename
    if resolved_name is None and isinstance(file_bytes_or_path, (str, Path)):
        resolved_name = Path(file_bytes_or_path).name
    resolved_name = (resolved_name or "unknown.tif").lower()

    if not (resolved_name.endswith(".tif") or resolved_name.endswith(".tiff")):
        raise ValidationError("Invalid file extension: file must end with .tif or .tiff")

    def _read_src(src: rasterio.DatasetReader) -> tuple[np.ndarray, dict[str, Any]]:
        image = src.read().astype(np.float32)
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)

        if image.ndim != 3 or image.shape[0] != 12:
            bands = image.shape[0] if image.ndim == 3 else 0
            raise ValidationError(
                f"Invalid band count: Sentinel-2 L2A requires 12 bands, got {bands} band(s)."
            )

        _, h, w = image.shape
        if h > MAX_IMAGE_SIZE or w > MAX_IMAGE_SIZE:
            raise ValidationError(
                f"Image dimensions ({h}x{w}) exceed maximum allowed size ({MAX_IMAGE_SIZE}x{MAX_IMAGE_SIZE})."
            )

        vmax = float(np.nanmax(image))
        if vmax <= 0.0 or vmax > 100.0:
            raise ValidationError(
                f"Abnormal reflectance range (max={vmax:.4f}). Expected Sentinel-2 L2A reflectance in (0, 100]."
            )

        geo_meta = _extract_geo_metadata(src)
        geo_meta["height"] = int(h)
        geo_meta["width"] = int(w)
        geo_meta["bands"] = int(image.shape[0])
        return image, geo_meta

    try:
        if isinstance(file_bytes_or_path, (bytes, bytearray)):
            with MemoryFile(bytes(file_bytes_or_path)) as memfile:
                with memfile.open() as src:
                    return _read_src(src)
        else:
            with rasterio.open(file_bytes_or_path) as src:
                return _read_src(src)
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"Failed to decode GeoTIFF file: {exc}") from exc


def chuan_hoa(image: np.ndarray) -> np.ndarray:
    """Normalize Sentinel-2 reflectance into [0, 1] by clipping outliers at 1.5."""
    return np.clip(image, 0.0, 1.5) / 1.5


def _smart_grid_starts(length: int, patch_size: int, stride: int) -> list[int]:
    """Compute border-aligned patch coordinates without wasteful multiple-of-256 padding."""
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size, stride))
    last = length - patch_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def predict_sliding_onnx(
    ort_session: ort.InferenceSession,
    image_norm: np.ndarray,
    patch_size: int = PATCH_SIZE,
    stride: int = SLIDING_STRIDE,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Run batched border-aligned sliding-window inference using ONNX Runtime CPU."""
    _, h, w = image_norm.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h or pad_w:
        image_padded = np.pad(image_norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    else:
        image_padded = image_norm
    _, h_pad, w_pad = image_padded.shape

    full_mask = np.zeros((h_pad, w_pad), dtype=np.float32)
    count = np.zeros((h_pad, w_pad), dtype=np.float32)

    tops = _smart_grid_starts(h_pad, patch_size, stride)
    lefts = _smart_grid_starts(w_pad, patch_size, stride)
    coords = [(top, left) for top in tops for left in lefts]

    input_name = ort_session.get_inputs()[0].name
    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start : start + batch_size]
        batch_arr = np.stack(
            [image_padded[:, t : t + patch_size, l : l + patch_size] for t, l in batch_coords],
            axis=0,
        ).astype(np.float32)
        logits = ort_session.run(None, {input_name: batch_arr})[0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0, :, :], -50.0, 50.0)))
        for idx, (top, left) in enumerate(batch_coords):
            full_mask[top : top + patch_size, left : left + patch_size] += probs[idx]
            count[top : top + patch_size, left : left + patch_size] += 1.0

    full_mask /= np.maximum(count, 1.0)
    return (full_mask[:h, :w] > 0.5).astype(np.uint8)


def predict_baseline_v3(
    image_raw: np.ndarray,
    nbr_thr: float = NBR_THRESHOLD,
    ndwi_thr: float = NDWI_THRESHOLD,
) -> np.ndarray:
    """Traditional remote sensing baseline V3: NBR < -0.10 minus water via NDWI > 0.0."""
    green = cv2.GaussianBlur(image_raw[B3_GREEN_IDX], (5, 5), 0)
    nir = cv2.GaussianBlur(image_raw[B8_NIR_IDX], (5, 5), 0)
    swir2 = cv2.GaussianBlur(image_raw[B12_SWIR2_IDX], (5, 5), 0)

    nbr = np.clip((nir - swir2) / (nir + swir2 + EPS), -1.0, 1.0)
    ndwi = np.clip((green - nir) / (green + nir + EPS), -1.0, 1.0)

    mask_fire_raw = (nbr < nbr_thr).astype(np.uint8)
    mask_water = (ndwi > ndwi_thr).astype(np.uint8)
    mask_fire = mask_fire_raw * (1 - mask_water)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask_fire, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    return (mask > 0).astype(np.uint8)


def compute_total_area(mask: np.ndarray, pixel_area_m2: float) -> dict[str, Any]:
    """Compute burned pixel count and area in m2, hectares, and km2."""
    n_pixels = int((mask > 0).sum())
    area_m2 = float(n_pixels * pixel_area_m2)
    return {
        "n_pixels": n_pixels,
        "area_m2": round(area_m2, 2),
        "area_ha": round(area_m2 / 10_000.0, 4),
        "area_km2": round(area_m2 / 1_000_000.0, 6),
    }


def compute_components(
    mask: np.ndarray,
    pixel_area_m2: float,
    min_pixels: int = MIN_PIXELS_CLUSTER,
) -> list[dict[str, Any]]:
    """Extract connected burn clusters >= min_pixels, sorted descending by area."""
    mask_uint8 = (mask > 0).astype(np.uint8)
    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)

    components: list[dict[str, Any]] = []
    for label_id in range(1, n_labels):
        n_pix = int(stats[label_id, cv2.CC_STAT_AREA])
        if n_pix < min_pixels:
            continue

        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[label_id]
        area_m2 = float(n_pix * pixel_area_m2)

        components.append(
            {
                "n_pixels": n_pix,
                "area_m2": round(area_m2, 2),
                "area_ha": round(area_m2 / 10_000.0, 4),
                "bbox": [x, y, w, h],
                "centroid": [round(float(cx), 2), round(float(cy), 2)],
            }
        )

    components.sort(key=lambda c: -c["area_m2"])
    for idx, comp in enumerate(components, start=1):
        comp["id"] = idx
    return components


def format_area(area_m2: float) -> str:
    """Human-readable area formatting (m2 / ha / km2)."""
    if area_m2 >= 1_000_000:
        return f"{area_m2 / 1_000_000:.2f} km²"
    if area_m2 >= 10_000:
        return f"{area_m2 / 10_000:.2f} ha"
    return f"{area_m2:.0f} m²"


def _stretch_channel(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, 2), np.percentile(arr, 98)
    return np.clip((arr - lo) / (hi - lo + EPS), 0.0, 1.0)


def render_rgb_png_bytes(image_raw: np.ndarray) -> bytes:
    """Render Sentinel-2 bands B4(Red), B3(Green), B2(Blue) into an RGB PNG."""
    rgb = np.stack(
        [
            _stretch_channel(image_raw[3]),
            _stretch_channel(image_raw[2]),
            _stretch_channel(image_raw[1]),
        ],
        axis=-1,
    )
    rgb_uint8 = (rgb * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def render_mask_rgba_png_bytes(
    mask: np.ndarray,
    color: tuple[int, int, int, int] = (239, 68, 68, 150),
) -> bytes:
    """Render binary burn mask as a transparent RGBA PNG overlay with a solid outline.

    The opaque 2px contour keeps every model's burn boundary readable even when
    the fill colour is close to the burn-scar tone of the Sentinel-2 RGB composite.
    """
    h, w = mask.shape
    binary = (mask > 0).astype(np.uint8)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[binary > 0] = color
    eroded = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=2)
    edge = (binary > 0) & (eroded == 0)
    rgba[edge] = (color[0], color[1], color[2], 255)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _summarize_model(mask: np.ndarray, pixel_area_m2: float, elapsed_ms: float) -> dict[str, Any]:
    total = compute_total_area(mask, pixel_area_m2)
    clusters = compute_components(mask, pixel_area_m2, min_pixels=MIN_PIXELS_CLUSTER)
    return {
        "n_pixels": total["n_pixels"],
        "area_m2": total["area_m2"],
        "area_ha": total["area_ha"],
        "area_km2": total["area_km2"],
        "area_formatted": format_area(total["area_m2"]),
        "cluster_count": len(clusters),
        "largest_cluster_ha": clusters[0]["area_ha"] if clusters else 0.0,
        "inference_ms": round(elapsed_ms, 1),
        "clusters": clusters,
    }


def _normalize_sessions(
    ort_sessions: dict[str, ort.InferenceSession] | ort.InferenceSession | None,
) -> dict[str, ort.InferenceSession]:
    if ort_sessions is None:
        return {}
    if isinstance(ort_sessions, dict):
        return {k: v for k, v in ort_sessions.items() if v is not None}
    return {"unet": ort_sessions}


def analyze_scene(
    file_bytes_or_path: bytes | bytearray | str | Path,
    filename: str | None,
    ort_sessions: dict[str, ort.InferenceSession] | ort.InferenceSession | None,
    model_mode: str = "all",
    alert_threshold_ha: float = 10.0,
) -> dict[str, Any]:
    """Validate GeoTIFF, run requested models (v3 / unet / upernet), and render PNGs."""
    mode = (model_mode or "all").lower()
    if mode not in VALID_MODEL_MODES:
        mode = "all"

    sessions = _normalize_sessions(ort_sessions)
    t_start = time.perf_counter()
    image_raw, geo_meta = validate_and_load_geotiff(file_bytes_or_path, filename=filename)
    pixel_area_m2 = geo_meta["pixel_area_m2"]

    run_v3 = mode in {"all", "both", "v3"}
    run_unet = mode in {"all", "both", "unet"}
    run_upernet = mode in {"all", "upernet"}

    models_result: dict[str, Any] = {}
    artifacts: dict[str, bytes] = {
        "rgb_png": render_rgb_png_bytes(image_raw),
    }

    image_norm = chuan_hoa(image_raw) if (run_unet or run_upernet) else None

    if run_v3:
        t_v = time.perf_counter()
        mask_v3 = predict_baseline_v3(image_raw)
        v3_ms = (time.perf_counter() - t_v) * 1000.0
        models_result["v3"] = _summarize_model(mask_v3, pixel_area_m2, v3_ms)
        artifacts["mask_v3_png"] = render_mask_rgba_png_bytes(mask_v3, color=(245, 158, 11, 150))

    if run_unet:
        unet_sess = sessions.get("unet")
        if unet_sess is None:
            raise RuntimeError("ONNX Runtime session for 'unet' is required.")
        t_u = time.perf_counter()
        mask_unet = predict_sliding_onnx(unet_sess, image_norm, patch_size=PATCH_SIZE, batch_size=BATCH_SIZE)
        unet_ms = (time.perf_counter() - t_u) * 1000.0
        models_result["unet"] = _summarize_model(mask_unet, pixel_area_m2, unet_ms)
        artifacts["mask_unet_png"] = render_mask_rgba_png_bytes(mask_unet, color=(239, 68, 68, 150))

    if run_upernet:
        uper_sess = sessions.get("upernet")
        if uper_sess is None:
            raise RuntimeError("ONNX Runtime session for 'upernet' is required.")
        t_up = time.perf_counter()
        mask_uper = predict_sliding_onnx(uper_sess, image_norm, patch_size=PATCH_SIZE, batch_size=BATCH_SIZE)
        uper_ms = (time.perf_counter() - t_up) * 1000.0
        models_result["upernet"] = _summarize_model(mask_uper, pixel_area_m2, uper_ms)
        artifacts["mask_upernet_png"] = render_mask_rgba_png_bytes(mask_uper, color=(34, 211, 238, 150))

    if "unet" in models_result:
        primary_model = "unet"
    elif "upernet" in models_result:
        primary_model = "upernet"
    else:
        primary_model = "v3"

    primary_summary = models_result[primary_model]
    burned_area_ha = float(primary_summary["area_ha"])
    alert_triggered = burned_area_ha >= float(alert_threshold_ha)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    center_lat = geo_meta.get("center_lat")
    center_lon = geo_meta.get("center_lon")
    google_maps_url = (
        f"https://www.google.com/maps?q={center_lat:.5f},{center_lon:.5f}&t=k&z=12"
        if center_lat is not None and center_lon is not None
        else None
    )

    report = {
        "filename": filename or (Path(file_bytes_or_path).name if isinstance(file_bytes_or_path, (str, Path)) else "scene.tif"),
        "model_mode": mode,
        "primary_model": primary_model,
        "alert_threshold_ha": float(alert_threshold_ha),
        "alert_triggered": alert_triggered,
        "primary_area_ha": burned_area_ha,
        "primary_area_km2": primary_summary["area_km2"],
        "primary_cluster_count": primary_summary["cluster_count"],
        "total_processing_ms": round(total_ms, 1),
        "metadata": {
            "width": geo_meta["width"],
            "height": geo_meta["height"],
            "bands": geo_meta["bands"],
            "pixel_area_m2": round(pixel_area_m2, 2),
            "crs": geo_meta.get("crs"),
            "center_lat": round(center_lat, 5) if center_lat is not None else None,
            "center_lon": round(center_lon, 5) if center_lon is not None else None,
            "bounds_wgs84": geo_meta.get("bounds_wgs84"),
            "google_maps_url": google_maps_url,
        },
        "models": models_result,
    }

    return {
        "report": report,
        "artifacts": artifacts,
    }
