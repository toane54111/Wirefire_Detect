"""Download real 12-band Sentinel-2 L2A wildfire GeoTIFF imagery in Vietnam.

Queries the public AWS Earth Search STAC API (no API key or login required),
streams only the cropped bounding window from Cloud Optimized GeoTIFFs (COGs)
on AWS Open Data, applies exact Processing Baseline radiometric scale/offset
correction, and writes a 12-band float32 GeoTIFF ready for direct upload to
the Wildfire Burned Area Segmentation web application.

Usage:
    python scripts/download_vietnam_wildfire.py
    python scripts/download_vietnam_wildfire.py --preset yokdon_2024 --size-km 6.4
    python scripts/download_vietnam_wildfire.py --lat 12.89378 --lon 107.63725 --start 2024-03-15 --end 2024-03-31
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

# Prevent conflicts with system-wide PostgreSQL/PostGIS PROJ installations on Windows.
_RASTERIO_PROJ_DATA = Path(rasterio.__file__).parent / "proj_data"
if _RASTERIO_PROJ_DATA.exists():
    os.environ["PROJ_DATA"] = str(_RASTERIO_PROJ_DATA)
    os.environ["PROJ_LIB"] = str(_RASTERIO_PROJ_DATA)

STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"

# Exact 12-band Sentinel-2 L2A order expected by Wildfires-CEMS / U-Net / UPerNet / V3:
# B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12
S2_L2A_BAND_ASSETS: list[tuple[str, str]] = [
    ("B01", "coastal"),
    ("B02", "blue"),
    ("B03", "green"),
    ("B04", "red"),
    ("B05", "rededge1"),
    ("B06", "rededge2"),
    ("B07", "rededge3"),
    ("B08", "nir"),
    ("B8A", "nir08"),
    ("B09", "nir09"),
    ("B11", "swir16"),
    ("B12", "swir22"),
]

VIETNAM_PRESETS: dict[str, dict[str, Any]] = {
    "yokdon_2024": {
        "title": "Vuon Quoc Gia Yok Don, Buon Don, Dak Lak (2024-02-16, chay rung mua kho)",
        "lat": 12.81698,
        "lon": 107.72703,
        "start": "2024-02-14",
        "end": "2024-02-20",
        "size_km": 6.4,
        "max_cloud": 15.0,
        "output_name": "VN_YokDon_DakLak_20240216_S2L2A.tif",
    },
    "hoanglien_2024": {
        "title": "Vuon Quoc Gia Hoang Lien, Ta Van, Sa Pa, Lao Cai (2024-03-06, sau vu chay 19/02/2024)",
        "lat": 22.25751,
        "lon": 103.87614,
        "start": "2024-03-01",
        "end": "2024-03-12",
        "size_km": 6.4,
        "max_cloud": 15.0,
        "output_name": "VN_HoangLien_SaPa_20240306_S2L2A.tif",
    },
    "camau_2024": {
        "title": "U Minh Ha / Tran Van Thoi, Ca Mau (2024-04-29, sau vu chay 10/04/2024)",
        "lat": 9.16632,
        "lon": 105.04187,
        "start": "2024-04-20",
        "end": "2024-05-05",
        "size_km": 6.4,
        "max_cloud": 35.0,
        "output_name": "VN_UMinhHa_CaMau_20240429_S2L2A.tif",
    },
}


def compute_wgs84_bbox(lat: float, lon: float, size_km: float) -> tuple[float, float, float, float]:
    """Compute a square WGS84 bounding box (west, south, east, north) around (lat, lon)."""
    half_km = size_km / 2.0
    dlat = half_km / 110.54
    dlon = half_km / (111.32 * np.cos(np.radians(lat)))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def search_sentinel2_scene(
    bbox: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    max_cloud: float = 25.0,
) -> dict[str, Any]:
    """Find the lowest-cloud Sentinel-2 L2A STAC item covering bbox in the date range."""
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": list(bbox),
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "limit": 20,
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
    }
    req = urllib.request.Request(
        STAC_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    features = data.get("features", [])
    if not features:
        raise RuntimeError(
            f"No Sentinel-2 L2A scenes found for bbox={bbox}, dates={start_date}..{end_date}, cloud<{max_cloud}%."
        )

    # Sort by cloud cover ascending and pick the cleanest scene that fully covers bbox with all 12 bands.
    features.sort(key=lambda f: float(f.get("properties", {}).get("eo:cloud_cover", 100.0)))
    required_assets = {asset_key for _, asset_key in S2_L2A_BAND_ASSETS}
    w, s, e, n = bbox
    for feat in features:
        if not required_assets.issubset(feat.get("assets", {}).keys()):
            continue
        fb = feat.get("bbox")
        if fb and len(fb) == 4 and fb[0] <= w and fb[1] <= s and fb[2] >= e and fb[3] >= n:
            return feat
    for feat in features:
        if required_assets.issubset(feat.get("assets", {}).keys()):
            return feat

    raise RuntimeError("Found Sentinel-2 scenes, but none contained all 12 required L2A band assets.")


def download_12band_geotiff(
    item: dict[str, Any],
    bbox: tuple[float, float, float, float],
    output_path: Path,
) -> Path:
    """Stream cropped 12-band 10m Sentinel-2 L2A reflectance GeoTIFF from AWS Open Data COGs."""
    assets = item["assets"]
    props = item.get("properties", {})
    print(f"Selected scene : {item['id']}")
    print(f"Acquisition    : {props.get('datetime', 'unknown')[:10]}")
    print(f"Tile cloud     : {props.get('eo:cloud_cover', 0.0):.2f}%")
    print(f"Baseline       : {props.get('s2:processing_baseline', 'unknown')}")

    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "AWS_NO_SIGN_REQUEST": "YES",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    }

    with rasterio.Env(**gdal_env):
        # Establish target 10m reference grid from B04 (red)
        with rasterio.open(assets["red"]["href"]) as ref_src:
            crs = ref_src.crs
            utm_bounds = transform_bounds("EPSG:4326", crs, *bbox)
            ref_window = from_bounds(*utm_bounds, transform=ref_src.transform).round_offsets().round_lengths()
            out_h = int(ref_window.height)
            out_w = int(ref_window.width)
            if out_h <= 0 or out_w <= 0 or out_h > 2000 or out_w > 2000:
                raise ValueError(f"Invalid cropped output size ({out_h}x{out_w}); must be in (0, 2000].")
            out_transform = ref_src.window_transform(ref_window)
            exact_utm_bounds = rasterio.windows.bounds(ref_window, ref_src.transform)

        # Auto-detect whether BOA +1000 DN offset is present in raw pixels.
        # Element84 sentinel-2-l2a COGs are already offset-harmonized (coastal median ~200-600),
        # whereas raw ESA PB>=04.00 SAFE data has coastal median ~1200-1600.
        with rasterio.open(assets["coastal"]["href"]) as c_src:
            c_win = from_bounds(*exact_utm_bounds, transform=c_src.transform)
            c_raw = c_src.read(1, window=c_win, boundless=True, fill_value=0)
            c_valid = c_raw[c_raw > 0]
            coastal_med = float(np.median(c_valid)) if c_valid.size else 500.0
        apply_pb04_offset = coastal_med > 1000.0
        boa_offset = -0.1 if apply_pb04_offset else 0.0
        print(f"Radiometric    : coastal raw median={coastal_med:.1f} -> scale=0.0001, offset={boa_offset}")

        stack = np.zeros((12, out_h, out_w), dtype=np.float32)

        for idx, (band_label, asset_key) in enumerate(S2_L2A_BAND_ASSETS):
            href = assets[asset_key]["href"]
            with rasterio.open(href) as src:
                win = from_bounds(*exact_utm_bounds, transform=src.transform)
                raw = src.read(
                    1,
                    window=win,
                    out_shape=(out_h, out_w),
                    resampling=Resampling.bilinear,
                    boundless=True,
                    fill_value=0,
                ).astype(np.float32)

            nodata_mask = raw <= 0.0
            refl = np.clip(raw * 0.0001 + boa_offset, 0.0, 2.0)
            refl[nodata_mask] = 0.0
            stack[idx] = refl
            print(
                f"  [{idx + 1:2d}/12] {band_label:3s} ({asset_key:8s}) -> "
                f"p50={float(np.median(refl)):.4f}, p95={float(np.percentile(refl, 95)):.4f}, max={float(np.max(refl)):.4f}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 12,
        "height": out_h,
        "width": out_w,
        "crs": crs,
        "transform": out_transform,
        "compress": "deflate",
        "interleave": "pixel",
    }
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(stack)
        for idx, (band_label, _) in enumerate(S2_L2A_BAND_ASSETS, start=1):
            dst.set_band_description(idx, band_label)
        dst.update_tags(
            SOURCE="Sentinel-2 L2A (AWS Earth Search Open Data)",
            SCENE_ID=item["id"],
            ACQUISITION_DATE=str(props.get("datetime", ""))[:10],
        )

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved GeoTIFF  : {output_path}")
    print(f"Dimensions     : 12 x {out_h} x {out_w} ({size_mb:.2f} MB, CRS={crs})")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Vietnam Sentinel-2 L2A wildfire 12-band GeoTIFF.")
    parser.add_argument(
        "--preset",
        choices=list(VIETNAM_PRESETS.keys()),
        default="hoanglien_2024",
        help="Built-in Vietnam wildfire location preset (default: hoanglien_2024).",
    )
    parser.add_argument("--lat", type=float, default=None, help="Custom center latitude (WGS84).")
    parser.add_argument("--lon", type=float, default=None, help="Custom center longitude (WGS84).")
    parser.add_argument("--start", type=str, default=None, help="Start date YYYY-MM-DD.")
    parser.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD.")
    parser.add_argument("--size-km", type=float, default=None, help="Square crop size in km (max ~19 km).")
    parser.add_argument("--max-cloud", type=float, default=None, help="Maximum tile cloud cover %%.")
    parser.add_argument("--output", type=str, default=None, help="Output .tif file path.")
    args = parser.parse_args()

    cfg = dict(VIETNAM_PRESETS[args.preset])
    lat = args.lat if args.lat is not None else cfg["lat"]
    lon = args.lon if args.lon is not None else cfg["lon"]
    start = args.start or cfg["start"]
    end = args.end or cfg["end"]
    size_km = args.size_km if args.size_km is not None else cfg["size_km"]
    max_cloud = args.max_cloud if args.max_cloud is not None else cfg["max_cloud"]

    default_out_dir = Path(__file__).resolve().parent.parent / "sample_data"
    out_path = Path(args.output) if args.output else (default_out_dir / cfg["output_name"])

    print(f"=== Downloading Vietnam Wildfire Sentinel-2 L2A ===")
    if args.lat is None and args.lon is None:
        print(f"Preset         : {args.preset} ({cfg['title']})")
    print(f"Center GPS     : lat={lat:.5f}, lon={lon:.5f} | crop={size_km} km x {size_km} km")
    print(f"Google Maps    : https://www.google.com/maps?q={lat:.5f},{lon:.5f}&t=k&z=12\n")

    bbox = compute_wgs84_bbox(lat, lon, size_km)
    item = search_sentinel2_scene(bbox, start, end, max_cloud=max_cloud)
    download_12band_geotiff(item, bbox, out_path)


if __name__ == "__main__":
    main()
