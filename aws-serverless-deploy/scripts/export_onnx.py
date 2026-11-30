"""Export trained U-Net and UPerNet checkpoints from D:/Toane/XLAS to self-contained ONNX models.

Runs under D:/Toane/XLAS/Python/venv/Scripts/python.exe with .build_deps on sys.path
so D:/Toane/XLAS remains strictly read-only.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILD_DEPS = PROJECT_ROOT / ".build_deps"
if BUILD_DEPS.exists():
    sys.path.insert(0, str(BUILD_DEPS))

import numpy as np
import onnx
import onnxruntime as ort
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

XLAS_DIR = Path(r"D:\Toane\XLAS\Python")
UNET_SCRIPT = XLAS_DIR / "08_train_unet.py"
UNET_CHECKPOINT = XLAS_DIR / "ket_qua_unet_v2" / "best_model.pt"
UPERNET_CHECKPOINT = XLAS_DIR / "ket_qua_upernet_v2" / "best_model.pt"
BENCHMARK_TIF = (
    XLAS_DIR
    / "wildfires-cems"
    / "test"
    / "EMSR239"
    / "AOI01"
    / "EMSR239_AOI01_01"
    / "EMSR239_AOI01_01_S2L2A.tif"
)
MODELS_DIR = PROJECT_ROOT / "backend" / "worker" / "models"
UNET_ONNX_PATH = MODELS_DIR / "unet_sentinel2.onnx"
UPERNET_ONNX_PATH = MODELS_DIR / "upernet_sentinel2.onnx"
BENCHMARK_REPORT_PATH = MODELS_DIR / "benchmark_report.json"


class ExactAdaptiveAvgPool2d(nn.Module):
    """ONNX-exportable exact drop-in replacement for nn.AdaptiveAvgPool2d."""

    def __init__(self, output_size: int | tuple[int, int]) -> None:
        super().__init__()
        if isinstance(output_size, int):
            self.output_size = (output_size, output_size)
        else:
            self.output_size = (int(output_size[0]), int(output_size[1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ih, iw = int(x.shape[2]), int(x.shape[3])
        oh, ow = self.output_size
        if ih % oh == 0 and iw % ow == 0:
            kh, kw = ih // oh, iw // ow
            return F.avg_pool2d(x, kernel_size=(kh, kw), stride=(kh, kw))

        rows = []
        for i in range(oh):
            h0 = (i * ih) // oh
            h1 = math.ceil(((i + 1) * ih) / oh)
            cols = []
            for j in range(ow):
                w0 = (j * iw) // ow
                w1 = math.ceil(((j + 1) * iw) / ow)
                cols.append(x[:, :, h0:h1, w0:w1].mean(dim=(2, 3), keepdim=True))
            rows.append(torch.cat(cols, dim=3))
        return torch.cat(rows, dim=2)


def replace_adaptive_pool(mod: nn.Module) -> None:
    """Recursively replace nn.AdaptiveAvgPool2d modules for clean ONNX export."""
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.AdaptiveAvgPool2d):
            setattr(mod, name, ExactAdaptiveAvgPool2d(child.output_size))
        else:
            replace_adaptive_pool(child)


def load_unet_class():
    """Dynamically load UNet class from XLAS 08_train_unet.py without modifying XLAS."""
    spec = importlib.util.spec_from_file_location("xlas_unet", str(UNET_SCRIPT))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {UNET_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(XLAS_DIR))
    spec.loader.exec_module(module)
    return module.UNet


def predict_sliding_pytorch(model: torch.nn.Module, image_norm: np.ndarray, patch_size: int = 256) -> tuple[np.ndarray, int]:
    """Exact XLAS baseline sliding window on PyTorch CPU with batch_size=1."""
    _, h, w = image_norm.shape
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    if h < patch_size:
        pad_h = patch_size - h
    if w < patch_size:
        pad_w = patch_size - w

    image_padded = np.pad(image_norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, h_pad, w_pad = image_padded.shape

    full_mask = np.zeros((h_pad, w_pad), dtype=np.float32)
    count = np.zeros((h_pad, w_pad), dtype=np.float32)
    stride = patch_size // 2
    n_patches = 0

    model.eval()
    with torch.no_grad():
        for top in range(0, h_pad - patch_size + 1, stride):
            for left in range(0, w_pad - patch_size + 1, stride):
                patch = image_padded[:, top : top + patch_size, left : left + patch_size]
                patch_t = torch.from_numpy(patch).float().unsqueeze(0)
                logits = model(patch_t)
                probs = torch.sigmoid(logits).squeeze(0).squeeze(0).numpy()
                full_mask[top : top + patch_size, left : left + patch_size] += probs
                count[top : top + patch_size, left : left + patch_size] += 1.0
                n_patches += 1

    full_mask /= np.maximum(count, 1.0)
    return (full_mask[:h, :w] > 0.5).astype(np.uint8), n_patches


def predict_sliding_onnx(session: ort.InferenceSession, image_norm: np.ndarray, patch_size: int = 256, batch_size: int = 8) -> tuple[np.ndarray, int]:
    """Batched ONNX Runtime CPU sliding-window inference."""
    _, h, w = image_norm.shape
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    if h < patch_size:
        pad_h = patch_size - h
    if w < patch_size:
        pad_w = patch_size - w

    image_padded = np.pad(image_norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, h_pad, w_pad = image_padded.shape

    full_mask = np.zeros((h_pad, w_pad), dtype=np.float32)
    count = np.zeros((h_pad, w_pad), dtype=np.float32)
    stride = patch_size // 2

    coords = [
        (top, left)
        for top in range(0, h_pad - patch_size + 1, stride)
        for left in range(0, w_pad - patch_size + 1, stride)
    ]

    input_name = session.get_inputs()[0].name
    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start : start + batch_size]
        batch_arr = np.stack(
            [image_padded[:, t : t + patch_size, l : l + patch_size] for t, l in batch_coords],
            axis=0,
        ).astype(np.float32)
        logits = session.run(None, {input_name: batch_arr})[0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0, :, :], -50.0, 50.0)))
        for idx, (top, left) in enumerate(batch_coords):
            full_mask[top : top + patch_size, left : left + patch_size] += probs[idx]
            count[top : top + patch_size, left : left + patch_size] += 1.0

    full_mask /= np.maximum(count, 1.0)
    return (full_mask[:h, :w] > 0.5).astype(np.uint8), len(coords)


def export_and_benchmark_model(
    name: str,
    orig_model: nn.Module,
    export_model: nn.Module,
    checkpoint_path: Path,
    ck: dict,
    onnx_path: Path,
    image_norm: np.ndarray,
) -> dict:
    """Export PyTorch model to single-file ONNX, verify parity, and benchmark scene."""
    orig_model.eval()
    export_model.eval()

    dummy_input = torch.randn(1, 12, 256, 256, dtype=torch.float32)
    export_kwargs = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    print(f"[{name}] Exporting ONNX to: {onnx_path}")
    torch.onnx.export(export_model, dummy_input, str(onnx_path), **export_kwargs)

    # Guarantee single self-contained ONNX file (no .onnx.data sidecar)
    sidecar = Path(str(onnx_path) + ".data")
    onnx_model = onnx.load(str(onnx_path), load_external_data=True)
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, str(onnx_path), save_as_external_data=False)
    if sidecar.exists():
        sidecar.unlink()
    for extra in onnx_path.parent.glob(f"{onnx_path.name}*.data"):
        extra.unlink()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    parity_results = {}
    max_diff_overall = 0.0
    rng = np.random.default_rng(42)

    for bs in (1, 3, 8):
        test_np = rng.uniform(0.0, 1.0, size=(bs, 12, 256, 256)).astype(np.float32)
        with torch.no_grad():
            pt_out = orig_model(torch.from_numpy(test_np)).numpy()
        ort_out = session.run(None, {input_name: test_np})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
        max_diff_overall = max(max_diff_overall, max_diff)
        parity_results[f"batch_{bs}"] = {
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
        }
        print(f"[{name}] Parity batch={bs}: max_abs_diff={max_diff:.2e}, mean_abs_diff={mean_diff:.2e}")
        if max_diff >= 1e-4:
            raise AssertionError(f"[{name}] Parity check failed for batch={bs}: {max_diff} >= 1e-4")

    # Warmup
    _ = session.run(None, {input_name: np.zeros((1, 12, 256, 256), dtype=np.float32)})
    with torch.no_grad():
        _ = orig_model(torch.zeros((1, 12, 256, 256), dtype=torch.float32))

    t0 = time.perf_counter()
    mask_pt, n_patches = predict_sliding_pytorch(orig_model, image_norm, patch_size=256)
    pt_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    mask_ort, _ = predict_sliding_onnx(session, image_norm, patch_size=256, batch_size=8)
    ort_ms = (time.perf_counter() - t1) * 1000.0

    pixel_agreement = float((mask_pt == mask_ort).mean() * 100.0)
    pt_size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 2)
    onnx_size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    speedup = round(pt_ms / max(ort_ms, 1e-6), 2)

    return {
        "checkpoint_epoch": int(ck.get("epoch", -1)),
        "checkpoint_val_dice": float(ck.get("val_dice", 0.0)),
        "params": int(sum(p.numel() for p in orig_model.parameters())),
        "pytorch_checkpoint_mb": pt_size_mb,
        "onnx_model_mb": onnx_size_mb,
        "self_contained_single_file": not sidecar.exists(),
        "max_abs_diff_overall": max_diff_overall,
        "parity_by_batch": parity_results,
        "sliding_window_patches": n_patches,
        "pytorch_cpu_batch1_ms": round(pt_ms, 1),
        "onnx_cpu_batch8_ms": round(ort_ms, 1),
        "speedup_factor": speedup,
        "mask_pixel_agreement_pct": round(pixel_agreement, 6),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with rasterio.open(BENCHMARK_TIF) as src:
        image_raw = src.read().astype(np.float32)
    image_raw = np.nan_to_num(image_raw, nan=0.0, posinf=0.0, neginf=0.0)
    image_norm = np.clip(image_raw, 0.0, 1.5) / 1.5

    # 1. U-Net
    print(f"Loading U-Net checkpoint: {UNET_CHECKPOINT}")
    UNet = load_unet_class()
    ck_unet = torch.load(UNET_CHECKPOINT, map_location="cpu", weights_only=False)
    unet_model = UNet(in_channels=12, num_classes=1)
    unet_model.load_state_dict(ck_unet["model_state_dict"])
    unet_report = export_and_benchmark_model(
        "U-Net",
        unet_model,
        unet_model,
        UNET_CHECKPOINT,
        ck_unet,
        UNET_ONNX_PATH,
        image_norm,
    )

    # 2. UPerNet (ResNet50) with ExactAdaptiveAvgPool2d replacement for PSP Module
    print(f"Loading UPerNet checkpoint: {UPERNET_CHECKPOINT}")
    ck_uper = torch.load(UPERNET_CHECKPOINT, map_location="cpu", weights_only=False)
    uper_orig = smp.UPerNet(encoder_name="resnet50", encoder_weights=None, in_channels=12, classes=1)
    uper_orig.load_state_dict(ck_uper["model_state_dict"])
    uper_orig.eval()

    uper_export = copy.deepcopy(uper_orig)
    replace_adaptive_pool(uper_export)
    uper_export.eval()

    upernet_report = export_and_benchmark_model(
        "UPerNet",
        uper_orig,
        uper_export,
        UPERNET_CHECKPOINT,
        ck_uper,
        UPERNET_ONNX_PATH,
        image_norm,
    )

    combined = {
        "benchmark_scene": BENCHMARK_TIF.name,
        "scene_shape": list(image_raw.shape),
        "unet": unet_report,
        "upernet": upernet_report,
    }

    BENCHMARK_REPORT_PATH.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(json.dumps(combined, indent=2))
    print(f"Saved combined ONNX benchmark report to {BENCHMARK_REPORT_PATH}")


if __name__ == "__main__":
    main()
