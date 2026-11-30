"""End-to-end local verification for Phase 1 Wildfire Serverless Platform.

Verifies:
1. Lightweight runtime has NO PyTorch installed.
2. Both U-Net and UPerNet ONNX models exist as single self-contained files.
3. Inference across all 4 valid Sentinel-2 samples (model_mode='all': V3, U-Net, UPerNet)
   exports real PNGs & JSONs to frontend/demo_cache/ and matches expected XLAS burned areas.
4. Invalid 3-band GeoTIFF raises ValidationError with 12-band message.
5. api_handler.handler & worker_handler.handler pass unit tests with mocked boto3.
"""

from __future__ import annotations

import json
import shutil
import sys
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = PROJECT_ROOT / "backend" / "worker"
API_DIR = PROJECT_ROOT / "backend" / "api"
SAMPLE_DIR = PROJECT_ROOT / "sample_data"
DEMO_CACHE_DIR = PROJECT_ROOT / "frontend" / "demo_cache"
UNET_MODEL_PATH = WORKER_DIR / "models" / "unet_sentinel2.onnx"
UPERNET_MODEL_PATH = WORKER_DIR / "models" / "upernet_sentinel2.onnx"
BENCHMARK_PATH = WORKER_DIR / "models" / "benchmark_report.json"

sys.path.insert(0, str(WORKER_DIR))
sys.path.insert(0, str(API_DIR))


def assert_no_torch() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[PASS] PyTorch is NOT installed in lightweight .venv")
        return
    raise AssertionError("PyTorch should NOT be installed in the lightweight worker .venv")


def test_real_samples_and_populate_demo_cache() -> None:
    from inference_core import ValidationError, analyze_scene, create_ort_session

    for mpath in (UNET_MODEL_PATH, UPERNET_MODEL_PATH):
        assert mpath.exists(), f"Missing ONNX model at {mpath}"
        sidecar = Path(str(mpath) + ".data")
        assert not sidecar.exists(), f"Unexpected external data sidecar found: {sidecar}"

    manifest_path = SAMPLE_DIR / "manifest.json"
    assert manifest_path.exists(), f"Missing sample manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    ort_sessions = {
        "unet": create_ort_session(UNET_MODEL_PATH),
        "upernet": create_ort_session(UPERNET_MODEL_PATH),
    }
    DEMO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if BENCHMARK_PATH.exists():
        shutil.copy2(BENCHMARK_PATH, DEMO_CACHE_DIR / "benchmark_report.json")

    results_by_id = {}
    for sample in manifest["samples"]:
        tif_path = SAMPLE_DIR / sample["filename"]
        assert tif_path.exists(), f"Missing sample file: {tif_path}"

        if sample.get("is_error_test"):
            try:
                analyze_scene(tif_path, filename=sample["filename"], ort_sessions=ort_sessions)
            except ValidationError as exc:
                assert "12 bands" in str(exc), f"Unexpected validation message: {exc}"
                print(f"[PASS] Rejected invalid 3-band GeoTIFF: {exc}")
                continue
            raise AssertionError("Expected ValidationError on invalid_3band_corrupted.tif")

        res = analyze_scene(
            tif_path,
            filename=sample["filename"],
            ort_sessions=ort_sessions,
            model_mode="all",
            alert_threshold_ha=10.0,
        )
        report = res["report"]
        artifacts = res["artifacts"]

        bounds = report["metadata"].get("bounds_wgs84")
        assert isinstance(bounds, list) and len(bounds) == 4, f"Missing bounds_wgs84 on {sample['id']}"
        assert bounds[0] < bounds[2] and bounds[1] < bounds[3], f"Invalid bounds_wgs84: {bounds}"

        scene_cache = DEMO_CACHE_DIR / sample["id"]
        scene_cache.mkdir(parents=True, exist_ok=True)
        (scene_cache / "rgb.png").write_bytes(artifacts["rgb_png"])
        (scene_cache / "mask_unet.png").write_bytes(artifacts["mask_unet_png"])
        (scene_cache / "mask_upernet.png").write_bytes(artifacts["mask_upernet_png"])
        (scene_cache / "mask_v3.png").write_bytes(artifacts["mask_v3_png"])
        (scene_cache / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        unet_ha = report["models"]["unet"]["area_ha"]
        uper_ha = report["models"]["upernet"]["area_ha"]
        v3_ha = report["models"]["v3"]["area_ha"]
        results_by_id[sample["id"]] = report
        print(
            f"[PASS] {sample['id']}: U-Net={unet_ha:.2f} ha, UPerNet={uper_ha:.2f} ha, "
            f"V3={v3_ha:.2f} ha, alert={report['alert_triggered']}, time={report['total_processing_ms']} ms"
        )

    # Verify expected XLAS scientific parity across all 3 models
    r239 = results_by_id["EMSR239_AOI01_01"]
    assert 1050.0 <= r239["models"]["unet"]["area_ha"] <= 1350.0
    assert 1050.0 <= r239["models"]["upernet"]["area_ha"] <= 1350.0
    assert r239["alert_triggered"] is True

    r214 = results_by_id["EMSR214_AOI06_04"]
    assert r214["models"]["unet"]["area_ha"] < 10.0
    assert r214["models"]["upernet"]["area_ha"] < 5.0
    assert r214["models"]["v3"]["area_ha"] > 250.0
    assert r214["alert_triggered"] is False

    (DEMO_CACHE_DIR / "index.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[PASS] Populated frontend/demo_cache/ with V3, U-Net, and UPerNet PNG overlays and reports")


def test_api_handler_mocked() -> None:
    import api_handler

    fake_s3 = MagicMock()
    fake_s3.generate_presigned_url.return_value = "https://mock-s3.amazonaws.com/presigned"

    fake_table = MagicMock()
    fake_table.get_item.return_value = {
        "Item": {
            "job_id": "job-123",
            "status": "COMPLETED",
            "burned_area_ha": Decimal("1187.15"),
            "rgb_key": "results/job-123/rgb.png",
            "mask_unet_key": "results/job-123/mask_unet.png",
            "mask_upernet_key": "results/job-123/mask_upernet.png",
            "mask_v3_key": "results/job-123/mask_v3.png",
            "report_key": "results/job-123/report.json",
        }
    }
    fake_table.scan.return_value = {"Items": [{"job_id": "job-123", "status": "COMPLETED", "created_at": "2026-11-30T00:00:00Z"}]}

    fake_ddb = MagicMock()
    fake_ddb.Table.return_value = fake_table
    fake_sqs = MagicMock()

    def _boto_client(name, *args, **kwargs):
        return {"s3": fake_s3, "sqs": fake_sqs}[name]

    with (
        patch.object(api_handler, "DATA_BUCKET", "mock-bucket"),
        patch.object(api_handler, "SQS_QUEUE_URL", "https://sqs.ap-southeast-1.amazonaws.com/123/q"),
        patch("api_handler.boto3.client", side_effect=_boto_client),
        patch("api_handler.boto3.resource", return_value=fake_ddb),
    ):
        r1 = api_handler.handler({"requestContext": {"http": {"method": "GET"}}, "rawPath": "/samples"}, None)
        assert r1["statusCode"] == 200
        assert r1["headers"]["Access-Control-Allow-Origin"] == "*"
        samples = json.loads(r1["body"])["samples"]
        assert len(samples) == 5
        assert len(samples[0]["bounds_wgs84"]) == 4

        r2 = api_handler.handler(
            {
                "requestContext": {"http": {"method": "POST"}},
                "rawPath": "/upload-url",
                "body": json.dumps({"filename": "scene.tif", "model_mode": "all"}),
            },
            None,
        )
        assert r2["statusCode"] == 200
        b2 = json.loads(r2["body"])
        assert b2["upload_url"].startswith("https://")
        assert b2["s3_key"].endswith("/scene.tif")

        r3 = api_handler.handler(
            {
                "requestContext": {"http": {"method": "POST"}},
                "rawPath": "/analyze-sample",
                "body": json.dumps({"sample_id": "EMSR239_AOI01_01", "model_mode": "upernet"}),
            },
            None,
        )
        assert r3["statusCode"] == 200
        assert json.loads(r3["body"])["status"] == "QUEUED"
        assert fake_sqs.send_message.called

        r4 = api_handler.handler({"requestContext": {"http": {"method": "GET"}}, "rawPath": "/jobs/job-123"}, None)
        assert r4["statusCode"] == 200
        b4 = json.loads(r4["body"])
        assert b4["burned_area_ha"] == 1187.15
        assert "rgb_url" in b4 and "mask_unet_url" in b4 and "mask_upernet_url" in b4 and "mask_v3_url" in b4

    print("[PASS] api_handler unit tests (all, upernet, bounds_wgs84, mask_upernet_url presigning)")


def test_worker_handler_mocked() -> None:
    import worker_handler
    from inference_core import ValidationError

    sample_tif = SAMPLE_DIR / "EMSR290_AOI03_01_S2L2A.tif"
    invalid_tif = SAMPLE_DIR / "invalid_3band_corrupted.tif"

    fake_s3 = MagicMock()
    fake_sns = MagicMock()
    fake_cw = MagicMock()
    fake_table = MagicMock()
    fake_table.get_item.return_value = {"Item": {"job_id": "test-job-1", "created_at": "2026-11-30T00:00:00Z", "model_mode": "all"}}
    fake_ddb = MagicMock()
    fake_ddb.Table.return_value = fake_table

    def _download_valid(bucket, key, dest):
        shutil.copy2(sample_tif, dest)

    def _download_invalid(bucket, key, dest):
        shutil.copy2(invalid_tif, dest)

    def _boto_client(name, *args, **kwargs):
        return {"s3": fake_s3, "sns": fake_sns, "cloudwatch": fake_cw}[name]

    converted = worker_handler.to_dynamodb_safe({"a": 1.23456789, "b": True, "nested": [{"x": 9.5}]})
    assert isinstance(converted["a"], Decimal)
    assert converted["b"] is True
    assert isinstance(converted["nested"][0]["x"], Decimal)

    with (
        patch.object(worker_handler, "DATA_BUCKET", "mock-bucket"),
        patch.object(worker_handler, "SNS_ALERT_TOPIC_ARN", "arn:aws:sns:ap-southeast-1:123:wildfire-alert-topic"),
        patch("worker_handler.boto3.client", side_effect=_boto_client),
        patch("worker_handler.boto3.resource", return_value=fake_ddb),
    ):
        # 1. Sample trigger SQS event (model_mode="all")
        fake_s3.download_file.side_effect = _download_valid
        sample_event = {
            "Records": [
                {
                    "attributes": {"ApproximateReceiveCount": "1"},
                    "body": json.dumps(
                        {
                            "source": "sample_trigger",
                            "job_id": "test-job-1",
                            "bucket": "mock-bucket",
                            "key": "samples/EMSR290_AOI03_01_S2L2A.tif",
                            "model_mode": "all",
                        }
                    ),
                }
            ]
        }
        res1 = worker_handler.handler(sample_event, None)
        assert res1["status"] == "ok"
        assert fake_sns.publish.call_count == 1
        assert fake_cw.put_metric_data.call_count == 1
        assert fake_table.put_item.call_count == 1
        put_item = fake_table.put_item.call_args.kwargs["Item"]
        assert "mask_upernet_key" in put_item
        assert set(put_item["report"]["models"].keys()) == {"v3", "unet", "upernet"}

        # 2. Single-model UPerNet mode
        fake_sns.reset_mock()
        uper_event = {
            "Records": [
                {
                    "attributes": {"ApproximateReceiveCount": "1"},
                    "body": json.dumps(
                        {
                            "source": "sample_trigger",
                            "job_id": "test-job-uper",
                            "bucket": "mock-bucket",
                            "key": "samples/EMSR290_AOI03_01_S2L2A.tif",
                            "model_mode": "upernet",
                        }
                    ),
                }
            ]
        }
        res2 = worker_handler.handler(uper_event, None)
        assert res2["status"] == "ok"
        assert fake_sns.publish.call_count == 1
        put_item_uper = fake_table.put_item.call_args.kwargs["Item"]
        assert put_item_uper["primary_model"] == "upernet"

        # 3. Failure propagation on invalid 3-band GeoTIFF
        fake_s3.download_file.side_effect = _download_invalid
        bad_event = {
            "Records": [
                {
                    "attributes": {"ApproximateReceiveCount": "1"},
                    "body": json.dumps(
                        {
                            "source": "sample_trigger",
                            "job_id": "bad-job-99",
                            "bucket": "mock-bucket",
                            "key": "samples/invalid_3band_corrupted.tif",
                            "model_mode": "all",
                        }
                    ),
                }
            ]
        }
        raised = False
        try:
            worker_handler.handler(bad_event, None)
        except ValidationError:
            raised = True
        assert raised, "worker_handler must re-raise ValidationError for SQS DLQ routing"

    print("[PASS] worker_handler unit tests (all, upernet, mask_upernet_key, SNS alert, CW metrics, DLQ)")


def main() -> None:
    assert_no_torch()
    test_real_samples_and_populate_demo_cache()
    test_api_handler_mocked()
    test_worker_handler_mocked()
    print("\nALL PHASE 1 UPGRADED SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
