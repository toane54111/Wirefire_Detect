"""AWS Lambda SQS Worker for asynchronous Sentinel-2 wildfire inference.

Consumes S3 Upload Events or API sample_trigger SQS messages, runs ONNX U-Net,
ONNX UPerNet (ResNet50), and Baseline V3 via inference_core, uploads visual
overlays to S3, updates DynamoDB job status, emits CloudWatch Custom Metrics,
and dispatches SNS early-warning alerts when burned area exceeds threshold.
"""

from __future__ import annotations

import json
import os
import traceback
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import unquote_plus

import boto3

from inference_core import ValidationError, analyze_scene, create_ort_session

DATA_BUCKET = os.environ.get("DATA_BUCKET", "")
JOBS_TABLE = os.environ.get("JOBS_TABLE", "WildfireJobs")
SNS_ALERT_TOPIC_ARN = os.environ.get("SNS_ALERT_TOPIC_ARN", "")
ALERT_THRESHOLD_HA = float(os.environ.get("ALERT_THRESHOLD_HA", "10.0"))
METRICS_NAMESPACE = os.environ.get("METRICS_NAMESPACE", "WildfirePlatform")

UNET_MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", str(Path(__file__).parent / "models" / "unet_sentinel2.onnx"))
)
UPERNET_MODEL_PATH = Path(
    os.environ.get("UPERNET_MODEL_PATH", str(Path(__file__).parent / "models" / "upernet_sentinel2.onnx"))
)

# Cold-start + lazy ONNX Runtime session cache across warm Lambda invocations
_ORT_SESSIONS: dict[str, Any] = {}
if UNET_MODEL_PATH.exists():
    _ORT_SESSIONS["unet"] = create_ort_session(UNET_MODEL_PATH)


def _get_ort_sessions(model_mode: str) -> dict[str, Any]:
    """Ensure only the ONNX session(s) needed for model_mode are loaded and cached."""
    mode = (model_mode or "all").lower()
    if mode in {"all", "both", "unet"} and "unet" not in _ORT_SESSIONS and UNET_MODEL_PATH.exists():
        _ORT_SESSIONS["unet"] = create_ort_session(UNET_MODEL_PATH)
    if mode in {"all", "upernet"} and "upernet" not in _ORT_SESSIONS and UPERNET_MODEL_PATH.exists():
        _ORT_SESSIONS["upernet"] = create_ort_session(UPERNET_MODEL_PATH)
    return _ORT_SESSIONS


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_dynamodb_safe(obj: Any) -> Any:
    """Recursively convert floats to Decimal for DynamoDB compatibility."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return Decimal(str(round(obj, 6)))
    if isinstance(obj, dict):
        return {str(k): to_dynamodb_safe(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, (list, tuple)):
        return [to_dynamodb_safe(v) for v in obj]
    return obj


def _parse_sqs_message(record: dict[str, Any]) -> dict[str, Any]:
    """Normalize SQS body from either direct sample_trigger or S3 Event Notification."""
    body = json.loads(record["body"])

    if body.get("source") == "sample_trigger":
        s3_key = body["key"]
        return {
            "job_id": body["job_id"],
            "bucket": body.get("bucket") or DATA_BUCKET,
            "key": s3_key,
            "filename": Path(s3_key).name,
            "model_mode": body.get("model_mode", "all"),
            "sample_id": body.get("sample_id"),
        }

    if "Records" in body and body["Records"]:
        s3_info = body["Records"][0]["s3"]
        bucket = s3_info["bucket"]["name"]
        key = unquote_plus(s3_info["object"]["key"])
        parts = Path(key).parts
        job_id = parts[1] if len(parts) >= 3 and parts[0] == "uploads" else Path(key).stem
        return {
            "job_id": job_id,
            "bucket": bucket,
            "key": key,
            "filename": Path(key).name,
            "model_mode": None,
            "sample_id": None,
        }

    raise ValueError(f"Unsupported SQS message format: {list(body.keys())}")


def _emit_cloudwatch_metrics(
    cw_client: Any,
    metrics: list[tuple[str, float, str]],
) -> None:
    """Publish custom operational metrics to Amazon CloudWatch."""
    metric_data = [
        {
            "MetricName": name,
            "Value": float(value),
            "Unit": unit,
        }
        for name, value, unit in metrics
    ]
    cw_client.put_metric_data(Namespace=METRICS_NAMESPACE, MetricData=metric_data)


def _send_sns_alert(sns_client: Any, job_id: str, report: dict[str, Any]) -> None:
    """Send bilingual Wildfire Early Warning email via Amazon SNS."""
    if not SNS_ALERT_TOPIC_ARN:
        return

    meta = report["metadata"]
    area_ha = report["primary_area_ha"]
    area_km2 = report["primary_area_km2"]
    clusters = report["primary_cluster_count"]
    primary_model = report["primary_model"].upper()
    lat = meta.get("center_lat")
    lon = meta.get("center_lon")
    maps_url = meta.get("google_maps_url") or "N/A"
    coord_text = f"{lat}, {lon}" if lat is not None and lon is not None else "Unknown CRS"

    subject = f"[WILDFIRE ALERT] {area_ha:.2f} ha detected - {report['filename']}"[:100]
    message = (
        "============================================================\n"
        "WILDFIRE EARLY WARNING ALERT / CANH BAO CHAY RUNG SOM\n"
        "============================================================\n"
        f"Job ID          : {job_id}\n"
        f"Scene File      : {report['filename']}\n"
        f"Primary Model   : {primary_model} (ONNX Runtime)\n"
        f"Burned Area     : {area_ha:.2f} ha ({area_km2:.4f} km2)\n"
        f"Alert Threshold : {report['alert_threshold_ha']:.2f} ha\n"
        f"Fire Clusters   : {clusters} cluster(s) (>= 1 ha)\n"
        f"Center Coords   : {coord_text}\n"
        f"Satellite Map   : {maps_url}\n"
        f"Processed At    : {_utc_now_iso()}\n"
        "------------------------------------------------------------\n"
        "Automated alert from Serverless Geospatial Wildfire Platform (AWS).\n"
    )
    sns_client.publish(TopicArn=SNS_ALERT_TOPIC_ARN, Subject=subject, Message=message)


def _compact_report_for_dynamodb(report: dict[str, Any]) -> dict[str, Any]:
    """Keep top 50 clusters per model in DynamoDB so item stays well under 400 KB."""
    compact_models = {}
    for model_key, model_data in report["models"].items():
        compact_models[model_key] = {
            **model_data,
            "clusters": model_data["clusters"][:50],
        }
    return {
        **report,
        "models": compact_models,
    }


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """AWS Lambda SQS entrypoint."""
    s3_client = boto3.client("s3")
    dynamodb = boto3.resource("dynamodb")
    table = dynamodb.Table(JOBS_TABLE)
    sns_client = boto3.client("sns")
    cw_client = boto3.client("cloudwatch")

    for record in event.get("Records", []):
        job_info = _parse_sqs_message(record)
        job_id = job_info["job_id"]
        bucket = job_info["bucket"] or DATA_BUCKET
        s3_key = job_info["key"]
        filename = job_info["filename"]
        receive_count = int(record.get("attributes", {}).get("ApproximateReceiveCount", "1"))

        existing_item = {}
        try:
            resp = table.get_item(Key={"job_id": job_id})
            existing_item = resp.get("Item", {})
        except Exception:
            existing_item = {}

        model_mode = job_info["model_mode"] or existing_item.get("model_mode") or "all"
        sample_id = job_info["sample_id"] or existing_item.get("sample_id")
        already_alerted = bool(existing_item.get("alert_sent", False))

        table.update_item(
            Key={"job_id": job_id},
            UpdateExpression="SET #st = :st, updated_at = :ts, s3_key = :k, filename = :fn",
            ExpressionAttributeNames={"#st": "status"},
            ExpressionAttributeValues={
                ":st": "PROCESSING",
                ":ts": _utc_now_iso(),
                ":k": s3_key,
                ":fn": filename,
            },
        )

        tmp_path = Path("/tmp") / f"{job_id}.tif"
        try:
            s3_client.download_file(bucket, s3_key, str(tmp_path))
            sessions = _get_ort_sessions(model_mode)
            result = analyze_scene(
                tmp_path,
                filename=filename,
                ort_sessions=sessions,
                model_mode=model_mode,
                alert_threshold_ha=ALERT_THRESHOLD_HA,
            )
            report = result["report"]
            artifacts = result["artifacts"]

            rgb_key = f"results/{job_id}/rgb.png"
            s3_client.put_object(
                Bucket=bucket,
                Key=rgb_key,
                Body=artifacts["rgb_png"],
                ContentType="image/png",
            )

            mask_unet_key = None
            if "mask_unet_png" in artifacts:
                mask_unet_key = f"results/{job_id}/mask_unet.png"
                s3_client.put_object(
                    Bucket=bucket,
                    Key=mask_unet_key,
                    Body=artifacts["mask_unet_png"],
                    ContentType="image/png",
                )

            mask_upernet_key = None
            if "mask_upernet_png" in artifacts:
                mask_upernet_key = f"results/{job_id}/mask_upernet.png"
                s3_client.put_object(
                    Bucket=bucket,
                    Key=mask_upernet_key,
                    Body=artifacts["mask_upernet_png"],
                    ContentType="image/png",
                )

            mask_v3_key = None
            if "mask_v3_png" in artifacts:
                mask_v3_key = f"results/{job_id}/mask_v3.png"
                s3_client.put_object(
                    Bucket=bucket,
                    Key=mask_v3_key,
                    Body=artifacts["mask_v3_png"],
                    ContentType="image/png",
                )

            report_key = f"results/{job_id}/report.json"
            s3_client.put_object(
                Bucket=bucket,
                Key=report_key,
                Body=json.dumps(report, ensure_ascii=False).encode("utf-8"),
                ContentType="application/json",
            )

            alert_sent = already_alerted
            if report["alert_triggered"] and SNS_ALERT_TOPIC_ARN and not already_alerted:
                _send_sns_alert(sns_client, job_id, report)
                alert_sent = True

            compact_report = _compact_report_for_dynamodb(report)
            item_update = {
                "job_id": job_id,
                "status": "COMPLETED",
                "created_at": existing_item.get("created_at") or _utc_now_iso(),
                "updated_at": _utc_now_iso(),
                "filename": filename,
                "s3_key": s3_key,
                "sample_id": sample_id,
                "model_mode": model_mode,
                "primary_model": report["primary_model"],
                "burned_area_ha": report["primary_area_ha"],
                "cluster_count": report["primary_cluster_count"],
                "alert_triggered": report["alert_triggered"],
                "alert_sent": alert_sent,
                "inference_ms": report["total_processing_ms"],
                "rgb_key": rgb_key,
                "mask_unet_key": mask_unet_key,
                "mask_upernet_key": mask_upernet_key,
                "mask_v3_key": mask_v3_key,
                "report_key": report_key,
                "report": compact_report,
            }
            if existing_item.get("ttl"):
                item_update["ttl"] = existing_item["ttl"]

            table.put_item(Item=to_dynamodb_safe(item_update))

            _emit_cloudwatch_metrics(
                cw_client,
                [
                    ("InferenceLatencyMs", report["total_processing_ms"], "Milliseconds"),
                    ("BurnedAreaHectares", report["primary_area_ha"], "Count"),
                    ("ProcessedJobsCount", 1.0, "Count"),
                ],
            )
        except Exception as exc:
            err_msg = str(exc)
            is_validation_err = isinstance(exc, ValidationError)
            table.update_item(
                Key={"job_id": job_id},
                UpdateExpression="SET #st = :st, updated_at = :ts, error_message = :err, error_type = :et",
                ExpressionAttributeNames={"#st": "status"},
                ExpressionAttributeValues={
                    ":st": "FAILED",
                    ":ts": _utc_now_iso(),
                    ":err": err_msg[:1000],
                    ":et": "ValidationError" if is_validation_err else type(exc).__name__,
                },
            )
            if receive_count == 1:
                try:
                    _emit_cloudwatch_metrics(cw_client, [("InvalidImageCount", 1.0, "Count")])
                except Exception:
                    pass
            print(f"[ERROR] Job {job_id} failed: {err_msg}\n{traceback.format_exc()}")
            raise
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    return {"status": "ok", "processed": len(event.get("Records", []))}
