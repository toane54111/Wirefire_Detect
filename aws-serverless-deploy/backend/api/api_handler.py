"""AWS Lambda HTTP API v2 handler for Serverless Wildfire Detection Platform.

Uses only Python standard library + boto3 (no third-party pip packages required).
Routes:
  GET  /health
  GET  /samples
  POST /upload-url
  POST /analyze-sample
  GET  /jobs
  GET  /jobs/{job_id}
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

AWS_REGION = os.environ.get("AWS_REGION", "ap-southeast-1")
DATA_BUCKET = os.environ.get("DATA_BUCKET", "")
JOBS_TABLE = os.environ.get("JOBS_TABLE", "WildfireJobs")
SQS_QUEUE_URL = os.environ.get("SQS_QUEUE_URL", "")
CORS_ALLOW_ORIGIN = os.environ.get("CORS_ALLOW_ORIGIN", "*")
MANIFEST_PATH = Path(__file__).parent / "sample_manifest.json"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ttl_epoch(days: int = 7) -> int:
    return int(time.time()) + days * 86400


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return int(obj) if obj % 1 == 0 else float(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _response(status_code: int, body: Any) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json; charset=utf-8",
            "Access-Control-Allow-Origin": CORS_ALLOW_ORIGIN,
            "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type,Authorization",
        },
        "body": json.dumps(body, default=_json_default, ensure_ascii=False),
    }


def _load_manifest() -> list[dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        return []
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return data.get("samples", [])


def _extract_method_and_path(event: dict[str, Any]) -> tuple[str, str]:
    req_ctx = event.get("requestContext", {})
    http_ctx = req_ctx.get("http", {})
    method = (http_ctx.get("method") or event.get("httpMethod") or "GET").upper()
    raw_path = event.get("rawPath") or event.get("path") or "/"
    stage = req_ctx.get("stage")
    if stage and stage != "$default" and raw_path.startswith(f"/{stage}"):
        raw_path = raw_path[len(stage) + 1 :] or "/"
    return method, raw_path


def _parse_json_body(event: dict[str, Any]) -> dict[str, Any]:
    raw_body = event.get("body")
    if not raw_body:
        return {}
    if isinstance(raw_body, dict):
        return raw_body
    return json.loads(raw_body)


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """AWS Lambda HTTP API v2 entrypoint."""
    method, path = _extract_method_and_path(event)

    if method == "OPTIONS":
        return _response(200, {"ok": True})

    if method == "GET" and path == "/health":
        return _response(
            200,
            {
                "status": "healthy",
                "service": "wildfire-api-handler",
                "data_bucket_configured": bool(DATA_BUCKET),
                "jobs_table": JOBS_TABLE,
                "sqs_configured": bool(SQS_QUEUE_URL),
                "timestamp": _utc_now_iso(),
            },
        )

    if method == "GET" and path == "/samples":
        return _response(200, {"samples": _load_manifest()})

    s3_client = boto3.client(
        "s3",
        region_name=AWS_REGION,
        endpoint_url=f"https://s3.{AWS_REGION}.amazonaws.com",
        config=Config(signature_version="s3v4"),
    )
    dynamodb = boto3.resource("dynamodb")
    table = dynamodb.Table(JOBS_TABLE)

    if method == "POST" and path == "/upload-url":
        try:
            body = _parse_json_body(event)
        except json.JSONDecodeError:
            return _response(400, {"error": "Invalid JSON body"})

        filename = Path(str(body.get("filename", "")).strip()).name
        if not (filename.lower().endswith(".tif") or filename.lower().endswith(".tiff")):
            return _response(400, {"error": "Filename must end with .tif or .tiff"})

        model_mode = str(body.get("model_mode", "all")).lower()
        if model_mode not in {"all", "unet", "upernet", "v3", "both"}:
            return _response(400, {"error": "model_mode must be 'all', 'unet', 'upernet', 'v3', or 'both'"})

        job_id = str(uuid.uuid4())
        s3_key = f"uploads/{job_id}/{filename}"
        now_iso = _utc_now_iso()

        table.put_item(
            Item={
                "job_id": job_id,
                "status": "PENDING_UPLOAD",
                "created_at": now_iso,
                "updated_at": now_iso,
                "filename": filename,
                "s3_key": s3_key,
                "model_mode": model_mode,
                "ttl": _ttl_epoch(days=7),
            }
        )

        upload_url = s3_client.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": DATA_BUCKET,
                "Key": s3_key,
                "ContentType": "image/tiff",
            },
            ExpiresIn=300,
        )
        return _response(
            200,
            {
                "job_id": job_id,
                "upload_url": upload_url,
                "s3_key": s3_key,
                "expires_in": 300,
            },
        )

    if method == "POST" and path == "/analyze-sample":
        try:
            body = _parse_json_body(event)
        except json.JSONDecodeError:
            return _response(400, {"error": "Invalid JSON body"})

        sample_id = str(body.get("sample_id", "")).strip()
        samples = {s["id"]: s for s in _load_manifest()}
        if sample_id not in samples:
            return _response(404, {"error": f"Unknown sample_id: {sample_id}"})

        model_mode = str(body.get("model_mode", "all")).lower()
        if model_mode not in {"all", "unet", "upernet", "v3", "both"}:
            return _response(400, {"error": "model_mode must be 'all', 'unet', 'upernet', 'v3', or 'both'"})

        sample = samples[sample_id]
        job_id = str(uuid.uuid4())
        now_iso = _utc_now_iso()

        table.put_item(
            Item={
                "job_id": job_id,
                "status": "QUEUED",
                "created_at": now_iso,
                "updated_at": now_iso,
                "filename": sample["filename"],
                "s3_key": sample["s3_key"],
                "sample_id": sample_id,
                "model_mode": model_mode,
                "ttl": _ttl_epoch(days=7),
            }
        )

        sqs_client = boto3.client("sqs")
        sqs_client.send_message(
            QueueUrl=SQS_QUEUE_URL,
            MessageBody=json.dumps(
                {
                    "source": "sample_trigger",
                    "job_id": job_id,
                    "bucket": DATA_BUCKET,
                    "key": sample["s3_key"],
                    "sample_id": sample_id,
                    "model_mode": model_mode,
                }
            ),
        )
        return _response(200, {"job_id": job_id, "status": "QUEUED"})

    if method == "GET" and path == "/jobs":
        scan_resp = table.scan(
            Limit=50,
            ProjectionExpression="job_id, #st, created_at, updated_at, filename, sample_id, model_mode, burned_area_ha, cluster_count, alert_triggered, inference_ms, error_message",
            ExpressionAttributeNames={"#st": "status"},
        )
        items = scan_resp.get("Items", [])
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return _response(200, {"jobs": items[:20]})

    if method == "GET" and path.startswith("/jobs/"):
        job_id = path.split("/jobs/", 1)[1].strip("/")
        if not job_id:
            return _response(400, {"error": "Missing job_id"})

        resp = table.get_item(Key={"job_id": job_id})
        item = resp.get("Item")
        if not item:
            return _response(404, {"error": f"Job not found: {job_id}"})

        if item.get("status") == "COMPLETED":
            for key_field, url_field in [
                ("rgb_key", "rgb_url"),
                ("mask_unet_key", "mask_unet_url"),
                ("mask_upernet_key", "mask_upernet_url"),
                ("mask_v3_key", "mask_v3_url"),
                ("report_key", "report_url"),
            ]:
                s3_key = item.get(key_field)
                if s3_key and DATA_BUCKET:
                    item[url_field] = s3_client.generate_presigned_url(
                        "get_object",
                        Params={"Bucket": DATA_BUCKET, "Key": s3_key},
                        ExpiresIn=3600,
                    )
        return _response(200, item)

    return _response(404, {"error": f"Route not found: {method} {path}"})
