# Serverless Wildfire Mapping and Alerts on AWS

This **First Cloud AI Journey (FCAJ)** workshop maps suspected burn scars in 12-band Sentinel-2 L2A images on AWS. Select a sample or upload a GeoTIFF to see the mapped area in hectares. When the primary estimate reaches the configured threshold (10 ha by default), Amazon SNS sends an alert for review. The application analyzes each submitted image and cannot confirm whether a fire is currently burning.

---

## 1. Architecture Overview

- **Frontend UI (`frontend/`)**: Built on open-source **[Tabler v1.7.5](https://github.com/tabler/tabler)** (MIT, 42k+ stars) + **[Leaflet v1.9.4](https://github.com/Leaflet/Leaflet)** (BSD-2-Clause) geographic footprint locator + **Plotly.js v2.35.2** interactive overlay viewer (all vendored locally in `frontend/vendor/` for zero external CDN flakiness on **Amazon S3 + CloudFront OAC**).
- **API & Presigned Uploads**: **Amazon API Gateway (HTTP API)** + **AWS Lambda (`backend/api/api_handler.py`)** generates time-limited **S3 Presigned PUT URLs** so multi-band GeoTIFFs (up to 60+ MB) bypass the 10 MB API Gateway payload limit.
- **Asynchronous AI Worker**: S3 Event Notifications and sample triggers feed **Amazon SQS** (`wildfire-inference-queue` + `wildfire-inference-dlq`), consumed by an **AWS Lambda Container Image (`backend/worker/Dockerfile`)** hosted on **Amazon ECR**.
- **PyTorch-Free Multi-Model ONNX Inference**: Supports all 4 inference modes from the project report and Streamlit app:
  - `all`: Compare **Baseline V3 (NBR + NDWI)**, **U-Net ONNX**, and **UPerNet ResNet50 ONNX** side-by-side
  - `unet`: **U-Net ONNX** (`31.04M` params, Test F1 **90.08%**, Area MAE **217.90 ha** — best overall)
  - `upernet`: **UPerNet ResNet50 ONNX** (`37.31M` params, Test F1 **86.65%**, Recall **93.14%**)
  - `v3`: **Baseline V3** (`NBR < -0.10` + `NDWI > 0.0` water masking, Test F1 **78.95%**)
- **State, Monitoring & Alerting**: Results and top burn clusters stored in **Amazon DynamoDB** (`WildfireJobs`), PNG overlays stored in `s3://<DATA_BUCKET>/results/`, operational telemetry pushed to **Amazon CloudWatch Custom Metrics** (`WildfirePlatform`), and area threshold alerts (≥ 10 ha by default) dispatched via **Amazon SNS**.

---

## 2. Live AWS Deployment & Performance Optimization

- **Live Web App (Amazon CloudFront + Private S3 OAC):** https://de8jw87y3dcyx.cloudfront.net
- **HTTP API Endpoint (`ap-southeast-1`):** https://hzvklrur5j.execute-api.ap-southeast-1.amazonaws.com
- **Deployment Metadata:** See `deployment-outputs-cloudfront.json` (and parallel AWS Amplify deployment in `deployment-outputs.json`).

### Live AWS Lambda (`3008 MB`, x86_64) Speed Optimization (`stride=240`, `ORT_ENABLE_ALL`, `batch_size=4`)

By replacing wasteful multiple-of-256 reflect padding with border-aligned smart-grid sliding windows (`SLIDING_STRIDE=240`), enabling full ONNX Runtime CPU graph optimizations (`ORT_ENABLE_ALL`, `enable_cpu_mem_arena=False`), and batching `4` patches per inference call, end-to-end AWS Lambda latency dropped by **3.1×–3.6×** while keeping FP32 weights intact (**99.50% average mask IoU** vs `stride=128`, `< 0.1%` area delta):

| Scene | Size / Dimensions | Before (`stride=128`) | After (`stride=240`) | Speedup | Peak Lambda RAM | U-Net Burned Area | SNS Alert (`>= 10 ha`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EMSR239_AOI01_01` (Cold / Warm) | `7.2 MB` (`656×647`) | `56.1s` / `35.0s` | **`11.9s` / `11.3s`** | **3.11×–4.70×** | `1,495 MB` / `3,008 MB` | `1,187.90 ha` | Triggered (`True`) |
| `EMSR214_AOI06_04` (Non-Fire, S3 PUT) | `24.1 MB` (`1184×1137`) | `113.5s` | **`31.6s`** | **3.59×** | `1,627 MB` / `3,008 MB` | `7.34 ha` (UPerNet `0.00 ha`) | Suppressed (`False`) |
| Large Custom Scene (`1527×1127`) | `58.4 MB` | `138.7s` | **`44.6s`** | **3.11×** | `1,676 MB` / `3,008 MB` | `13,642.37 ha` (`+0.04%`) | Triggered (`True`) |
| `VN_HoangLien_SaPa_20240306` (Vietnam) | `11.9 MB` (`646×645`) | — | **`~12s`** (local `5.7s`) | — | `~1,500 MB` | `252.60 ha` (UPerNet `214.96 ha`) | Triggered (`True`) |

### ONNX Export & Local Verification

Verified on `EMSR239_AOI01_01_S2L2A.tif` (shape `12 x 656 x 647`):

| Model | PyTorch Checkpoint | Single-File ONNX | Max Logit Abs Diff | Mask Pixel Agreement | PyTorch CPU (`bs=1`) | ONNX CPU (`bs=8`) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **U-Net** (`31.04M`) | 118.50 MB | **118.41 MB** | `2.86e-06` | **100.0%** | 5,863.4 ms | **4,129.6 ms** | **1.42×** |
| **UPerNet RN50** (`37.31M`) | 142.70 MB | **142.35 MB** | `5.25e-06` | **100.0%** | 3,389.0 ms | **2,016.3 ms** | **1.68×** |

### Sample Verification (`scripts/local_smoke_test.py`)

| Sample ID | Ground Truth | U-Net ONNX | UPerNet ONNX | Baseline V3 (NBR+NDWI) | SNS Alert (`>= 10 ha`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `EMSR239_AOI01_01` | 1,158.62 ha | **1,187.90 ha** | **1,148.51 ha** | 1,113.15 ha | Triggered (`True`) |
| `EMSR248_AOI04_01` | 602.78 ha | **619.03 ha** | **587.06 ha** | 682.82 ha | Triggered (`True`) |
| `EMSR290_AOI03_01` | 35.70 ha | **36.77 ha** | **30.61 ha** | 40.61 ha | Triggered (`True`) |
| `EMSR214_AOI06_04` | **0.00 ha** (Non-Fire) | **7.34 ha** | **0.00 ha** | 309.93 ha (False Positive) | Suppressed (`False`) |
| `VN_HoangLien_SaPa_20240306` (Real VN) | Hoàng Liên Sơn, Sa Pa | **252.60 ha** | **214.96 ha** | 105.30 ha | Triggered (`True`) |
| `invalid_3band_corrupted.tif` | Invalid 3-band | Rejected (`ValidationError`) | Rejected (`ValidationError`) | Rejected (`ValidationError`) | Routed to SQS DLQ |

---

## 3. Directory Structure

```text
wildfire-aws-workshop/
├── backend/
│   ├── api/
│   │   ├── api_handler.py          # Lightweight HTTP API Lambda (Python 3.12 stdlib + boto3)
│   │   ├── sample_manifest.json    # Sample scene metadata & WGS84 bounds served by GET /samples
│   │   └── requirements.txt
│   └── worker/
│       ├── Dockerfile              # Lambda Python 3.12 (AL2023) container image (both ONNX models)
│       ├── requirements.txt        # PyTorch-free runtime dependencies
│       ├── inference_core.py       # GeoTIFF 3-layer validation, V3, optimized ONNX U-Net & UPerNet (stride=240)
│       ├── worker_handler.py       # SQS -> S3 -> Inference -> DynamoDB -> SNS -> CloudWatch
│       └── models/
│           ├── unet_sentinel2.onnx
│           ├── upernet_sentinel2.onnx
│           └── benchmark_report.json
├── architecture/                   # Finalized official AWS4 draw.io XML, .drawio, and PNG diagrams
├── frontend/
│   ├── index.html                  # Tabler + Leaflet + Plotly GeoAI Workbench (VI/EN, Light/Dark)
│   ├── styles.css                  # Minimal Tabler/Leaflet layout styles
│   ├── app.js                      # 4-mode inference viewer, Presigned upload, Leaflet footprint map
│   ├── config.js                   # Local Demo Cache enabled by default
│   ├── config.example.js           # Template for live AWS API Gateway URL
│   ├── vendor/                     # Vendored Tabler v1.7.5, Tabler Icons v3.31.0, Leaflet v1.9.4, Plotly v2.35.2
│   └── demo_cache/                 # Real pre-computed V3/U-Net/UPerNet PNG overlays & JSONs
├── iam/                            # Least-privilege IAM policies, S3 CORS/Lifecycle, SQS policy
├── sample_data/                    # 4 CEMS GeoTIFFs + VN Hoang Lien Sa Pa 2024 GeoTIFF + invalid 3-band file
├── deployment-outputs-cloudfront.json  # Live CloudFront OAC deployment outputs & verified E2E tests
└── scripts/
    ├── export_onnx.py              # Export XLAS U-Net & UPerNet -> single-file ONNX + benchmark
    ├── prepare_samples.py          # Copy samples & generate manifest (with bounds_wgs84) + invalid 3-band file
    ├── download_vietnam_wildfire.py # Zero-API-key Sentinel-2 L2A Vietnam wildfire GeoTIFF downloader (AWS Open Data)
    └── local_smoke_test.py         # End-to-end 3-model local verification & unit tests (mocked boto3)
```

---

## 4. Local Preview & Verification Commands

### Preview Interactive Dashboard Locally (Demo Cache Mode)

```powershell
cd D:\Toane\FCAJ\wildfire-aws-workshop
python -m http.server 8080 -d frontend
```

Open `http://localhost:8080` in your browser to inspect all 4 Sentinel-2 scenes with Tabler UI, Leaflet WGS84 footprint map, 3-model interactive Plotly comparison (`V3`, `U-Net`, `UPerNet`), Ground Truth toggle, cluster breakdown tabs, and VI/EN + Light/Dark switches.

### Re-run Local Smoke Tests

```powershell
cd D:\Toane\FCAJ\wildfire-aws-workshop
.\.venv\Scripts\python.exe scripts\local_smoke_test.py
```

---

## 5. Phase 2 Quick Reference: Build & Push Worker Container to Amazon ECR

Start **Docker Desktop** first, then build for `linux/amd64` with `--provenance=false` (required by AWS Lambda Container Image format):

```powershell
$AWS_REGION = "ap-southeast-1"
$AWS_ACCOUNT_ID = (aws sts get-caller-identity --query Account --output text)
$ECR_URI = "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/wildfire-inference-worker"

# 1. Local Docker build test
docker build --platform linux/amd64 --provenance=false -t wildfire-worker:local backend/worker

# 2. Authenticate and push to Amazon ECR
aws ecr create-repository --repository-name wildfire-inference-worker --region $AWS_REGION
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
docker tag wildfire-worker:local "$ECR_URI:latest"
docker push "$ECR_URI:latest"
```

---

## Credits & Open-Source Licenses

- UI Framework: [Tabler](https://github.com/tabler/tabler) (`@tabler/core@1.7.5`, `@tabler/icons-webfont@3.31.0`) — MIT License
- Geographic Map: [Leaflet](https://github.com/Leaflet/Leaflet) (`leaflet@1.9.4`) — BSD-2-Clause License
- Interactive Image Overlays: Plotly.js (`plotly-2.35.2`) — MIT License
