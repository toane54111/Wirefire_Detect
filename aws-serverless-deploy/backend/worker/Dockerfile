FROM public.ecr.aws/lambda/python:3.12

# Install OpenMP runtime needed by onnxruntime / OpenCV on Amazon Linux 2023
RUN if command -v dnf >/dev/null 2>&1; then \
        dnf install -y libgomp && dnf clean all; \
    elif command -v microdnf >/dev/null 2>&1; then \
        microdnf install -y libgomp && microdnf clean all; \
    else \
        yum install -y libgomp && yum clean all; \
    fi

# Install prebuilt binary inference wheels (no PyTorch, no source builds)
COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir --only-binary=:all: -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Copy inference code and both self-contained ONNX models (U-Net + UPerNet)
COPY inference_core.py worker_handler.py ${LAMBDA_TASK_ROOT}/
COPY models/unet_sentinel2.onnx models/upernet_sentinel2.onnx ${LAMBDA_TASK_ROOT}/models/

# Install expat (libexpat.so.1) required by rasterio/GDAL on minimal AL2023 and verify imports at build time
RUN if command -v dnf >/dev/null 2>&1; then \
        dnf install -y expat && dnf clean all; \
    elif command -v microdnf >/dev/null 2>&1; then \
        microdnf install -y expat && microdnf clean all; \
    else \
        yum install -y expat && yum clean all; \
    fi && \
    python3 -c "import rasterio, cv2, onnxruntime, PIL, worker_handler; print('CONTAINER IMPORTS OK:', list(worker_handler._ORT_SESSIONS.keys()))"

CMD ["worker_handler.handler"]
