FROM public.ecr.aws/lambda/python:3.11

# Install OpenMP runtime needed by onnxruntime / OpenCV on Amazon Linux
RUN if command -v dnf >/dev/null 2>&1; then \
        dnf install -y libgomp && dnf clean all; \
    else \
        yum install -y libgomp && yum clean all; \
    fi

# Install lightweight inference dependencies (no PyTorch)
COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Copy inference code and both self-contained ONNX models (U-Net + UPerNet)
COPY inference_core.py worker_handler.py ${LAMBDA_TASK_ROOT}/
COPY models/unet_sentinel2.onnx models/upernet_sentinel2.onnx ${LAMBDA_TASK_ROOT}/models/

CMD ["worker_handler.handler"]
