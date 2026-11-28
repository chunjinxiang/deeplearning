# syntax=docker/dockerfile:1
# CourtVision dashboard image (Hugging Face Space and local Docker).
# Build from the repository root:  docker build -f deploy/docker/Dockerfile -t courtvision-practice .
# tools/prepare_space.py copies this file to the Space root, where Hugging Face builds it as ./Dockerfile.
FROM python:3.13-slim-bookworm AS assets
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends gh ca-certificates && rm -rf /var/lib/apt/lists/*
COPY configs/practice_assets_v1.json configs/
COPY tools/setup_demo_assets.py tools/
RUN --mount=type=bind,source=.,target=/context --mount=type=secret,id=GH_TOKEN \
    archive=/context/outputs/release-assets/courtvision-practice-v1.zip; \
    if [ -f "$archive" ]; then \
        python tools/setup_demo_assets.py --from-zip "$archive"; \
    elif [ -s /run/secrets/GH_TOKEN ]; then \
        GH_TOKEN="$(cat /run/secrets/GH_TOKEN)" python tools/setup_demo_assets.py; \
    else echo 'Place courtvision-practice-v1.zip under outputs/release-assets/ or supply the GH_TOKEN build secret.' >&2; exit 1; fi

FROM python:3.13-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHON_CPU_COUNT=2 PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/courtvision-yolo MPLCONFIGDIR=/tmp/courtvision-mpl
WORKDIR /opt/courtvision
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 1000 demo
COPY requirements/requirements-live-dashboard.txt requirements/requirements-upload.txt requirements/
RUN --mount=type=secret,id=pip_ca \
    if [ -s /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi \
    && python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        'torch==2.14.1+cpu' 'torchvision==0.29.1+cpu' \
    && python -m pip install -r requirements/requirements-upload.txt itsdangerous \
    && python -m pip check
COPY --from=assets /build/live-demo/assets/ live-demo/assets/
COPY --from=assets /build/.cache/models/ .cache/models/
COPY --from=assets /build/outputs/ outputs/
COPY app/ app/
COPY courtvision/ courtvision/
COPY third_party/motionbert/ third_party/motionbert/
COPY live-demo/engine.py live-demo/camera.js live-demo/session.js live-demo/frame-buffer.js live-demo/
COPY configs/pipeline.json configs/
COPY data/pose/ data/pose/
COPY data/independent_test/shot_ground_truth_v2.csv data/independent_test/
COPY requirements/requirements-pose.lock.txt requirements/
COPY deploy/huggingface/practice-review.json.gz deploy/huggingface/
COPY deploy/huggingface/profiles/ deploy/huggingface/profiles/
USER demo
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app.space:create_space", "--factory", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
