# syntax=docker/dockerfile:1
# SoloOps runtime image: CPU-only, models mounted at /app/models (never baked in).
ARG PY_IMAGE=python:3.12-slim-bookworm

FROM ${PY_IMAGE} AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
# Portable x86-64 build: AVX2/FMA/F16C, no -march=native, so the image runs on any AVX2 CPU.
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF -DGGML_BLAS=OFF" \
    PIP_NO_CACHE_DIR=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --upgrade pip==25.3 \
    && pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY docker/requirements-m0.txt /tmp/req.txt
RUN pip install -r /tmp/req.txt && pip freeze > /opt/venv/freeze.txt
# Experiment M additions (separate layer: keeps the 20-min llama.cpp compile cached)
RUN pip install pytest==9.2.0 matplotlib==3.11.2 pandas==3.1.1 && pip freeze > /opt/venv/freeze.txt

FROM ${PY_IMAGE} AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 soloops
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/app/src:/app
WORKDIR /app
USER soloops
CMD ["python", "-c", "import llama_cpp, sentence_transformers; print('ok')"]
