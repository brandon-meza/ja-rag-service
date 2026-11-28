# GPU image (CUDA 12.8, RTX 50-series / sm_120). Hybrid retrieval + Qwen3-4B-Instruct-2507, as evaluated.
# Needs the NVIDIA container toolkit and a CDI spec on the host: podman run --device nvidia.com/gpu=all ...
FROM docker.io/nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1 \
    JARAG_RETRIEVAL=hybrid JARAG_DEVICE=cuda JARAG_INDEX_DIR=/srv/index/current HF_HOME=/srv/hf
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip && rm -rf /var/lib/apt/lists/*
RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 && \
    pip install transformers==5.24.0 sentence-transformers==6.3.0 accelerate==1.16.0 tokenizers==0.23.3 \
      safetensors==0.8.0 huggingface_hub==2.4.0 numpy==2.4.6 rank-bm25==0.2.2 fugashi==1.5.2 unidic-lite==1.0.8 \
      fastapi==0.165.0 uvicorn==0.54.0 pydantic==2.14.4 pydantic-settings==2.16.3 prometheus-client==0.26.0
WORKDIR /srv/app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .
RUN useradd -m -u 10001 app && mkdir -p /srv/hf && chown app /srv/hf
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready').status==200 else 1)"
CMD ["uvicorn", "jarag.app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
