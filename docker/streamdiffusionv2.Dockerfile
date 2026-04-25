# syntax=docker/dockerfile:1.6

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

ARG SDV2_REPO=https://github.com/chenfengxu714/StreamDiffusionV2.git
ARG SDV2_REF=d88883e3df36782521cd9120a9f187a1cfd72537

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    MODELS_ROOT=/models \
    HOST=0.0.0.0 \
    PORT=7860 \
    GPU_IDS=0 \
    MODEL_TYPE=T2V-1.3B \
    STEP=2 \
    USE_TAEHV=1 \
    MAX_QUEUE_SIZE=1 \
    TIMEOUT=0

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        ffmpeg \
        git \
        gnupg \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://deb.nodesource.com/setup_18.x | bash - \
    && apt-get update \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt

RUN git clone "${SDV2_REPO}" /opt/StreamDiffusionV2 \
    && cd /opt/StreamDiffusionV2 \
    && git checkout "${SDV2_REF}"

WORKDIR /opt/StreamDiffusionV2

RUN python -m pip install --upgrade pip \
    && python -m pip install . \
    && python -m pip install huggingface_hub hf-xet

RUN cd demo/frontend \
    && npm ci \
    && npm run build

COPY docker/streamdiffusionv2.entrypoint.sh /usr/local/bin/streamdiffusionv2-entrypoint
COPY scripts/download_streamdiffusionv2_models.py /usr/local/bin/
COPY deploy/vastai/onstart_streamdiffusionv2.sh /usr/local/bin/vastai-streamdiffusionv2-onstart

RUN chmod +x \
    /usr/local/bin/streamdiffusionv2-entrypoint \
    /usr/local/bin/vastai-streamdiffusionv2-onstart

EXPOSE 7860

ENTRYPOINT ["streamdiffusionv2-entrypoint"]
CMD ["demo"]
