# WhisperX: Faster-Whisper 전사 + wav2vec2 강제 정렬 + 구두점 복원 + SRT 재조립
# Ubuntu 24.04 + ffmpeg 6.x. PEP 668 → /opt/venv
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends \
        ffmpeg \
        python3 \
        python3-pip \
        python3-venv \
        git \
        ca-certificates \
        libpython3.12t64 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir "whisperx>=3.1.0" "deepmultilingualpunctuation>=1.0.1"

ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV HF_HUB_DISABLE_SYMLINKS_WARNING=1

COPY srt_rebuild.py bake_models.py docker-entrypoint.sh /opt/pipeline/
RUN sed -i 's/\r$//' /opt/pipeline/docker-entrypoint.sh && \
    chmod +x /opt/pipeline/docker-entrypoint.sh

# 모델 bake-in (빌드 시 CPU, 실행 시 GPU)
RUN python /opt/pipeline/bake_models.py

WORKDIR /data

ENTRYPOINT ["/opt/pipeline/docker-entrypoint.sh"]
