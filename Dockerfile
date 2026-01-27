# Dockerfile for LLaDA Code Completion API
# 
# Build: docker build -t llada-api .
# Run:   docker run --gpus all -p 8000:8000 llada-api

FROM nvidia/cuda:12.1-runtime-ubuntu22.04

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-venv \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.10 /usr/bin/python

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/

# Create cache directory for HuggingFace models
RUN mkdir -p /root/.cache/huggingface

# Set default environment variables
ENV LLADA_MODEL_NAME=inclusionAI/LLaDA-MoE-7B-A1B-Base \
    LLADA_DEVICE=cuda \
    LLADA_4BIT=true \
    LLADA_HOST=0.0.0.0 \
    LLADA_PORT=8000 \
    LLADA_MAX_CONCURRENT=5

# Expose the API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command: run the server
CMD ["python", "-m", "src.server"]
