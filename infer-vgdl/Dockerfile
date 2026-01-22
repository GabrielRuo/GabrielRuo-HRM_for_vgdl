FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev git openssh-client ca-certificates tini build-essential && \
    ln -s /usr/bin/python3 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip to avoid resolver bugs
RUN pip install --upgrade pip

# Install Python dependencies (vLLM will pull pytorch and CUDA libs)
COPY requirements-docker.txt /app/
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY entrypoint-llm.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
