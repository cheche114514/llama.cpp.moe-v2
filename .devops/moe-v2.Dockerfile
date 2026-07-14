FROM llama-cpp-offload:dev-cuda12.8

ARG DEBIAN_FRONTEND=noninteractive

USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bc \
        git-lfs \
        jq \
        numactl \
        pciutils \
        ripgrep \
    && git lfs install --system --skip-repo \
    && rm -rf /var/lib/apt/lists/*

USER dev
