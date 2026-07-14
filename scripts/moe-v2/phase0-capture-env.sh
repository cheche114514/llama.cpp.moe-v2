#!/usr/bin/env bash

set -euo pipefail

out_dir=${1:-docs/benchmarks/moe-v2/phase0}

: "${PHASE0_CONTAINER_ID:?PHASE0_CONTAINER_ID is required}"
: "${PHASE0_IMAGE_ID:?PHASE0_IMAGE_ID is required}"
: "${PHASE0_IMAGE_LABEL:?PHASE0_IMAGE_LABEL is required}"

mkdir -p "${out_dir}"

{
    date -u +%Y-%m-%dT%H:%M:%SZ
    printf 'container_id=%s\n' "${PHASE0_CONTAINER_ID}"
    printf 'image_id=%s\n' "${PHASE0_IMAGE_ID}"
    printf 'image_label=%s\n' "${PHASE0_IMAGE_LABEL}"
    printf 'container_user='
    id
    printf 'kernel='
    uname -a

    printf 'os_release_begin\n'
    sed -n '1,120p' /etc/os-release
    printf 'os_release_end\n'

    printf 'git_begin\n'
    git remote -v
    git status --short --branch
    git log -1 --format='commit=%H%nauthor_date=%aI%nsubject=%s'
    git rev-parse refs/tags/v2-upstream-baseline-20260714
    printf 'git_end\n'

    printf 'toolchain_begin\n'
    cmake --version
    ninja --version
    ccache --version
    gcc --version
    g++ --version
    nvcc --version
    git --version
    printf 'toolchain_end\n'

    printf 'cpu_begin\n'
    lscpu
    printf 'cpu_end\n'

    printf 'memory_begin\n'
    free -h
    sed -n '1,40p' /proc/meminfo
    printf 'memory_end\n'

    printf 'storage_begin\n'
    df -hT /workspace /models /inputs
    lsblk -o NAME,TYPE,SIZE,FSTYPE,MOUNTPOINTS,MODEL
    printf 'storage_end\n'

    printf 'gpu_begin\n'
    nvidia-smi \
        --query-gpu=index,uuid,pci.bus_id,name,driver_version,pstate,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,power.draw,power.limit,clocks.current.sm,clocks.current.memory \
        --format=csv,noheader
    printf 'gpu_end\n'

    printf 'limits_begin\n'
    ulimit -a
    printf 'limits_end\n'

    printf 'model_files_begin\n'
    stat -c '%n size=%s bytes mtime=%y' \
        /models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
        /models/Qwen3.6-35B-A3B-UD-Q4_K_M.moe.gguf
    printf 'model_files_end\n'
} | tee "${out_dir}/environment.txt"
