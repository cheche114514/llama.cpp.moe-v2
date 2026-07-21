#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase7}
stock_build_dir=${STOCK_BUILD_DIR:-build-stock}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase7}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
store=${STORE:-build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2}
slots=${SLOTS_PER_LAYER:-48}
mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

printf '%s\n' "$(sha256sum "${model}")" > "${out_dir}/model-sha256.txt"
printf '%s\n' "$(sha256sum "${store}")" > "${out_dir}/store-sha256.txt"

common=( -m "${model}" -p 512 -n 128 -b 2048 -ub 512 -ctk f16 -ctv f16
    -t 16 -ngl -1 -ncmoe 0 -sm none -mg 0 -dev CUDA0 -nkvo 0 -fa auto
    -mmp 1 -dio 0 -nopo 0 --no-host 0 --offline -o json )

run_case() {
    local mode=$1
    local runtime_cache=$2
    local binary=$3
    shift 3
    local reps=5
    local warmup=()
    if [[ "${runtime_cache}" == cold ]]; then
        reps=1
        warmup=(--no-warmup)
    fi
    local stem="${mode}-${runtime_cache}"
    local raw="${out_dir}/${stem}-raw.json"
    local output="${out_dir}/${stem}.json"
    local stderr="${out_dir}/${stem}-stderr.txt"
    local mem_before="${out_dir}/${stem}-meminfo-before.txt"
    local mem_after="${out_dir}/${stem}-meminfo-after.txt"
    local gpu_before="${out_dir}/${stem}-gpu-before.txt"
    local gpu_after="${out_dir}/${stem}-gpu-after.txt"
    local command=("${binary}" "${common[@]}" -r "${reps}" "${warmup[@]}" "$@")

    printf '%q ' "${command[@]}" > "${out_dir}/${stem}-command.txt"
    printf '\n' >> "${out_dir}/${stem}-command.txt"
    awk '/^(Cached|MemAvailable|SwapCached):/ { print }' /proc/meminfo > "${mem_before}"
    nvidia-smi --query-gpu=timestamp,uuid,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw \
        --format=csv,noheader > "${gpu_before}"
    { time "${command[@]}"; } > "${raw}" 2> "${stderr}"
    awk '/^(Cached|MemAvailable|SwapCached):/ { print }' /proc/meminfo > "${mem_after}"
    nvidia-smi --query-gpu=timestamp,uuid,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw \
        --format=csv,noheader > "${gpu_after}"

    jq --arg mode "${mode}" --arg runtime_cache "${runtime_cache}" \
        --arg os_cache "uncontrolled-shared-host" \
        'map(. + {mode: $mode, runtime_cache_state: $runtime_cache, os_page_cache_state: $os_cache, effective_n_ubatch: .n_ubatch})' \
        "${raw}" > "${output}"
}

run_only=${PHASE7_RUN_ONLY:-}
if [[ -z "${run_only}" || "${run_only}" == stock ]]; then
    run_case stock cold "${stock_build_dir}/bin/llama-bench"
    run_case stock warm "${stock_build_dir}/bin/llama-bench"
fi
if [[ -z "${run_only}" || "${run_only}" == patched-off ]]; then
    run_case patched-off cold "${build_dir}/bin/llama-bench"
    run_case patched-off warm "${build_dir}/bin/llama-bench"
fi
if [[ -z "${run_only}" || "${run_only}" == full-resident-v2 ]]; then
    run_case full-resident-v2 cold "${build_dir}/bin/llama-bench" --moe-static-slots "${store}"
    run_case full-resident-v2 warm "${build_dir}/bin/llama-bench" --moe-static-slots "${store}"
fi
if [[ -z "${run_only}" || "${run_only}" == lru-demand ]]; then
    run_case lru-demand cold "${build_dir}/bin/llama-bench" -v --moe-demand-slots "${store}" --moe-slots-per-layer "${slots}"
    run_case lru-demand warm "${build_dir}/bin/llama-bench" -v --moe-demand-slots "${store}" --moe-slots-per-layer "${slots}"
fi
