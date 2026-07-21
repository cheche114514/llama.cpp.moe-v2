#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase8}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase8}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
store=${STORE:-build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2}
slots=${SLOTS_PER_LAYER:-48}
prompt='Explain in one paragraph why overlapping host-to-device transfers with GPU compute can reduce MoE inference latency.'
mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

common=("${build_dir}/bin/llama-debug" -m "${model}" -p "${prompt}" -c 2048 -b 2048 -ub 512
    -t 16 -tb 16 -ngl all -sm none -mg 0 -dev CUDA0 --fit off --mmap --no-direct-io
    -fa auto --offline --save-logits -lv 4)

run_golden() {
    local mode=$1
    shift
    local golden_dir="${out_dir}/${mode}-golden"
    local command=("${common[@]}" --log-file "${out_dir}/${mode}-golden-runtime.log"
        --logits-output-dir "${golden_dir}" "$@")
    rm -rf "${golden_dir}"
    printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/${mode}-golden-command.txt"
    printf '%q ' "${command[@]}" >> "${out_dir}/${mode}-golden-command.txt"
    printf '\n' >> "${out_dir}/${mode}-golden-command.txt"
    { time "${command[@]}"; } > "${out_dir}/${mode}-golden-stdout.txt" 2> "${out_dir}/${mode}-golden-stderr.txt"
}

run_golden patched-off
run_golden lru-demand --moe-demand-slots "${store}" --moe-slots-per-layer "${slots}"
run_golden eamc-prefill --moe-demand-slots "${store}" --moe-slots-per-layer "${slots}" --moe-eamc-eviction
