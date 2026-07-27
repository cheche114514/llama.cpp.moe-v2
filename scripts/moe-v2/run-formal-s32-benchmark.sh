#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 lru-demand|eamc-only|eamc-prefetch" >&2
    exit 2
fi

mode=$1
case "${mode}" in
    lru-demand)
        mode_stem=lru
        extra_stem=""
        ;;
    eamc-only)
        mode_stem=eamc-only
        extra_stem=-ecap64-k4
        ;;
    eamc-prefetch)
        mode_stem=eamc-prefetch
        extra_stem=-ecap64-k4-pl4-pq64
        ;;
    *)
        echo "invalid mode: ${mode}" >&2
        exit 2
        ;;
esac

build_dir=${BUILD_DIR:-build-phase9-gate}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
store=${STORE:-build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2}
corpus=${CORPUS:-tests/moe-benchmark-corpus-v1.jsonl}
repetitions=${REPETITIONS:-3}
result_root=${RESULT_ROOT:-bench-results}
stamp=$(date -u -d '+8 hours' '+%Y%m%dT%H%M%S+0800')
out_dir="${result_root}/${stamp}-${mode_stem}-vram10g-s32-ec4666m${extra_stem}-pp1024-tg256-r${repetitions}"
mkdir -p "${out_dir}"

sha256sum "${model}" > "${out_dir}/model-sha256.txt"
sha256sum "${store}" > "${out_dir}/store-sha256.txt"
sha256sum "${corpus}" > "${out_dir}/corpus-sha256.txt"
sha256sum "${build_dir}/bin/test-moe-benchmark-runtime" > "${out_dir}/runner-binary-sha256.txt"
sha256sum tests/test-moe-benchmark-runtime.cpp scripts/moe-v2/run-formal-s32-benchmark.sh \
    scripts/moe-v2/summarize-formal-benchmark.py > "${out_dir}/harness-source-sha256.txt"
git rev-parse HEAD > "${out_dir}/commit.txt"
git status --porcelain=v1 > "${out_dir}/source-status-before.txt"
git diff --binary > "${out_dir}/source-diff.patch"
nvidia-smi --query-gpu=timestamp,uuid,name,memory.total,memory.used,memory.free \
    --format=csv,noheader,nounits > "${out_dir}/gpu-before.txt"

for repetition in $(seq 1 "${repetitions}"); do
    run_dir="${out_dir}/run-${repetition}"
    mkdir -p "${run_dir}"
    command=("${build_dir}/bin/test-moe-benchmark-runtime"
        "${model}" "${store}" "${corpus}" "${mode}" "${run_dir}/result.json"
        --slots 32 --eamc-capacity 64 --neighbors 4 --prefetch-layers 4 --prefetch-queue 64
        --prompt-tokens 1024 --decode-tokens 256 --ctx 2048 --batch 2048 --ubatch 512
        --threads 16 --seed 42)
    printf 'CUDA_VISIBLE_DEVICES=0 ' > "${run_dir}/command.txt"
    printf '%q ' "${command[@]}" >> "${run_dir}/command.txt"
    printf '\n' >> "${run_dir}/command.txt"

    nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_gpu_memory \
        --format=csv,noheader,nounits --loop-ms=250 \
        > "${run_dir}/gpu-process.csv" 2> "${run_dir}/gpu-process-monitor.log" &
    process_monitor=$!
    nvidia-smi --query-gpu=timestamp,memory.total,memory.used,memory.free,utilization.gpu \
        --format=csv,noheader,nounits --loop-ms=250 \
        > "${run_dir}/gpu-global.csv" 2> "${run_dir}/gpu-global-monitor.log" &
    global_monitor=$!
    cleanup_monitors() {
        kill "${process_monitor}" "${global_monitor}" 2>/dev/null || true
        wait "${process_monitor}" "${global_monitor}" 2>/dev/null || true
    }
    trap cleanup_monitors EXIT INT TERM
    TIMEFORMAT=$'wall_seconds=%R\nuser_seconds=%U\nsystem_seconds=%S'
    { time CUDA_VISIBLE_DEVICES=0 "${command[@]}"; } \
        > "${run_dir}/stdout.log" 2> "${run_dir}/stderr.log"
    cleanup_monitors
    trap - EXIT INT TERM
done

python3 scripts/moe-v2/summarize-formal-benchmark.py "${out_dir}"
sha256sum "${out_dir}"/run-*/result.json "${out_dir}"/run-*/result.json.requests.jsonl \
    "${out_dir}"/run-*/gpu-process.csv > "${out_dir}/raw-results-sha256.txt"
nvidia-smi --query-gpu=timestamp,uuid,name,memory.total,memory.used,memory.free \
    --format=csv,noheader,nounits > "${out_dir}/gpu-after.txt"
printf '%s\n' "${out_dir}"
