#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 lru-demand|eamc-only|eamc-prefetch" >&2
    exit 2
fi

mode=$1
case "${mode}" in
    lru-demand)   mode_stem=lru-demand ;;
    eamc-only)    mode_stem=eamc-only ;;
    eamc-prefetch) mode_stem=eamc-prefetch ;;
    *) echo "invalid mode: ${mode}" >&2; exit 2 ;;
esac

build_dir=${BUILD_DIR:-build-phase9-gate}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
store=${STORE:-build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2}
corpus=${CORPUS:-tests/moe-benchmark-corpus-v1.jsonl}
result_root=${RESULT_ROOT:-bench-results}
slots=${SLOTS:-48}
history_per_category=${HISTORY_PER_CATEGORY:-8}
measure_per_category=${MEASURE_PER_CATEGORY:-4}
prompt_tokens=${PROMPT_TOKENS:-1024}
decode_tokens=${DECODE_TOKENS:-256}
n_ctx=${N_CTX:-2048}
n_batch=${N_BATCH:-2048}
n_ubatch=${N_UBATCH:-1024}
memory_mode=${MEMORY_MODE:-device}
if [[ "${memory_mode}" != "device" && "${memory_mode}" != "umem" ]]; then
    echo "MEMORY_MODE must be device or umem" >&2
    exit 2
fi
request_limit=$((8 * (history_per_category + measure_per_category)))
shared_cache_slots=$((slots > 128 ? 256 : 2 * slots))
stamp=$(date -u -d '+8 hours' '+%Y%m%dT%H%M%S+0800')
out_dir="${result_root}/${stamp}-${mode_stem}-${memory_mode}-s${slots}-c${shared_cache_slots}-ecap64-k4-pl4-pq64-h${history_per_category}m${measure_per_category}-pp${prompt_tokens}-tg${decode_tokens}-ctx${n_ctx}-b${n_batch}-ub${n_ubatch}-r1"
run_dir="${out_dir}/run-1"
mkdir -p "${run_dir}"

sha256sum "${model}" > "${out_dir}/model-sha256.txt"
sha256sum "${store}" > "${out_dir}/store-sha256.txt"
sha256sum "${corpus}" > "${out_dir}/corpus-sha256.txt"
sha256sum "${build_dir}/bin/test-moe-benchmark-runtime" > "${out_dir}/runner-binary-sha256.txt"
sha256sum tests/test-moe-benchmark-runtime.cpp scripts/moe-v2/run-reduced-moe-benchmark.sh \
    scripts/moe-v2/summarize-reduced-moe-benchmark.py > "${out_dir}/harness-source-sha256.txt"
git rev-parse HEAD > "${out_dir}/commit.txt"
git status --porcelain=v1 > "${out_dir}/source-status-before.txt"
git diff --binary > "${out_dir}/source-diff.patch"
printf '%s\n' "${memory_mode}" > "${out_dir}/memory-mode.txt"
nvidia-smi --query-gpu=timestamp,uuid,name,memory.total,memory.used,memory.free \
    --format=csv,noheader,nounits > "${out_dir}/gpu-before.txt"

command=("${build_dir}/bin/test-moe-benchmark-runtime"
    "${model}" "${store}" "${corpus}" "${mode}" "${run_dir}/result.json"
    --slots "${slots}" --eamc-capacity 64 --neighbors 4 --prefetch-layers 4 --prefetch-queue 64
    --prompt-tokens "${prompt_tokens}" --decode-tokens "${decode_tokens}"
    --ctx "${n_ctx}" --batch "${n_batch}" --ubatch "${n_ubatch}"
    --history-per-category "${history_per_category}"
    --measure-per-category "${measure_per_category}"
    --request-limit "${request_limit}" --threads 16 --seed 42)
if [[ "${memory_mode}" == "umem" ]]; then
    export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1
    printf 'GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 ' > "${run_dir}/command.txt"
else
    unset GGML_CUDA_ENABLE_UNIFIED_MEMORY || true
    : > "${run_dir}/command.txt"
fi
printf 'CUDA_VISIBLE_DEVICES=0 ' >> "${run_dir}/command.txt"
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
cleanup_monitor() {
    kill "${process_monitor}" "${global_monitor}" 2>/dev/null || true
    wait "${process_monitor}" "${global_monitor}" 2>/dev/null || true
}
trap cleanup_monitor EXIT INT TERM
TIMEFORMAT=$'wall_seconds=%R\nuser_seconds=%U\nsystem_seconds=%S'
{ time CUDA_VISIBLE_DEVICES=0 "${command[@]}"; } \
    > "${run_dir}/stdout.log" 2> "${run_dir}/stderr.log"
cleanup_monitor
trap - EXIT INT TERM

python3 scripts/moe-v2/summarize-reduced-moe-benchmark.py "${out_dir}"
sha256sum "${run_dir}/result.json" "${run_dir}/result.json.requests.jsonl" \
    "${run_dir}/gpu-process.csv" "${run_dir}/gpu-global.csv" > "${out_dir}/raw-results-sha256.txt"
nvidia-smi --query-gpu=timestamp,uuid,name,memory.total,memory.used,memory.free \
    --format=csv,noheader,nounits > "${out_dir}/gpu-after.txt"
printf '%s\n' "${out_dir}"
