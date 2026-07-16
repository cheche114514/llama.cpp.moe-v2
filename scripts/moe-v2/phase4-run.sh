#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase4}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase4}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
store=${STORE:-build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2}
slots=${SLOTS_PER_LAYER:-112}
prompt='Explain in one paragraph why overlapping host-to-device transfers with GPU compute can reduce MoE inference latency.'

mkdir -p "${out_dir}"
rm -rf "${out_dir}/patched-off-golden" "${out_dir}/demand-lru-golden" "${out_dir}/capacity-failure-golden"
export CUDA_VISIBLE_DEVICES=0

nvidia-smi \
    --query-gpu=timestamp,uuid,pci.bus_id,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader > "${out_dir}/gpu-before.txt"

common_debug=(
    "${build_dir}/bin/llama-debug"
    -m "${model}"
    -p "${prompt}"
    -c 2048
    -b 2048
    -ub 512
    -t 16
    -tb 16
    -ngl all
    -sm none
    -mg 0
    -dev CUDA0
    --fit off
    --mmap
    --no-direct-io
    -fa auto
    --offline
    --save-logits
    -lv 4
)

patched_command=("${common_debug[@]}" --logits-output-dir "${out_dir}/patched-off-golden")
printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/patched-off-golden-command.txt"
printf '%q ' "${patched_command[@]}" >> "${out_dir}/patched-off-golden-command.txt"
printf '\n' >> "${out_dir}/patched-off-golden-command.txt"
{ time "${patched_command[@]}"; } > "${out_dir}/patched-off-golden-stdout.txt" 2> "${out_dir}/patched-off-golden-stderr.txt"

demand_command=(
    "${common_debug[@]}"
    --moe-demand-slots "${store}"
    --moe-slots-per-layer "${slots}"
    --logits-output-dir "${out_dir}/demand-lru-golden"
)
printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/demand-lru-golden-command.txt"
printf '%q ' "${demand_command[@]}" >> "${out_dir}/demand-lru-golden-command.txt"
printf '\n' >> "${out_dir}/demand-lru-golden-command.txt"
{ time "${demand_command[@]}"; } > "${out_dir}/demand-lru-golden-stdout.txt" 2> "${out_dir}/demand-lru-golden-stderr.txt"

capacity_command=(
    "${common_debug[@]}"
    --moe-demand-slots "${store}"
    --moe-slots-per-layer 8
    --logits-output-dir "${out_dir}/capacity-failure-golden"
)
printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/capacity-failure-command.txt"
printf '%q ' "${capacity_command[@]}" >> "${out_dir}/capacity-failure-command.txt"
printf '\n' >> "${out_dir}/capacity-failure-command.txt"
set +e
{ time "${capacity_command[@]}"; } > "${out_dir}/capacity-failure-stdout.txt" 2> "${out_dir}/capacity-failure-stderr.txt"
capacity_status=$?
set -e
printf '%d\n' "${capacity_status}" > "${out_dir}/capacity-failure-status.txt"
test "${capacity_status}" -ne 0

bench_command=(
    "${build_dir}/bin/llama-bench"
    -m "${model}"
    -p 512
    -n 128
    -b 2048
    -ub 512
    -ctk f16
    -ctv f16
    -t 16
    -ngl -1
    -ncmoe 0
    -sm none
    -mg 0
    -dev CUDA0
    -nkvo 0
    -fa auto
    -mmp 1
    -dio 0
    -nopo 0
    --no-host 0
    -r 3
    --delay 1
    --offline
    -o json
)
printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/patched-off-bench-command.txt"
printf '%q ' "${bench_command[@]}" >> "${out_dir}/patched-off-bench-command.txt"
printf '\n' >> "${out_dir}/patched-off-bench-command.txt"
{ time "${bench_command[@]}"; } > "${out_dir}/patched-off-bench.json" 2> "${out_dir}/patched-off-bench-stderr.txt"

nvidia-smi \
    --query-gpu=timestamp,uuid,pci.bus_id,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader > "${out_dir}/gpu-after.txt"
