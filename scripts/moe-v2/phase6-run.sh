#!/usr/bin/env bash

set -euo pipefail
build_dir=${BUILD_DIR:-build-phase6}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase6}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
store=${STORE:-build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2}
slots=${SLOTS_PER_LAYER:-48}
prompt='Explain in one paragraph why overlapping host-to-device transfers with GPU compute can reduce MoE inference latency.'
mkdir -p "${out_dir}"
rm -rf "${out_dir}/patched-off-golden" "${out_dir}/demand-overlap-golden"
export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=timestamp,uuid,pci.bus_id,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader > "${out_dir}/gpu-before.txt"

common=("${build_dir}/bin/llama-debug" -m "${model}" -p "${prompt}" -c 2048 -b 2048 -ub 512
    -t 16 -tb 16 -ngl all -sm none -mg 0 -dev CUDA0 --fit off --mmap --no-direct-io
    -fa auto --offline --save-logits -lv 4)
patched=("${common[@]}" --log-file "${out_dir}/patched-off-runtime.log" --logits-output-dir "${out_dir}/patched-off-golden")
printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/patched-off-golden-command.txt"; printf '%q ' "${patched[@]}" >> "${out_dir}/patched-off-golden-command.txt"; printf '\n' >> "${out_dir}/patched-off-golden-command.txt"
{ time "${patched[@]}"; } > "${out_dir}/patched-off-golden-stdout.txt" 2> "${out_dir}/patched-off-golden-stderr.txt"

demand=("${common[@]}" --log-file "${out_dir}/demand-overlap-runtime.log"
    --moe-demand-slots "${store}" --moe-slots-per-layer "${slots}"
    --logits-output-dir "${out_dir}/demand-overlap-golden")
printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/demand-overlap-golden-command.txt"; printf '%q ' "${demand[@]}" >> "${out_dir}/demand-overlap-golden-command.txt"; printf '\n' >> "${out_dir}/demand-overlap-golden-command.txt"
{ time "${demand[@]}"; } > "${out_dir}/demand-overlap-golden-stdout.txt" 2> "${out_dir}/demand-overlap-golden-stderr.txt"

bench=("${build_dir}/bin/llama-bench" -m "${model}" -p 512 -n 128 -b 2048 -ub 512
    -ctk f16 -ctv f16 -t 16 -ngl -1 -ncmoe 0 -sm none -mg 0 -dev CUDA0 -nkvo 0
    -fa auto -mmp 1 -dio 0 -nopo 0 --no-host 0 -r 3 --delay 1 --offline -o json)
printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/patched-off-bench-command.txt"; printf '%q ' "${bench[@]}" >> "${out_dir}/patched-off-bench-command.txt"; printf '\n' >> "${out_dir}/patched-off-bench-command.txt"
{ time "${bench[@]}"; } > "${out_dir}/patched-off-bench.json" 2> "${out_dir}/patched-off-bench-stderr.txt"

nvidia-smi --query-gpu=timestamp,uuid,pci.bus_id,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader > "${out_dir}/gpu-after.txt"
