#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase1}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase1}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
prompt='Explain in one paragraph why overlapping host-to-device transfers with GPU compute can reduce MoE inference latency.'

mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

nvidia-smi \
    --query-gpu=timestamp,uuid,pci.bus_id,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader \
    > "${out_dir}/gpu-before.txt"

common_debug=(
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
)

patched_off_dir="${out_dir}/patched-off-golden"
telemetry_dir="${out_dir}/telemetry-on-golden"

patched_off_command=("${build_dir}/bin/llama-debug" "${common_debug[@]}" --logits-output-dir "${patched_off_dir}")
{
    printf 'CUDA_VISIBLE_DEVICES=0 '
    printf '%q ' "${patched_off_command[@]}"
    printf '\n'
} > "${out_dir}/patched-off-golden-command.txt"
{
    time "${patched_off_command[@]}"
} > "${out_dir}/patched-off-golden-stdout.txt" 2> "${out_dir}/patched-off-golden-stderr.txt"

telemetry_command=(
    "${build_dir}/bin/llama-debug"
    "${common_debug[@]}"
    --logits-output-dir "${telemetry_dir}"
    --moe-activation-trace "${out_dir}/prefill-trace.json"
)
{
    printf 'CUDA_VISIBLE_DEVICES=0 '
    printf '%q ' "${telemetry_command[@]}"
    printf '\n'
} > "${out_dir}/telemetry-golden-command.txt"
{
    time "${telemetry_command[@]}"
} > "${out_dir}/telemetry-golden-stdout.txt" 2> "${out_dir}/telemetry-golden-stderr.txt"

phase_trace_command=(
    "${build_dir}/bin/llama-completion"
    -m "${model}"
    -p "${prompt}"
    -c 2048
    -n 8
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
    --seed 424242
    --temp 0
    --no-conversation
    --no-display-prompt
    --moe-activation-trace "${out_dir}/prefill-decode-trace.json"
)
{
    printf 'CUDA_VISIBLE_DEVICES=0 '
    printf '%q ' "${phase_trace_command[@]}"
    printf '\n'
} > "${out_dir}/prefill-decode-trace-command.txt"
{
    time "${phase_trace_command[@]}"
} > "${out_dir}/prefill-decode-trace-stdout.txt" 2> "${out_dir}/prefill-decode-trace-stderr.txt"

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
{
    printf 'CUDA_VISIBLE_DEVICES=0 '
    printf '%q ' "${bench_command[@]}"
    printf '\n'
} > "${out_dir}/patched-off-bench-command.txt"
{
    time "${bench_command[@]}"
} > "${out_dir}/patched-off-bench.json" 2> "${out_dir}/patched-off-bench-stderr.txt"

nvidia-smi \
    --query-gpu=timestamp,uuid,pci.bus_id,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader \
    > "${out_dir}/gpu-after.txt"
