#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-stock}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase0}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
prompt='Explain in one paragraph why overlapping host-to-device transfers with GPU compute can reduce MoE inference latency.'
golden_dir=${out_dir}/stock-golden

mkdir -p "${out_dir}"
test ! -e "${out_dir}/stock-bench.json"
test ! -e "${golden_dir}"

export CUDA_VISIBLE_DEVICES=0

nvidia-smi \
    --query-gpu=timestamp,uuid,pci.bus_id,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader \
    > "${out_dir}/stock-gpu-before.txt"

debug_command=(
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
    --logits-output-dir "${golden_dir}"
)

{
    printf 'CUDA_VISIBLE_DEVICES=0 '
    printf '%q ' "${debug_command[@]}"
    printf '\n'
} > "${out_dir}/stock-golden-command.txt"

{
    time "${debug_command[@]}"
} > "${out_dir}/stock-golden-stdout.txt" \
  2> "${out_dir}/stock-golden-stderr.txt"

find "${golden_dir}" -maxdepth 1 -type f -printf '%f %s bytes\n' \
    | sort > "${out_dir}/stock-golden-artifacts.txt"
find "${golden_dir}" -maxdepth 1 -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum > "${out_dir}/stock-golden-sha256.txt"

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
} > "${out_dir}/stock-bench-command.txt"

{
    time "${bench_command[@]}"
} > "${out_dir}/stock-bench.json" \
  2> "${out_dir}/stock-bench-stderr.txt"

cli_command=(
    "${build_dir}/bin/llama-cli"
    -m "${model}"
    -p "${prompt}"
    -c 2048
    -n 64
    -b 2048
    -ub 512
    -np 1
    -t 16
    -tb 16
    -ctk f16
    -ctv f16
    -ngl all
    -sm none
    -mg 0
    -dev CUDA0
    --fit off
    --mmap
    --no-direct-io
    -fa auto
    --seed 424242
    --temp 0
    --no-conversation
    --single-turn
    --no-display-prompt
    --simple-io
    --color off
    --log-colors off
    --offline
    --perf
    --show-timings
    --warmup
)

{
    printf 'CUDA_VISIBLE_DEVICES=0 '
    printf '%q ' "${cli_command[@]}"
    printf '\n'
} > "${out_dir}/stock-cli-command.txt"

for run in 1 2 3; do
    {
        time "${cli_command[@]}"
    } > "${out_dir}/stock-cli-run${run}-stdout.txt" \
      2> "${out_dir}/stock-cli-run${run}-stderr.txt"
done

nvidia-smi \
    --query-gpu=timestamp,uuid,pci.bus_id,pstate,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader \
    > "${out_dir}/stock-gpu-after.txt"

OUT_DIR="${out_dir}" scripts/moe-v2/phase0-finalize-stock.sh
