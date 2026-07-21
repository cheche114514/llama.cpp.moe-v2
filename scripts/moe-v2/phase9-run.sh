#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase9}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase9}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
store=${STORE:-build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2}
slots=${SLOTS_PER_LAYER:-48}
mkdir -p "${out_dir}"
export CUDA_VISIBLE_DEVICES=0

sha256sum "${model}" > "${out_dir}/model-sha256.txt"
sha256sum "${store}" > "${out_dir}/store-sha256.txt"

bench=("${build_dir}/bin/llama-bench" -m "${model}" -p 512 -n 128 -b 2048 -ub 512
    -ctk f16 -ctv f16 -t 16 -ngl -1 -ncmoe 0 -sm none -mg 0 -dev CUDA0
    -nkvo 0 -fa auto -mmp 1 -dio 0 -nopo 0 --no-host 0 --offline -o json -r 3)
printf '%q ' "${bench[@]}" > "${out_dir}/patched-off-bench-command.txt"
printf '\n' >> "${out_dir}/patched-off-bench-command.txt"
{ time "${bench[@]}"; } > "${out_dir}/patched-off-bench.json" 2> "${out_dir}/patched-off-bench-stderr.txt"

empty=("${build_dir}/bin/llama-completion" -m "${model}" -p 'Phase nine empty corpus check.'
    -n 2 -c 512 -b 512 -ub 512 -t 16 -tb 16 -ngl all -sm none -mg 0 -dev CUDA0
    --fit off --mmap --no-direct-io -fa auto --offline -lv 3 --seed 42 --temp 0 -no-cnv
    --moe-demand-slots "${store}" --moe-slots-per-layer "${slots}" --moe-eamc-prefetch
    --log-file "${out_dir}/empty-corpus-runtime.log")
printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/empty-corpus-command.txt"
printf '%q ' "${empty[@]}" >> "${out_dir}/empty-corpus-command.txt"
printf '\n' >> "${out_dir}/empty-corpus-command.txt"
{ time "${empty[@]}"; } > "${out_dir}/empty-corpus-stdout.txt" 2> "${out_dir}/empty-corpus-stderr.txt"

for mode in eamc-only prefetch; do
    command=("${build_dir}/bin/test-moe-prefetch-runtime" "${model}" "${store}" "${mode}"
        "${out_dir}/${mode}-logits.bin")
    printf 'CUDA_VISIBLE_DEVICES=0 ' > "${out_dir}/${mode}-command.txt"
    printf '%q ' "${command[@]}" >> "${out_dir}/${mode}-command.txt"
    printf '\n' >> "${out_dir}/${mode}-command.txt"
    { time "${command[@]}"; } > "${out_dir}/${mode}-stdout.txt" 2> "${out_dir}/${mode}-stderr.txt"
done
