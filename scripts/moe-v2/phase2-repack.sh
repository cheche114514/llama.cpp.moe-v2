#!/usr/bin/env bash

set -euo pipefail

build_dir=${BUILD_DIR:-build-phase2}
data_dir=${DATA_DIR:-build-phase2-data}
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase2}
model=${MODEL:-/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
store=${STORE:-${data_dir}/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2}

mkdir -p "${data_dir}" "${out_dir}"
rm -f "${store}" "${store}.tmp"

df -h . > "${out_dir}/disk-before.txt"
free -h > "${out_dir}/memory-before.txt"

repack_command=(
    "${build_dir}/bin/llama-moe-repack"
    --model "${model}"
    --output "${store}"
    --alignment 4096
    --verify-samples 256
)
{
    printf '%q ' "${repack_command[@]}"
    printf '\n'
} > "${out_dir}/repack-command.txt"
{
    time "${repack_command[@]}"
} > "${out_dir}/repack-output.txt" 2> "${out_dir}/repack-time.txt"

verify_command=(
    "${build_dir}/bin/llama-moe-repack"
    --model "${model}"
    --verify-store "${store}"
    --verify-samples 256
    --direct-io
)
{
    printf '%q ' "${verify_command[@]}"
    printf '\n'
} > "${out_dir}/direct-verify-command.txt"
{
    time "${verify_command[@]}"
} > "${out_dir}/direct-verify-output.txt" 2> "${out_dir}/direct-verify-time.txt"

stat --printf='path=%n\nsize=%s\nblocks=%b\nblock_size=%B\n' "${store}" > "${out_dir}/store-stat.txt"
du -h "${store}" > "${out_dir}/store-disk-usage.txt"
sha256sum "${store}" > "${out_dir}/store-sha256.txt"
sha256sum "${model}" > "${out_dir}/model-sha256.txt"

df -h . > "${out_dir}/disk-after.txt"
free -h > "${out_dir}/memory-after.txt"
