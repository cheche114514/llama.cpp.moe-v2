#!/usr/bin/env bash

set -euo pipefail
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase6}
build_dir=${BUILD_DIR:-build-phase6}
model=${MODEL:-/home/haozhe.lou/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
store=${STORE:-${build_dir}/../build-phase2-data/Qwen3.6-35B-A3B-UD-Q4_K_M.moev2}
prompt_unit='Explain in one paragraph why overlapping host-to-device transfers with GPU compute can reduce MoE inference latency.'
prompt=''
for _ in $(seq 1 24); do
    prompt+="${prompt_unit} "
done
nsys=${NSYS:-/usr/local/cuda-12.4/bin/nsys}
lib_dir=${NSYS_LIB_DIR:-/tmp/llama-moe-v2-nsys-libs}
mkdir -p "${out_dir}" "${lib_dir}"
test -x "${nsys}"
test -r "${model}"; test -r "${store}"

# The container supplies NCCL, while Nsight Systems is installed on the host.
# Copy only the runtime library to a temporary directory; no source artifact is
# added to the repository.
if ! test -r "${lib_dir}/libnccl.so.2.25.1"; then
    sg docker -c "docker cp llama-moe-v2-dev:/usr/lib/x86_64-linux-gnu/libnccl.so.2.25.1 ${lib_dir}/libnccl.so.2.25.1"
fi
ln -sfn libnccl.so.2.25.1 "${lib_dir}/libnccl.so.2"

export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="${PWD}/${build_dir}/bin:${lib_dir}:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
rm -f "${out_dir}/timeline.nsys-rep" "${out_dir}/timeline.sqlite" "${out_dir}/timeline_cuda_gpu_trace.csv"
rm -rf "${out_dir}/timeline-golden"

command=("${PWD}/${build_dir}/bin/llama-debug" -m "${model}" -p "${prompt}"
    -c 2048 -b 2048 -ub 512 -t 16 -tb 16 -ngl all -sm none -mg 0 -dev CUDA0
    --fit off --mmap --no-direct-io -fa auto --offline --save-logits -lv 2
    --moe-demand-slots "${store}" --moe-slots-per-layer 48
    --log-file "${out_dir}/timeline-runtime.log" --logits-output-dir "${out_dir}/timeline-golden")
printf 'CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=%q ' "${LD_LIBRARY_PATH}" > "${out_dir}/timeline-command.txt"
printf '%q ' "${nsys}" profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-memory-usage=true --force-overwrite=true -o "${out_dir}/timeline" "${command[@]}" >> "${out_dir}/timeline-command.txt"; printf '\n' >> "${out_dir}/timeline-command.txt"
{ time "${nsys}" profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-memory-usage=true --force-overwrite=true \
    -o "${out_dir}/timeline" "${command[@]}"; } > "${out_dir}/timeline-profile-output.txt" 2>&1

printf '%q ' "${nsys}" stats --force-export=true --force-overwrite=true --report cuda_gpu_trace --format csv --output "${out_dir}/timeline" "${out_dir}/timeline.nsys-rep" > "${out_dir}/timeline-stats-command.txt"; printf '\n' >> "${out_dir}/timeline-stats-command.txt"
{ time "${nsys}" stats --force-export=true --force-overwrite=true --report cuda_gpu_trace --format csv --output "${out_dir}/timeline" "${out_dir}/timeline.nsys-rep"; } > "${out_dir}/timeline-stats-output.txt" 2>&1
test -r "${out_dir}/timeline_cuda_gpu_trace.csv"
