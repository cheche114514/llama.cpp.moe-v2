#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase2}
stock_dir=${STOCK_DIR:-docs/benchmarks/moe-v2/phase0}
model_name=llamacpp-Qwen3.6-35B-A3B-UD-Q4_K_M
expected_model_sha=ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61

sha256sum "${out_dir}/patched-off-golden"/* | sort > "${out_dir}/patched-off-golden-sha256.txt"
{
    for suffix in .bin .txt -prompt.txt -tokens.bin; do
        stock="${stock_dir}/stock-golden/${model_name}${suffix}"
        patched="${out_dir}/patched-off-golden/${model_name}${suffix}"
        cmp "${stock}" "${patched}"
        printf '%s: Stock == Phase2-Patched-off\n' "${suffix}"
    done
} > "${out_dir}/golden-comparison.txt"

for result in repack-output.txt direct-verify-output.txt; do
    rg -q '^architecture=qwen35moe layers=40 experts=256 top_k=8 entries=30720$' "${out_dir}/${result}"
    rg -q '^alignment=4096 data_offset=9834496 file_size=19578359808 host_bytes=19578359808$' "${out_dir}/${result}"
    rg -q "^source_sha256=${expected_model_sha}$" "${out_dir}/${result}"
    rg -q '^entry_types=q4_K:20480,q5_K:9472,q6_K:768$' "${out_dir}/${result}"
    rg -q '^entry_kinds=gate:10240,up:10240,down:10240$' "${out_dir}/${result}"
    rg -q '^source_round_trip_samples=256$' "${out_dir}/${result}"
done
rg -q '^mode=repack$' "${out_dir}/repack-output.txt"
rg -q '^mode=verify$' "${out_dir}/direct-verify-output.txt"
test "$(cut -d' ' -f1 "${out_dir}/model-sha256.txt")" = "${expected_model_sha}"
printf 'true\n' > "${out_dir}/store-gate.txt"

jq -n \
    --slurpfile stock "${stock_dir}/stock-bench.json" \
    --slurpfile patched "${out_dir}/patched-off-bench.json" '
    def test($rows; $prompt): $rows[0] | map(select(.n_prompt == $prompt))[0];
    (test($stock; 512)) as $stock_pp |
    (test($stock; 0)) as $stock_tg |
    (test($patched; 512)) as $patched_pp |
    (test($patched; 0)) as $patched_tg |
    {
        stock: { pp512: $stock_pp, tg128: $stock_tg },
        patched_off: { pp512: $patched_pp, tg128: $patched_tg },
        delta_percent: {
            pp512: (100 * ($patched_pp.avg_ts / $stock_pp.avg_ts - 1)),
            tg128: (100 * ($patched_tg.avg_ts / $stock_tg.avg_ts - 1))
        },
        gate: {
            pp512_within_2_percent: ($patched_pp.avg_ts >= 0.98 * $stock_pp.avg_ts),
            tg128_within_2_percent: ($patched_tg.avg_ts >= 0.98 * $stock_tg.avg_ts)
        }
    }
' > "${out_dir}/performance-comparison.json"

jq -e '.gate.pp512_within_2_percent and .gate.tg128_within_2_percent' \
    "${out_dir}/performance-comparison.json" > "${out_dir}/performance-gate.txt"

sha256sum \
    "${out_dir}/repack-output.txt" \
    "${out_dir}/direct-verify-output.txt" \
    "${out_dir}/patched-off-bench.json" \
    > "${out_dir}/raw-results-sha256.txt"
