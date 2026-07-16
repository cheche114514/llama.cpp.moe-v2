#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase3}
stock_dir=${STOCK_DIR:-docs/benchmarks/moe-v2/phase0}
model_name=llamacpp-Qwen3.6-35B-A3B-UD-Q4_K_M
expected_store_sha=7c4f01d63cc5b8f2b215557488694d9ca509e2f0424b7211a961be02816280a0

sha256sum "${out_dir}/full-resident-golden"/* | sort > "${out_dir}/full-resident-golden-sha256.txt"
sha256sum "${out_dir}/static-slots-golden"/* | sort > "${out_dir}/static-slots-golden-sha256.txt"

{
    for suffix in .bin .txt -prompt.txt -tokens.bin; do
        stock="${stock_dir}/stock-golden/${model_name}${suffix}"
        full="${out_dir}/full-resident-golden/${model_name}${suffix}"
        static="${out_dir}/static-slots-golden/${model_name}${suffix}"
        cmp "${stock}" "${full}"
        cmp "${full}" "${static}"
        printf '%s: Stock == Full-resident == Static-slots\n' "${suffix}"
    done
} > "${out_dir}/golden-comparison.txt"

rg -q 'static MoE slots loaded: layers=40 experts=256 slots_per_layer=256 .* mapping=identity' \
    "${out_dir}/static-slots-golden-stderr.txt"
printf 'true\n' > "${out_dir}/static-slots-gate.txt"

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

test "$(cut -d' ' -f1 docs/benchmarks/moe-v2/phase2/store-sha256.txt)" = "${expected_store_sha}"

sha256sum \
    "${out_dir}/full-resident-golden/${model_name}.bin" \
    "${out_dir}/static-slots-golden/${model_name}.bin" \
    "${out_dir}/patched-off-bench.json" \
    > "${out_dir}/raw-results-sha256.txt"
