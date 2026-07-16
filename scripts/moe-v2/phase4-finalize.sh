#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase4}
stock_dir=${STOCK_DIR:-docs/benchmarks/moe-v2/phase0}
model_name=llamacpp-Qwen3.6-35B-A3B-UD-Q4_K_M
expected_store_sha=7c4f01d63cc5b8f2b215557488694d9ca509e2f0424b7211a961be02816280a0

sha256sum "${out_dir}/patched-off-golden"/* | sort > "${out_dir}/patched-off-golden-sha256.txt"
sha256sum "${out_dir}/demand-lru-golden"/* | sort > "${out_dir}/demand-lru-golden-sha256.txt"

{
    for suffix in .bin .txt -prompt.txt -tokens.bin; do
        stock="${stock_dir}/stock-golden/${model_name}${suffix}"
        patched="${out_dir}/patched-off-golden/${model_name}${suffix}"
        demand="${out_dir}/demand-lru-golden/${model_name}${suffix}"
        cmp "${stock}" "${patched}"
        cmp "${patched}" "${demand}"
        printf '%s: Stock == Patched-off == Demand-LRU\n' "${suffix}"
    done
} > "${out_dir}/golden-comparison.txt"

metrics_line=$(rg 'demand MoE metrics:' "${out_dir}/demand-lru-golden-stderr.txt")
printf '%s\n' "${metrics_line}" > "${out_dir}/demand-metrics.txt"
misses=$(sed -n 's/.* misses=\([0-9][0-9]*\).*/\1/p' <<< "${metrics_line}")
evictions=$(sed -n 's/.* evictions=\([0-9][0-9]*\).*/\1/p' <<< "${metrics_line}")
capacity_failures=$(sed -n 's/.* capacity_failures=\([0-9][0-9]*\).*/\1/p' <<< "${metrics_line}")
stale_tickets=$(sed -n 's/.* stale_tickets=\([0-9][0-9]*\).*/\1/p' <<< "${metrics_line}")
test "${misses}" -gt 0
test "${evictions}" -gt 0
test "${capacity_failures}" -eq 0
test "${stale_tickets}" -eq 0
rg -q 'n_ubatch      = 512' "${out_dir}/demand-lru-golden-stderr.txt"
rg -q 'graph splits = 42' "${out_dir}/demand-lru-golden-stderr.txt"
rg -q 'demand MoE slots loaded: layers=40 experts=256 slots_per_layer=112 ' \
    "${out_dir}/demand-lru-golden-stderr.txt"
rg -q 'graph splits = 2' "${out_dir}/patched-off-golden-stderr.txt"
printf 'misses=%s evictions=%s capacity_failures=%s stale_tickets=%s n_ubatch=512\n' \
    "${misses}" "${evictions}" "${capacity_failures}" "${stale_tickets}" > "${out_dir}/demand-gate.txt"

test "$(cat "${out_dir}/capacity-failure-status.txt")" -ne 0
rg -q 'active MoE experts exceed Phase 4 slot capacity' "${out_dir}/capacity-failure-stderr.txt"
printf 'expected capacity failure observed with slots_per_layer=8\n' > "${out_dir}/capacity-failure-gate.txt"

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
    "${out_dir}/patched-off-golden/${model_name}.bin" \
    "${out_dir}/demand-lru-golden/${model_name}.bin" \
    "${out_dir}/patched-off-bench.json" \
    > "${out_dir}/raw-results-sha256.txt"
