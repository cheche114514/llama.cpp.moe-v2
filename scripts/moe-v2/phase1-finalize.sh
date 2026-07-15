#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase1}
stock_dir=${STOCK_DIR:-docs/benchmarks/moe-v2/phase0}
model_name=llamacpp-Qwen3.6-35B-A3B-UD-Q4_K_M

for variant in patched-off telemetry-on; do
    variant_dir="${out_dir}/${variant}-golden"
    sha256sum "${variant_dir}"/* | sort > "${out_dir}/${variant}-golden-sha256.txt"
done

{
    for suffix in .bin .txt -prompt.txt -tokens.bin; do
        stock="${stock_dir}/stock-golden/${model_name}${suffix}"
        patched="${out_dir}/patched-off-golden/${model_name}${suffix}"
        telemetry="${out_dir}/telemetry-on-golden/${model_name}${suffix}"
        cmp "${stock}" "${patched}"
        cmp "${stock}" "${telemetry}"
        printf '%s: Stock == Patched-off == telemetry-on\n' "${suffix}"
    done
} > "${out_dir}/golden-comparison.txt"

validate_trace() {
    local trace=$1
    jq -e '
        . as $root |
        (["prefill", "decode"] | all(.[];
            . as $phase |
            ($root.phases[$phase].n_invalid_expert_ids == 0) and
            all(range(0; $root.n_layer);
                . as $layer |
                (($root.phases[$phase].counts[$layer] | add) ==
                 ($root.phases[$phase].tokens_per_layer[$layer] * $root.n_expert_used)))))
    ' "${trace}"
}

validate_trace "${out_dir}/prefill-trace.json" > "${out_dir}/prefill-trace-validation.txt"
validate_trace "${out_dir}/prefill-decode-trace.json" > "${out_dir}/prefill-decode-trace-validation.txt"

jq '{
    n_layer,
    n_expert,
    n_expert_used,
    prefill_router_observations: .phases.prefill.n_router_observations,
    prefill_invalid_expert_ids: .phases.prefill.n_invalid_expert_ids,
    prefill_tokens_per_layer: .phases.prefill.tokens_per_layer,
    decode_router_observations: .phases.decode.n_router_observations,
    decode_invalid_expert_ids: .phases.decode.n_invalid_expert_ids,
    decode_tokens_per_layer: .phases.decode.tokens_per_layer
}' "${out_dir}/prefill-decode-trace.json" > "${out_dir}/trace-summary.json"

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
    "${out_dir}/prefill-trace.json" \
    "${out_dir}/prefill-decode-trace.json" \
    "${out_dir}/patched-off-bench.json" \
    > "${out_dir}/raw-results-sha256.txt"
