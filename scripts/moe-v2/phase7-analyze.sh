#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase7}
mkdir -p "${out_dir}"

json_files=("${out_dir}"/{stock,patched-off,full-resident-v2,lru-demand}-{cold,warm}.json)
jq -s 'flatten' "${json_files[@]}" > "${out_dir}/all-benchmark-runs.json"

jq '[.[] |
    (.samples_ts // []) as $s |
    (.n_prompt) as $n_prompt |
    (if $n_prompt > 0 then ($s | map(1000 * $n_prompt / .) | sort) else [] end) as $ttft |
    (if .n_gen > 0 then ($s | map(1000 / .) | sort) else [] end) as $tpot |
    {
      mode, runtime_cache_state, os_page_cache_state, n_prompt, n_gen,
      n_batch, n_ubatch, effective_n_ubatch, sample_count: ($s | length),
      samples_ts: $s,
      avg_ts,
      prefill_tok_s: (if .n_prompt > 0 then .avg_ts else null end),
      ttft_ms_p50: (if ($ttft | length) > 0 then $ttft[((($ttft | length) - 1) * 0.50 | floor)] else null end),
      ttft_ms_p95: (if ($ttft | length) > 0 then $ttft[((($ttft | length) - 1) * 0.95 | ceil)] else null end),
      tpot_ms_p50: (if ($tpot | length) > 0 then $tpot[((($tpot | length) - 1) * 0.50 | floor)] else null end),
      tpot_ms_p95: (if ($tpot | length) > 0 then $tpot[((($tpot | length) - 1) * 0.95 | ceil)] else null end)
    }
  ]' "${out_dir}/all-benchmark-runs.json" > "${out_dir}/phase7-results.json"

printf 'mode\truntime_cache_state\tboundaries\trequired_experts\twave_active_experts\thits\tmisses\tevictions\th2d_bytes\tmiss_h2d_bytes\tdemand_stall_us\tlookahead_h2d_bytes\ttransfer_waits\tcompute_tickets\tcompute_done_waits\tbank_reuses\tconservation\n' > "${out_dir}/phase7-metrics.tsv"
for mode in stock patched-off full-resident-v2 lru-demand; do
    for runtime_cache in cold warm; do
        stderr="${out_dir}/${mode}-${runtime_cache}-stderr.txt"
        line=$(rg 'demand MoE metrics:' "${stderr}" | tail -1 || true)
        value() { sed -n "s/.* $1=\([0-9][0-9]*\).*/\1/p" <<< "${line}"; }
        if [[ -z "${line}" ]]; then
            printf '%s\t%s\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\tN/A\n' \
                "${mode}" "${runtime_cache}" >> "${out_dir}/phase7-metrics.tsv"
        else
            conservation=$(rg -o 'metric conservation: (PASS|FAIL)' "${stderr}" | tail -1 | awk '{ print $NF }')
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "${mode}" "${runtime_cache}" "$(value wave_boundaries)" "$(value required_experts)" \
                "$(value wave_active_experts)" "$(value hits)" "$(value misses)" "$(value evictions)" \
                "$(value h2d_bytes)" "$(value miss_h2d_bytes)" "$(value demand_stall_us)" \
                "$(value lookahead_h2d_bytes)" "$(value transfer_waits)" "$(value compute_tickets)" \
                "$(value compute_done_waits)" "$(value bank_reuses)" "${conservation}" >> "${out_dir}/phase7-metrics.tsv"
        fi
    done
done
