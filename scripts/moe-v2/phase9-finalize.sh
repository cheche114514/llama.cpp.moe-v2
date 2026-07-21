#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase9}
name=llamacpp-Qwen3.6-35B-A3B-UD-Q4_K_M

test "$(cut -d' ' -f1 "${out_dir}/model-sha256.txt")" = "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61"
test "$(cut -d' ' -f1 "${out_dir}/store-sha256.txt")" = "7c4f01d63cc5b8f2b215557488694d9ca509e2f0424b7211a961be02816280a0"

for mode in patched-off lru-demand eamc-prefill; do
    sha256sum "${out_dir}/${mode}-golden"/* | sort > "${out_dir}/${mode}-golden-sha256.txt"
    cmp "${out_dir}/patched-off-golden/${name}-prompt.txt" "${out_dir}/${mode}-golden/${name}-prompt.txt"
    cmp "${out_dir}/patched-off-golden/${name}-tokens.bin" "${out_dir}/${mode}-golden/${name}-tokens.bin"
done
cmp "${out_dir}/lru-demand-golden/${name}.bin" "${out_dir}/eamc-prefill-golden/${name}.bin"
cmp "${out_dir}/eamc-only-logits.bin" "${out_dir}/prefetch-logits.bin"
for mode in eamc-only prefetch; do
    first=$(rg -o 'first_tokens=[0-9,]+' "${out_dir}/${mode}-stdout.txt" | cut -d= -f2)
    second=$(rg -o 'second_tokens=[0-9,]+' "${out_dir}/${mode}-stdout.txt" | cut -d= -f2)
    test "${first}" = "${second}"
done
test "$(rg -o 'second_tokens=[0-9,]+' "${out_dir}/eamc-only-stdout.txt" | cut -d= -f2)" = \
    "$(rg -o 'second_tokens=[0-9,]+' "${out_dir}/prefetch-stdout.txt" | cut -d= -f2)"

for mode in lru-demand eamc-prefill; do
    perl -e '
        use strict; use warnings;
        my ($a_path, $b_path, $out_path) = @ARGV;
        open my $a, "<:raw", $a_path or die $!; open my $b, "<:raw", $b_path or die $!;
        local $/; my $xa = <$a>; my $xb = <$b>; die "size mismatch\n" unless length($xa) == length($xb);
        my @a = unpack("f*", $xa); my @b = unpack("f*", $xb); my ($max, $sum, $sq) = (0, 0, 0);
        for (my $i = 0; $i < @a; ++$i) { my $d = abs($a[$i] - $b[$i]); $max = $d if $d > $max; $sum += $d; $sq += $d*$d; }
        my $mean = $sum/@a; my $rmse = sqrt($sq/@a);
        open my $out, ">", $out_path or die $!;
        printf $out "n=%d max_abs=%.9g mean_abs=%.9g rmse=%.9g thresholds=max_abs<=0.5,mean_abs<=0.1,rmse<=0.12\n", scalar(@a), $max, $mean, $rmse;
        exit(($max <= 0.5 && $mean <= 0.1 && $rmse <= 0.12) ? 0 : 1);
    ' "${out_dir}/patched-off-golden/${name}.bin" "${out_dir}/${mode}-golden/${name}.bin" \
        "${out_dir}/${mode}-golden-numeric.txt"
done

parse_metrics() {
    perl -MJSON::PP -ne '
        while (/([A-Za-z_][A-Za-z0-9_]*)=([0-9]+)/g) { $m{$1} = 0 + $2; }
        END { print JSON::PP->new->canonical->encode(\%m); }
    ' "$1"
}
parse_metrics "${out_dir}/eamc-only-stdout.txt" > "${out_dir}/eamc-only-metrics.json"
parse_metrics "${out_dir}/prefetch-stdout.txt" > "${out_dir}/prefetch-metrics.json"
parse_metrics <(rg '~llama_model: demand MoE metrics:' "${out_dir}/eamc-only-stderr.txt" | tail -1) \
    > "${out_dir}/eamc-only-demand-metrics.json"
parse_metrics <(rg '~llama_model: demand MoE metrics:' "${out_dir}/prefetch-stderr.txt" | tail -1) \
    > "${out_dir}/prefetch-demand-metrics.json"

for mode in eamc-only prefetch; do
    tpot=$(rg -o 'second_tpot_us=[0-9,]+' "${out_dir}/${mode}-stdout.txt" | cut -d= -f2)
    jq -n --arg values "${tpot}" '$values | split(",") | map(select(length > 0) | tonumber) | sort |
        {samples:length,p50_us:.[((length*0.50|ceil)-1)],p95_us:.[((length*0.95|ceil)-1)],mean_us:(add/length)}' \
        > "${out_dir}/${mode}-tpot.json"
done

jq -n \
    --slurpfile e_metrics "${out_dir}/eamc-only-metrics.json" \
    --slurpfile p_metrics "${out_dir}/prefetch-metrics.json" \
    --slurpfile e_tpot "${out_dir}/eamc-only-tpot.json" \
    --slurpfile p_tpot "${out_dir}/prefetch-tpot.json" \
    --slurpfile e_demand "${out_dir}/eamc-only-demand-metrics.json" \
    --slurpfile p_demand "${out_dir}/prefetch-demand-metrics.json" \
    '{eamc_only:{ttft_us:$e_metrics[0].second_ttft_us,tpot:$e_tpot[0]},
      eamc_prefetch:{ttft_us:$p_metrics[0].second_ttft_us,tpot:$p_tpot[0]},
      demand_stall_us:{eamc_only:$e_demand[0].demand_stall_us,eamc_prefetch:$p_demand[0].demand_stall_us},
      delta_percent:{ttft:(100*($p_metrics[0].second_ttft_us/$e_metrics[0].second_ttft_us-1)),
                     tpot_p50:(100*($p_tpot[0].p50_us/$e_tpot[0].p50_us-1)),
                     tpot_p95:(100*($p_tpot[0].p95_us/$e_tpot[0].p95_us-1)),
                     tpot_mean:(100*($p_tpot[0].mean_us/$e_tpot[0].mean_us-1)),
                     demand_stall:(100*($p_demand[0].demand_stall_us/$e_demand[0].demand_stall_us-1))}}' \
    > "${out_dir}/phase9-performance.json"

jq -s '.[0] as $e | .[1] as $p |
    {eamc_only:$e,prefetch:$p,
     prediction:{precision:($p.prefetch_prediction_true_positives/$p.prefetch_prediction_candidates),
                 recall:($p.prefetch_prediction_true_positives/$p.prefetch_demand_experts),
                 coverage:($p.prefetch_prediction_true_positives/$p.prefetch_demand_experts)},
     transfer:{precision:($p.prefetch_hits/$p.prefetch_submitted),
               useful_ratio:($p.prefetch_useful_bytes/$p.prefetch_h2d_bytes),
               submission_coverage:($p.prefetch_submitted/$p.prefetch_prediction_candidates),
               useful_coverage:($p.prefetch_hits/$p.prefetch_demand_experts),
               late_rate:($p.prefetch_late/$p.prefetch_tasks)}}' \
    "${out_dir}/eamc-only-metrics.json" "${out_dir}/prefetch-metrics.json" > "${out_dir}/phase9-prefetch-results.json"

jq -e '.prefetch.prefetch_tasks > 0 and .prefetch.prefetch_submitted > 0 and
    .prefetch.prefetch_completed == .prefetch.prefetch_submitted and .prefetch.prefetch_hits > 0 and
    .prefetch.prefetch_h2d_bytes > 0 and
    (.prefetch.prefetch_useful_bytes + .prefetch.prefetch_wasted_bytes == .prefetch.prefetch_h2d_bytes) and
    .prefetch.sidecar_writes == 0 and .eamc_only.prefetch_tasks == 0' \
    "${out_dir}/phase9-prefetch-results.json" > "${out_dir}/prefetch-gate.txt"

prefill_metrics=$(rg 'decode EAMC metrics:' "${out_dir}/eamc-prefill-golden-runtime.log" | tail -1)
empty_metrics=$(rg 'decode EAMC metrics:' "${out_dir}/empty-corpus-runtime.log" | tail -1)
for metrics in "${prefill_metrics}" "${empty_metrics}"; do
    for expected in 'prefetch_tasks=0' 'prefetch_enqueued=0' 'prefetch_submitted=0' 'prefetch_h2d_bytes=0' 'sidecar_writes=0'; do
        grep -q "${expected}" <<< "${metrics}"
    done
done
for expected in 'observations=0' 'queries=0' 'appends=0'; do
    grep -q "${expected}" <<< "${prefill_metrics}"
done

jq -s 'flatten' "${out_dir}/patched-off-bench.json" > "${out_dir}/patched-off-results.json"
stock_pp=$(jq -r '[.[] | select(.mode == "stock" and .runtime_cache_state == "warm" and .n_prompt == 512)][0].avg_ts' docs/benchmarks/moe-v2/phase7/phase7-results.json)
stock_tg=$(jq -r '[.[] | select(.mode == "stock" and .runtime_cache_state == "warm" and .n_gen == 128)][0].avg_ts' docs/benchmarks/moe-v2/phase7/phase7-results.json)
patched_pp=$(jq -r '[.[] | select(.n_prompt == 512)][0].avg_ts' "${out_dir}/patched-off-results.json")
patched_tg=$(jq -r '[.[] | select(.n_gen == 128)][0].avg_ts' "${out_dir}/patched-off-results.json")
jq -n --argjson stock_pp "${stock_pp}" --argjson stock_tg "${stock_tg}" \
    --argjson patched_pp "${patched_pp}" --argjson patched_tg "${patched_tg}" \
    '{stock_reference:{pp512:$stock_pp,tg128:$stock_tg},patched_off:{pp512:$patched_pp,tg128:$patched_tg},delta_percent:{pp512:(100*($patched_pp/$stock_pp-1)),tg128:(100*($patched_tg/$stock_tg-1))},gate:{pp512:(($patched_pp>=0.98*$stock_pp) and ($patched_pp<=1.02*$stock_pp)),tg128:(($patched_tg>=0.98*$stock_tg) and ($patched_tg<=1.02*$stock_tg))}}' \
    > "${out_dir}/performance-comparison.json"
jq -e '.gate.pp512 and .gate.tg128' "${out_dir}/performance-comparison.json" > "${out_dir}/performance-gate.txt"

printf 'prefill isolation, empty-corpus suppression, populated-corpus H2D, task accounting, and logits gates PASS\n' > "${out_dir}/phase9-gate.txt"
sha256sum "${out_dir}"/*.json "${out_dir}"/*-logits.bin > "${out_dir}/raw-results-sha256.txt"
