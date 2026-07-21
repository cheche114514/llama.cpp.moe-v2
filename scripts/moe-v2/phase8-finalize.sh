#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase8}
name=llamacpp-Qwen3.6-35B-A3B-UD-Q4_K_M

test "$(cut -d' ' -f1 "${out_dir}/model-sha256.txt")" = "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61"
test "$(cut -d' ' -f1 "${out_dir}/store-sha256.txt")" = "7c4f01d63cc5b8f2b215557488694d9ca509e2f0424b7211a961be02816280a0"

for mode in patched-off lru-demand eamc-prefill; do
    sha256sum "${out_dir}/${mode}-golden"/* | sort > "${out_dir}/${mode}-golden-sha256.txt"
    cmp "${out_dir}/patched-off-golden/${name}-prompt.txt" "${out_dir}/${mode}-golden/${name}-prompt.txt"
    cmp "${out_dir}/patched-off-golden/${name}-tokens.bin" "${out_dir}/${mode}-golden/${name}-tokens.bin"
done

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
cmp "${out_dir}/lru-demand-golden/${name}.bin" "${out_dir}/eamc-prefill-golden/${name}.bin"

prefill_metrics=$(rg 'decode EAMC metrics:' "${out_dir}/eamc-prefill-golden-runtime.log" | tail -1)
decode_metrics=$(rg 'decode EAMC metrics:' "${out_dir}/decode-lifecycle-runtime.log" | tail -1)
for expected in 'observations=0' 'queries=0' 'appends=0' 'victim_selections=0' 'prefetch_tasks=0' 'sidecar_writes=0'; do
    grep -q "${expected}" <<< "${prefill_metrics}"
done
for expected in 'observations=80' 'queries=80' 'appends=1' 'batch_rejections=0' 'prefetch_tasks=0' 'sidecar_writes=0' 'corpus_size=1'; do
    grep -q "${expected}" <<< "${decode_metrics}"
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

printf 'prefill EAMC isolation PASS; request-level decode EAM PASS; no prefetch/sidecar work PASS\n' > "${out_dir}/eamc-gate.txt"
printf 'EAMC-prefill and LRU logits byte exact; patched-off numeric thresholds PASS\n' > "${out_dir}/golden-gate.txt"
sha256sum "${out_dir}"/*.json > "${out_dir}/raw-results-sha256.txt"
