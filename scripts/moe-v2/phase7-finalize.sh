#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase7}
name=llamacpp-Qwen3.6-35B-A3B-UD-Q4_K_M

test "$(cut -d' ' -f1 "${out_dir}/model-sha256.txt")" = "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61"
test "$(cut -d' ' -f1 "${out_dir}/store-sha256.txt")" = "7c4f01d63cc5b8f2b215557488694d9ca509e2f0424b7211a961be02816280a0"

for mode in patched-off full-resident-v2 lru-demand; do
    sha256sum "${out_dir}/${mode}-golden"/* | sort > "${out_dir}/${mode}-golden-sha256.txt"
    cmp "${out_dir}/patched-off-golden/${name}-prompt.txt" "${out_dir}/${mode}-golden/${name}-prompt.txt"
    cmp "${out_dir}/patched-off-golden/${name}-tokens.bin" "${out_dir}/${mode}-golden/${name}-tokens.bin"
done

for mode in full-resident-v2 lru-demand; do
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
printf 'prompt=tokens-exact; Full-resident-v2 and LRU-demand numeric thresholds PASS\n' > "${out_dir}/golden-gate.txt"

for mode in stock patched-off full-resident-v2 lru-demand; do
    for state in cold warm; do
        file="${out_dir}/${mode}-${state}.json"
        test -s "${file}"
        jq -e 'length == 2 and all(.[]; .n_batch == 2048 and .n_ubatch == 512 and .effective_n_ubatch == 512 and (.samples_ts | length) == (if .runtime_cache_state == "cold" then 1 else 5 end))' "${file}" >/dev/null
        jq -e 'all(.[]; .os_page_cache_state == "uncontrolled-shared-host")' "${file}" >/dev/null
    done
done

stock_pp=$(jq -r '[.[] | select(.mode == "stock" and .runtime_cache_state == "warm" and .n_prompt == 512)][0].avg_ts' "${out_dir}/phase7-results.json")
stock_tg=$(jq -r '[.[] | select(.mode == "stock" and .runtime_cache_state == "warm" and .n_gen == 128)][0].avg_ts' "${out_dir}/phase7-results.json")
patched_pp=$(jq -r '[.[] | select(.mode == "patched-off" and .runtime_cache_state == "warm" and .n_prompt == 512)][0].avg_ts' "${out_dir}/phase7-results.json")
patched_tg=$(jq -r '[.[] | select(.mode == "patched-off" and .runtime_cache_state == "warm" and .n_gen == 128)][0].avg_ts' "${out_dir}/phase7-results.json")
resident_pp=$(jq -r '[.[] | select(.mode == "full-resident-v2" and .runtime_cache_state == "warm" and .n_prompt == 512)][0].avg_ts' "${out_dir}/phase7-results.json")
resident_tg=$(jq -r '[.[] | select(.mode == "full-resident-v2" and .runtime_cache_state == "warm" and .n_gen == 128)][0].avg_ts' "${out_dir}/phase7-results.json")
jq -n --argjson stock_pp "${stock_pp}" --argjson stock_tg "${stock_tg}" \
    --argjson patched_pp "${patched_pp}" --argjson patched_tg "${patched_tg}" \
    --argjson resident_pp "${resident_pp}" --argjson resident_tg "${resident_tg}" \
    '{stock:{pp512:$stock_pp,tg128:$stock_tg},patched_off:{pp512:$patched_pp,tg128:$patched_tg},full_resident_v2:{pp512:$resident_pp,tg128:$resident_tg},delta_percent:{patched_off:{pp512:(100 * ($patched_pp / $stock_pp - 1)),tg128:(100 * ($patched_tg / $stock_tg - 1))},full_resident_v2:{pp512:(100 * ($resident_pp / $stock_pp - 1)),tg128:(100 * ($resident_tg / $stock_tg - 1))}},gate:{patched_off:{pp512:(($patched_pp >= (0.98 * $stock_pp)) and ($patched_pp <= (1.02 * $stock_pp))),tg128:(($patched_tg >= (0.98 * $stock_tg)) and ($patched_tg <= (1.02 * $stock_tg)))},full_resident_v2:{pp512:($resident_pp >= (0.97 * $stock_pp)),tg128:($resident_tg >= (0.97 * $stock_tg))}}}' \
    > "${out_dir}/performance-comparison.json"
jq -e '.gate.patched_off.pp512 and .gate.patched_off.tg128 and .gate.full_resident_v2.pp512 and .gate.full_resident_v2.tg128' \
    "${out_dir}/performance-comparison.json" > "${out_dir}/performance-gate.txt"

awk -F '\t' '
    NR == 1 { next }
    $1 == "lru-demand" {
        if ($17 != "PASS") exit 1
        if ($4 != $5 || $4 != ($6 + $7) || $9 != $10 || $12 > $9 || $8 > $7 || $13 != $3 || $14 != $3 || $15 != $16) exit 1
        if ($7 == 0 || $11 < 0) exit 1
        seen++
    }
    END { exit seen == 2 ? 0 : 1 }
' "${out_dir}/phase7-metrics.tsv"

printf 'cold/warm runtime labels PASS; OS page-cache label=uncontrolled-shared-host\n' > "${out_dir}/cache-state-gate.txt"
printf 'LRU metric conservation PASS; Patched-off <=2%% from Stock; Full-resident-v2 >=97%% of Stock\n' > "${out_dir}/lru-gate.txt"
sha256sum "${out_dir}"/*.json "${out_dir}"/*.tsv > "${out_dir}/raw-results-sha256.txt"
