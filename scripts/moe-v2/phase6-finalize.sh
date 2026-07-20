#!/usr/bin/env bash

set -euo pipefail
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase6}
stock_dir=${STOCK_DIR:-docs/benchmarks/moe-v2/phase0}
name=llamacpp-Qwen3.6-35B-A3B-UD-Q4_K_M

sha256sum "${out_dir}/patched-off-golden"/* | sort > "${out_dir}/patched-off-golden-sha256.txt"
sha256sum "${out_dir}/demand-overlap-golden"/* | sort > "${out_dir}/demand-overlap-golden-sha256.txt"
cmp "${out_dir}/patched-off-golden/${name}-prompt.txt" "${out_dir}/demand-overlap-golden/${name}-prompt.txt"
cmp "${out_dir}/patched-off-golden/${name}-tokens.bin" "${out_dir}/demand-overlap-golden/${name}-tokens.bin"

perl -e '
    use strict; use warnings;
    my ($fa, $fb, $out) = @ARGV;
    open my $a, "<:raw", $fa or die $!; open my $b, "<:raw", $fb or die $!;
    local $/; my $xa = <$a>; my $xb = <$b>; die "size mismatch\n" unless length($xa) == length($xb);
    my @a = unpack("f*", $xa); my @b = unpack("f*", $xb);
    my ($max, $sum, $sq) = (0, 0, 0);
    for (my $i = 0; $i < @a; ++$i) { my $d = abs($a[$i] - $b[$i]); $max = $d if $d > $max; $sum += $d; $sq += $d*$d; }
    my $mean = $sum/@a; my $rmse = sqrt($sq/@a);
    open my $o, ">", $out or die $!;
    printf $o "n=%d max_abs=%.9g mean_abs=%.9g rmse=%.9g thresholds=max_abs<=0.5,mean_abs<=0.1,rmse<=0.12\n", scalar(@a), $max, $mean, $rmse;
    exit(($max <= 0.5 && $mean <= 0.1 && $rmse <= 0.12) ? 0 : 1);
' "${out_dir}/patched-off-golden/${name}.bin" "${out_dir}/demand-overlap-golden/${name}.bin" "${out_dir}/golden-numeric.txt"

patched_top=$(awk -F': ' 'NR == 1 || $2 > max { max = $2; id = $1 } END { print id }' "${out_dir}/patched-off-golden/${name}.txt")
demand_top=$(awk -F': ' 'NR == 1 || $2 > max { max = $2; id = $1 } END { print id }' "${out_dir}/demand-overlap-golden/${name}.txt")
test "${patched_top}" = "${demand_top}"
printf 'prompt=tokens-exact top1=%s numeric=PASS\n' "${patched_top}" > "${out_dir}/golden-gate.txt"

metrics=$(rg 'demand MoE metrics:' "${out_dir}/demand-overlap-runtime.log")
printf '%s\n' "${metrics}" > "${out_dir}/demand-metrics.txt"
metric() { sed -n "s/.* $1=\\([0-9][0-9]*\\).*/\\1/p" <<< "${metrics}"; }
waves=$(metric expert_waves); boundaries=$(metric wave_boundaries); transfer_waits=$(metric transfer_waits)
compute_waits=$(metric compute_done_waits); compute_tickets=$(metric compute_tickets); reuses=$(metric bank_reuses)
pinned=$(metric pinned_staging_bytes); failures=$(metric transfer_failures); aborts=$(metric compute_aborts)
capacity=$(metric capacity_failures); stale=$(metric stale_tickets); max_waves=$(metric max_waves_per_layer)
lookahead=$(metric lookahead_waves); lookahead_bytes=$(metric lookahead_h2d_bytes)
test "${waves}" -gt 0; test "${max_waves}" -gt 1
test "${transfer_waits}" -eq "${boundaries}"; test "${compute_tickets}" -eq "${boundaries}"
test "${compute_waits}" -gt 0; test "${reuses}" -eq "${compute_waits}"; test "${pinned}" -gt 0
test "${lookahead}" -gt 0; test "${lookahead_bytes}" -gt 0
test "${failures}" -eq 0; test "${aborts}" -eq 0; test "${capacity}" -eq 0; test "${stale}" -eq 0
rg -q 'n_ubatch      = 512' "${out_dir}/demand-overlap-runtime.log"
ratio=$(sed -n 's/^overlap_ratio=//p' "${out_dir}/timeline-overlap.txt")
awk -v ratio="${ratio}" 'BEGIN { exit !(ratio > 0.01) }'
printf 'wave_boundaries=%s transfer_waits=%s compute_tickets=%s compute_done_waits=%s bank_reuses=%s pinned_staging_bytes=%s lookahead_waves=%s lookahead_h2d_bytes=%s device_overlap_ratio=%s n_ubatch=512 failures=0 aborts=0 stale=0\n' \
    "${boundaries}" "${transfer_waits}" "${compute_tickets}" "${compute_waits}" "${reuses}" "${pinned}" \
    "${lookahead}" "${lookahead_bytes}" "${ratio}" > "${out_dir}/async-gate.txt"

jq -n --slurpfile stock "${stock_dir}/stock-bench.json" --slurpfile patched "${out_dir}/patched-off-bench.json" '
    def row($rows; $p): $rows[0] | map(select(.n_prompt == $p))[0];
    (row($stock;512)) as $sp | (row($stock;0)) as $st | (row($patched;512)) as $pp | (row($patched;0)) as $pt |
    {stock:{pp512:$sp,tg128:$st},patched_off:{pp512:$pp,tg128:$pt},delta_percent:{pp512:(100 * ($pp.avg_ts / $sp.avg_ts - 1)),tg128:(100 * ($pt.avg_ts / $st.avg_ts - 1))},gate:{pp512:($pp.avg_ts >= 0.98 * $sp.avg_ts),tg128:($pt.avg_ts >= 0.98 * $st.avg_ts)}}' \
    > "${out_dir}/performance-comparison.json"
jq -e '.gate.pp512 and .gate.tg128' "${out_dir}/performance-comparison.json" > "${out_dir}/performance-gate.txt"
sha256sum "${out_dir}/patched-off-golden/${name}.bin" "${out_dir}/demand-overlap-golden/${name}.bin" \
    "${out_dir}/patched-off-bench.json" > "${out_dir}/raw-results-sha256.txt"
