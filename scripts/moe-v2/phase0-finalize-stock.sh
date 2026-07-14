#!/usr/bin/env bash

set -euo pipefail

out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase0}
timing_re='^\[ Prompt: [0-9]+([.][0-9]+)? t/s \| Generation: [0-9]+([.][0-9]+)? t/s \]$'

required=(
    stock-bench.json
    stock-cli-run1-stdout.txt
    stock-cli-run1-stderr.txt
    stock-cli-run2-stdout.txt
    stock-cli-run2-stderr.txt
    stock-cli-run3-stdout.txt
    stock-cli-run3-stderr.txt
    stock-golden-sha256.txt
    stock-gpu-before.txt
    stock-gpu-after.txt
)

for artifact in "${required[@]}"; do
    test -s "${out_dir}/${artifact}"
done

sha256sum \
    "${out_dir}/stock-cli-run1-stdout.txt" \
    "${out_dir}/stock-cli-run2-stdout.txt" \
    "${out_dir}/stock-cli-run3-stdout.txt" \
    > "${out_dir}/stock-cli-stdout-sha256.txt"

for run in 1 2 3; do
    raw="${out_dir}/stock-cli-run${run}-stdout.txt"
    canonical="${out_dir}/stock-cli-run${run}-canonical.txt"
    timing_lines=$(grep -Ec "${timing_re}" "${raw}" || true)
    test "${timing_lines}" -eq 1
    awk -v pattern="${timing_re}" '$0 !~ pattern' "${raw}" > "${canonical}"
done

sha256sum \
    "${out_dir}/stock-cli-run1-canonical.txt" \
    "${out_dir}/stock-cli-run2-canonical.txt" \
    "${out_dir}/stock-cli-run3-canonical.txt" \
    > "${out_dir}/stock-cli-canonical-sha256.txt"

cmp "${out_dir}/stock-cli-run1-canonical.txt" \
    "${out_dir}/stock-cli-run2-canonical.txt"
cmp "${out_dir}/stock-cli-run1-canonical.txt" \
    "${out_dir}/stock-cli-run3-canonical.txt"

{
    printf 'PASS: all three canonical Stock CLI outputs are byte-identical.\n'
    printf 'Canonicalization removes exactly one per-run Prompt/Generation throughput line.\n'
    printf 'Raw stdout and stderr files are retained unchanged.\n'
} > "${out_dir}/stock-cli-determinism.txt"

pp_summary=$(jq -r '
    .[] | select(.n_prompt == 512 and .n_gen == 0) |
    .samples_ts as $samples |
    "mean=\(.avg_ts) median=\($samples | sort | .[1]) stddev=\(.stddev_ts) variance=\(.stddev_ts * .stddev_ts) cv_percent=\(100 * .stddev_ts / .avg_ts) samples=\($samples | join(","))"
' "${out_dir}/stock-bench.json")
tg_summary=$(jq -r '
    .[] | select(.n_prompt == 0 and .n_gen == 128) |
    .samples_ts as $samples |
    "mean=\(.avg_ts) median=\($samples | sort | .[1]) stddev=\(.stddev_ts) variance=\(.stddev_ts * .stddev_ts) cv_percent=\(100 * .stddev_ts / .avg_ts) samples=\($samples | join(","))"
' "${out_dir}/stock-bench.json")
cli_rates=$(sed -nE \
    's/^\[ Prompt: ([0-9.]+) t\/s \| Generation: ([0-9.]+) t\/s \]$/prompt=\1 generation=\2/p' \
    "${out_dir}"/stock-cli-run*-stdout.txt | paste -sd ';' -)
cli_wall=$(awk '$1 == "real" { print $2 }' \
    "${out_dir}"/stock-cli-run*-stderr.txt | paste -sd ',' -)

{
    printf '# Phase 0 Stock Baseline Summary\n\n'
    printf -- '- Upstream commit: `14d3ba45f3369e75a308212399cfada5d349883b`\n'
    printf -- '- Configure: 1m45.721s\n'
    printf -- '- Build: 681/681 targets in 1m49.273s, Release CUDA sm_89\n'
    printf -- '- Tests: 45/45 passed after documented reruns\n'
    printf -- '- pp512 tok/s: `%s`\n' "${pp_summary}"
    printf -- '- tg128 tok/s: `%s`\n' "${tg_summary}"
    printf -- '- CLI throughput samples (tok/s): `%s`\n' "${cli_rates}"
    printf -- '- CLI wall samples: `%s`\n' "${cli_wall}"
    printf -- '- CLI deterministic content: PASS (canonical byte comparison)\n'
    printf -- '- Golden logits: saved with checksums in `stock-golden-sha256.txt`\n'
    printf -- '- GPU contention: boundary snapshots only; both recorded 0%% utilization\n'
    printf -- '- GPU-after caveat: this run used a delayed recovery snapshot after the old raw comparison failed\n'
    printf -- '- Cache state: golden first access is page-cache-unclassified; benchmark and CLI are warm\n'
    printf -- '- Cold-cache claim: none; the shared host page cache was not dropped\n'
} > "${out_dir}/phase0-summary.md"
