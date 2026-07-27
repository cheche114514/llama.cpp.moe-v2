#!/usr/bin/env python3

import csv
import hashlib
import json
import math
import pathlib
import re
import statistics
import struct
import sys


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def process_peak(path):
    target = []
    with path.open(newline="") as source:
        for row in csv.reader(source):
            if len(row) < 4 or "test-moe-bench" not in row[2]:
                continue
            try:
                target.append(int(row[3].strip()))
            except ValueError:
                pass
    if not target:
        raise RuntimeError(f"no target-process VRAM samples in {path}")
    return max(target)


def expert_cache_mib(path):
    pattern = re.compile(r"init_moe_slots: demand MoE slots loaded:.*gpu=([0-9.]+) MiB")
    for line in path.open(errors="replace"):
        match = pattern.search(line)
        if match:
            return float(match.group(1))
    return None


def gpu_total_mib(path):
    with path.open(newline="") as source:
        row = next(csv.reader(source))
    return int(row[3].strip())


def gpu_global_stats(path):
    used = []
    free = []
    with path.open(newline="") as source:
        for row in csv.reader(source):
            if len(row) < 4:
                continue
            try:
                used.append(int(row[2].strip()))
                free.append(int(row[3].strip()))
            except ValueError:
                pass
    if not used:
        raise RuntimeError(f"no global VRAM samples in {path}")
    return {"initial_used_mib": used[0], "peak_used_mib": max(used), "minimum_free_mib": min(free)}


def output_digest(path):
    digest = hashlib.sha256()
    with path.open() as source:
        for line in source:
            item = json.loads(line)
            digest.update(item["id"].encode("utf-8"))
            digest.update(b"\0")
            for token in item["generated_tokens"]:
                digest.update(struct.pack("<i", token))
    return digest.hexdigest()


def sum_demand(requests, key):
    result = {name: 0 for name in requests[0][key]}
    for request in requests:
        for name, value in request[key].items():
            if name in {"pinned_staging_bytes", "max_waves_per_layer"}:
                result[name] = max(result[name], int(value))
            else:
                result[name] += int(value)
    return result


def validate_demand(demand, label):
    if demand["required_experts"] != demand["cache_hits"] + demand["cache_misses"]:
        raise RuntimeError(f"demand metric conservation failed for {label}")
    for name in ("capacity_failures", "stale_ticket_rejections", "transfer_failures", "compute_aborts"):
        if demand[name]:
            raise RuntimeError(f"{label} has nonzero {name}: {demand[name]}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: summarize-reduced-moe-benchmark.py RESULT_DIR")
    root = pathlib.Path(sys.argv[1])
    result = json.loads((root / "run-1/result.json").read_text())
    memory_mode = (root / "memory-mode.txt").read_text().strip() if (root / "memory-mode.txt").exists() else "device"
    request_path = root / "run-1/result.json.requests.jsonl"
    with request_path.open() as source:
        requests = [json.loads(line) for line in source]
    config = result["config"]
    history_count = 8 * config["history_per_category"]
    measured_count = 8 * config["measure_per_category"]
    counts = result["counts"]
    if len(requests) != history_count + measured_count or \
            counts["history_requests"] != history_count or counts["measured_requests"] != measured_count:
        raise RuntimeError("balanced request-count gate failed")
    if counts["early_eog_requests"]:
        raise RuntimeError("a request generated EOG before the fixed-length contract")
    if any(item["prompt_tokens"] != config["prompt_tokens"] or
           item["decode_tokens"] != config["decode_tokens"] or
           len(item["tpot_us"]) != config["decode_tokens"] - 1 or item["saw_eog"] for item in requests):
        raise RuntimeError("request token-shape gate failed")
    measured = [item for item in requests if item["split"] == "measure"]
    if len(measured) != measured_count or len({item["category"] for item in measured}) != 8:
        raise RuntimeError("measured category-balance gate failed")

    prefill_demand = sum_demand(measured, "demand_prefill")
    decode_demand = sum_demand(measured, "demand_decode")
    validate_demand(prefill_demand, "measured prefill")
    validate_demand(decode_demand, "measured decode")
    total_demand = result["demand"]["total"]
    validate_demand(total_demand, "total")

    mode = config["mode"]
    eamc = result["eamc"]
    if mode == "lru-demand":
        if eamc is not None:
            raise RuntimeError("LRU result unexpectedly contains EAMC metrics")
    else:
        if eamc is None:
            raise RuntimeError("EAMC mode is missing EAMC metrics")
        total = eamc["total"]
        expected_observations = len(requests) * config["decode_tokens"] * 40
        if total["decode_observations"] != expected_observations or \
                total["corpus_queries"] != expected_observations:
            raise RuntimeError("EAMC decode observation or prefill-isolation gate failed")
        if total["corpus_appends"] != len(requests) or \
                eamc["measured"]["corpus_appends"] != measured_count:
            raise RuntimeError("EAMC request-level append gate failed")
        if total["batch_rejections"] or total["sidecar_writes"]:
            raise RuntimeError("EAMC batch or sidecar gate failed")
        if mode == "eamc-only" and total["prefetch_tasks"]:
            raise RuntimeError("EAMC-only unexpectedly created prefetch tasks")
        if mode == "eamc-prefetch":
            if not total["prefetch_tasks"]:
                raise RuntimeError("EAMC prefetch created no future-layer tasks")
            if total["prefetch_useful_bytes"] + total["prefetch_wasted_bytes"] != total["prefetch_h2d_bytes"]:
                raise RuntimeError("EAMC prefetch byte conservation failed")

    prefill_tokens = sum(item["prompt_tokens"] for item in measured)
    decode_tokens = sum(item["decode_tokens"] for item in measured)
    prefill_us = sum(item["prefill_us"] for item in measured)
    decode_us = sum(item["decode_us"] for item in measured)
    ttft = [item["ttft_us"] for item in measured]
    tpot = [sample for item in measured for sample in item["tpot_us"]]
    peak_vram = process_peak(root / "run-1/gpu-process.csv")
    peak_dram = int(result.get("resources", {}).get("process_peak_dram_bytes", 0))
    cache_mib = expert_cache_mib(root / "run-1/stderr.log")
    total_gpu_mib = gpu_total_mib(root / "gpu-before.txt")
    global_vram = gpu_global_stats(root / "run-1/gpu-global.csv")
    total_us = sum(item["total_us"] for item in measured)
    first_ttft = measured[0]["ttft_us"]
    subsequent_ttft = [item["ttft_us"] for item in measured[1:]]
    summary = {
        "schema": "moe-v2-balanced-summary-v2",
        "mode": mode,
        "memory_mode": memory_mode,
        "config": config,
        "runs": 1,
        "history_requests": history_count,
        "measured_requests": measured_count,
        "prefill": {
            "tokens": prefill_tokens,
            "total_us": prefill_us,
            "tokens_per_second": prefill_tokens * 1_000_000 / prefill_us,
            "per_token_ms": prefill_us / prefill_tokens / 1000,
            "demand": prefill_demand,
        },
        "decode": {
            "tokens": decode_tokens,
            "total_us": decode_us,
            "tokens_per_second": decode_tokens * 1_000_000 / decode_us,
            "per_token_ms": decode_us / decode_tokens / 1000,
            "demand": decode_demand,
        },
        "ttft_ms": {
            "mean": statistics.fmean(ttft) / 1000,
            "p50": percentile(ttft, 0.50) / 1000,
            "p95": percentile(ttft, 0.95) / 1000,
            "first_measured": first_ttft / 1000,
            "subsequent_measured_mean": statistics.fmean(subsequent_ttft) / 1000,
        },
        "tpot_ms": {
            "mean": statistics.fmean(tpot) / 1000,
            "p50": percentile(tpot, 0.50) / 1000,
            "p95": percentile(tpot, 0.95) / 1000,
        },
        "eamc": eamc["measured"] if eamc else None,
        "total_ms_per_measured_request": total_us / measured_count / 1000,
        "resources": {
            "peak_process_vram_mib": peak_vram,
            "global_vram": global_vram,
            "gpu_total_mib": total_gpu_mib,
            "expert_cache_mib": cache_mib,
            "peak_process_dram_bytes": peak_dram,
            "vram_10g_target_met": global_vram["peak_used_mib"] <= 10240,
        },
        "output_token_sha256": output_digest(request_path),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def hit_rate(demand):
        return 100 * demand["cache_hits"] / demand["required_experts"]

    def gib(value):
        return value / (1024 ** 3)

    def ms_per_token(demand, field, tokens):
        return demand[field] / max(1, tokens) / 1000

    def per_token(demand, field, tokens):
        return demand[field] / max(1, tokens)

    predictor = {"lru-demand": "lru", "eamc-only": "eamc-only", "eamc-prefetch": "eamc+prefetch"}[mode]
    cache_text = f"{cache_mib:.0f} MiB" if cache_mib is not None else "unavailable"
    budget_text = "within" if global_vram["peak_used_mib"] <= 10240 else "exceeds"
    prefill_mean_ms = prefill_us / measured_count / 1000
    decode_mean_ms = decode_us / measured_count / 1000

    lines = [
        "model: Qwen3.6-35B-A3B-UD-Q4_K_M",
        f"predictor: {predictor:<13} cache: {cache_text} GPU expert slots (HostRamStore backing)",
        f"CUDA allocation mode: {memory_mode}" +
        (" (managed memory; migration/oversubscription is included in timings)" if memory_mode == "umem" else ""),
        f"requests: {history_count} history + {measured_count} measured, 1 run, 8 balanced categories",
        f"n_prompt: {config['prompt_tokens']}  n_gen: {config['decode_tokens']}  repeats: 1",
        f"context: {config['n_ctx']}  n_batch: {config['n_batch']}  decode_batch: 1  sampler: greedy/temp=0/seed={config['seed']}",
        "",
        f"ubatch: requested={config['n_ubatch']} effective={config['n_ubatch']}  "
        f"slots={config['slots_per_prefill_wave']}/256 per Prefill wave, "
        f"shared_cache={config['shared_cache_slots_per_layer']}/layer, "
        f"transfer_pipelines={config['transfer_pipelines']}  mode=streaming-waves",
        "",
        "phase     tokens   total_ms   per_token_ms   tok/s",
        f"prefill   {config['prompt_tokens']:6d}   {prefill_mean_ms:8.1f}   {prefill_us / prefill_tokens / 1000:12.2f}   "
        f"{prefill_tokens * 1_000_000 / prefill_us:6.1f}",
        f"decode    {config['decode_tokens']:6d}   {decode_mean_ms:8.1f}   {decode_us / decode_tokens / 1000:12.2f}   "
        f"{decode_tokens * 1_000_000 / decode_us:6.1f}",
        "",
        f"cache hit rate (prefill): {hit_rate(prefill_demand):.1f}%",
        f"cache hit rate (decode): {hit_rate(decode_demand):.1f}%",
        "SSD bytes read: 0.00 GiB  (HostRamStore path; store construction excluded)",
        f"TTFT: mean={summary['ttft_ms']['mean']:.2f} ms p50={summary['ttft_ms']['p50']:.2f} ms "
        f"p95={summary['ttft_ms']['p95']:.2f} ms",
        f"TTFT first measured: {summary['ttft_ms']['first_measured']:.2f} ms (after {history_count} history requests)",
        f"TTFT subsequent measured mean: {summary['ttft_ms']['subsequent_measured_mean']:.2f} ms (n={len(subsequent_ttft)})",
        f"TPOT: mean={summary['tpot_ms']['mean']:.2f} ms p50={summary['tpot_ms']['p50']:.2f} ms "
        f"p95={summary['tpot_ms']['p95']:.2f} ms",
        f"total per measured request: {summary['total_ms_per_measured_request']:.2f} ms",
        "",
        "I/O breakdown (prefill, mean per token):",
        f"  router_event_wait {ms_per_token(prefill_demand, 'router_event_wait_us', prefill_tokens):8.2f} ms",
        f"  staging_wait      {ms_per_token(prefill_demand, 'staging_wait_us', prefill_tokens):8.2f} ms",
        f"  demand_stall      {ms_per_token(prefill_demand, 'demand_stall_us', prefill_tokens):8.2f} ms",
        f"  demand H2D        {gib(prefill_demand['h2d_bytes']) / prefill_tokens:8.3f} GiB/token",
        f"  mapping H2D       {gib(prefill_demand['mapping_h2d_bytes']) / prefill_tokens:8.3f} GiB/token",
        "",
        "Profiler breakdown (prefill, mean per token):",
        "  EAMC telemetry/prediction disabled by design",
        f"  router_boundaries {per_token(prefill_demand, 'router_boundaries', prefill_tokens):8.2f} /token",
        f"  expert_waves      {per_token(prefill_demand, 'expert_waves', prefill_tokens):8.2f} /token",
        f"  required_experts  {per_token(prefill_demand, 'required_experts', prefill_tokens):8.2f} /token",
        f"  cache_hits        {per_token(prefill_demand, 'cache_hits', prefill_tokens):8.2f} /token",
        f"  cache_misses      {per_token(prefill_demand, 'cache_misses', prefill_tokens):8.2f} /token",
        "",
        "I/O breakdown (decode, mean per token):",
        f"  router_event_wait {ms_per_token(decode_demand, 'router_event_wait_us', decode_tokens):8.2f} ms",
        f"  staging_wait      {ms_per_token(decode_demand, 'staging_wait_us', decode_tokens):8.2f} ms",
        f"  demand_stall      {ms_per_token(decode_demand, 'demand_stall_us', decode_tokens):8.2f} ms",
        f"  demand H2D        {gib(decode_demand['h2d_bytes']) / decode_tokens:8.3f} GiB/token",
        f"  mapping H2D       {gib(decode_demand['mapping_h2d_bytes']) / decode_tokens:8.3f} GiB/token",
        "",
        "Profiler breakdown (decode, mean per token):",
        f"  router_boundaries {per_token(decode_demand, 'router_boundaries', decode_tokens):8.2f} /token",
        f"  expert_waves      {per_token(decode_demand, 'expert_waves', decode_tokens):8.2f} /token",
        f"  required_experts  {per_token(decode_demand, 'required_experts', decode_tokens):8.2f} /token",
        f"  cache_hits        {per_token(decode_demand, 'cache_hits', decode_tokens):8.2f} /token",
        f"  cache_misses      {per_token(decode_demand, 'cache_misses', decode_tokens):8.2f} /token",
    ]
    if eamc:
        measured_eamc = eamc["measured"]
        lines.extend([
            "",
            "measured decode EAMC:",
            f"  observations={measured_eamc['decode_observations']} queries={measured_eamc['corpus_queries']} "
            f"appends={measured_eamc['corpus_appends']} replacements={measured_eamc['similar_replacements']}",
            f"  victim selections={measured_eamc['victim_selections']} tasks={measured_eamc['prefetch_tasks']} "
            f"submitted={measured_eamc['prefetch_submitted']} hits={measured_eamc['prefetch_hits']}",
            f"  predictive H2D={measured_eamc['prefetch_h2d_bytes'] / (1024 ** 3):.3f} GiB "
            f"useful={measured_eamc['prefetch_useful_bytes'] / (1024 ** 3):.3f} GiB "
            f"wasted={measured_eamc['prefetch_wasted_bytes'] / (1024 ** 3):.3f} GiB",
            f"  predictor precision={100 * measured_eamc['prefetch_prediction_true_positives'] / max(1, measured_eamc['prefetch_prediction_candidates']):.2f}% "
            f"recall={100 * measured_eamc['prefetch_prediction_true_positives'] / max(1, measured_eamc['prefetch_demand_experts']):.2f}%",
            f"  materialized useful ratio={100 * measured_eamc['prefetch_useful_bytes'] / max(1, measured_eamc['prefetch_h2d_bytes']):.2f}% "
            f"submitted-hit ratio={100 * measured_eamc['prefetch_hits'] / max(1, measured_eamc['prefetch_submitted']):.2f}%",
            f"  canceled={measured_eamc['prefetch_canceled']} late={measured_eamc['prefetch_late']} "
            f"queue_peak={measured_eamc['prefetch_queue_peak']} in_flight_peak={measured_eamc['prefetch_in_flight_peak']}",
        ])
    lines.extend([
        "",
        "Wall/profile reconciliation: GPU compute wall is not separately instrumented; event waits are reported above",
        f"VRAM global: initial={global_vram['initial_used_mib'] / 1024:.2f} GiB "
        f"peak={global_vram['peak_used_mib'] / 1024:.2f} GiB min_free={global_vram['minimum_free_mib'] / 1024:.2f} GiB "
        f"/ total={total_gpu_mib / 1024:.2f} GiB ({budget_text} 10 GiB target; informational)",
        f"VRAM process-reported: {peak_vram / 1024:.2f} GiB (known to undercount cudaMallocManaged residency)",
        f"expert slots: {cache_text}; DRAM peak (process): {peak_dram / (1024 ** 3):.2f} GiB",
        f"demand H2D: prefill={gib(prefill_demand['h2d_bytes']):.2f} GiB decode={gib(decode_demand['h2d_bytes']):.2f} GiB",
        f"failures: capacity={prefill_demand['capacity_failures'] + decode_demand['capacity_failures']} "
        f"stale={prefill_demand['stale_ticket_rejections'] + decode_demand['stale_ticket_rejections']} "
        f"transfer={prefill_demand['transfer_failures'] + decode_demand['transfer_failures']} "
        f"compute={prefill_demand['compute_aborts'] + decode_demand['compute_aborts']}",
        f"output token SHA-256: {summary['output_token_sha256']}",
    ])
    (root / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
