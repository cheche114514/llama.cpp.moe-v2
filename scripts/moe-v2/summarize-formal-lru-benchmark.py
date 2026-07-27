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


DEMAND_SUM_FIELDS = (
    "router_boundaries", "logical_ids", "cache_hits", "cache_misses",
    "required_experts", "evictions", "h2d_bytes", "miss_h2d_bytes",
    "router_event_wait_us", "transfer_tickets", "capacity_failures",
    "stale_ticket_rejections", "wave_boundaries", "expert_waves",
    "empty_waves", "wave_routes", "wave_active_experts",
    "mapping_h2d_bytes", "transfer_ready_waits", "compute_done_waits",
    "compute_tickets", "bank_reuses", "staging_wait_us", "demand_stall_us",
    "transfer_failures", "compute_aborts", "lookahead_waves",
    "lookahead_h2d_bytes",
)


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def output_digest(request_files):
    digest = hashlib.sha256()
    for path in request_files:
        with path.open() as source:
            for line in source:
                item = json.loads(line)
                digest.update(item["id"].encode("utf-8"))
                digest.update(b"\0")
                for token in item["generated_tokens"]:
                    digest.update(struct.pack("<i", token))
    return digest.hexdigest()


def one_run_output_digest(path):
    return output_digest([path])


def process_peak(path):
    target = []
    all_processes = []
    with path.open(newline="") as source:
        for row in csv.reader(source):
            if len(row) < 4:
                continue
            try:
                used = int(row[3].strip())
            except ValueError:
                continue
            all_processes.append(used)
            if "test-moe-bench" in row[2].strip():
                target.append(used)
    if target:
        return max(target), "target-process"
    if all_processes:
        return max(all_processes), "fallback-all-compute-processes"
    raise RuntimeError(f"no process VRAM samples in {path}")


def gpu_total_gib(path):
    try:
        row = next(csv.reader(path.open(newline="")))
        return int(row[3].strip()) / 1024.0
    except (StopIteration, OSError, ValueError, IndexError):
        return None


def expert_cache_mib(root):
    values = []
    pattern = re.compile(r"init_moe_slots: demand MoE slots loaded:.*gpu=([0-9.]+) MiB")
    for path in sorted(root.glob("run-*/stderr.log")):
        for line in path.open(errors="replace"):
            match = pattern.search(line)
            if match:
                values.append(float(match.group(1)))
                break
    return max(values) if values else None


def sum_request_demand(requests, field):
    result = {name: 0 for name in DEMAND_SUM_FIELDS}
    for request in requests:
        demand = request[field]
        for name in DEMAND_SUM_FIELDS:
            result[name] += int(demand[name])
    return result


def validate_demand(demand, label):
    if demand["required_experts"] != demand["cache_hits"] + demand["cache_misses"]:
        raise RuntimeError(f"demand metric conservation failed for {label}")
    for name in ("capacity_failures", "stale_ticket_rejections", "transfer_failures", "compute_aborts"):
        if demand[name]:
            raise RuntimeError(f"{label} has nonzero {name}: {demand[name]}")


def demand_rate(demand, tokens, name):
    return demand[name] / max(1, tokens)


def phase_stats(requests, demand_key, wall_key, token_key):
    tokens = sum(int(item[token_key]) for item in requests)
    wall_us = sum(int(item[wall_key]) for item in requests)
    demand = sum_request_demand(requests, demand_key)
    return {
        "tokens": tokens,
        "wall_us": wall_us,
        "tok_s": tokens * 1_000_000 / wall_us if wall_us else 0.0,
        "per_token_ms": wall_us / max(1, tokens) / 1000.0,
        "demand": demand,
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: summarize-formal-lru-benchmark.py RESULT_DIR")
    root = pathlib.Path(sys.argv[1])
    run_files = sorted(root.glob("run-*/result.json"))
    if not run_files:
        raise RuntimeError("no completed runs found")
    runs = len(run_files)
    results = [json.loads(path.read_text()) for path in run_files]
    request_files = [path.with_name(path.name + ".requests.jsonl") for path in run_files]
    configs = [result["config"] for result in results]
    if any(config != configs[0] for config in configs[1:]):
        raise RuntimeError("run configurations differ")
    config = configs[0]
    if config["mode"] != "lru-demand":
        raise RuntimeError("LRU summary received a non-LRU result")

    per_run_requests = []
    measured_requests = []
    for path in request_files:
        with path.open() as source:
            requests = [json.loads(line) for line in source]
        if len(requests) != 96:
            raise RuntimeError(f"expected 96 request rows in {path}")
        if any(item["prompt_tokens"] != 1024 or item["decode_tokens"] != 256 or
               len(item["tpot_us"]) != 255 or item["saw_eog"] or
               "decode_us" not in item or "demand_prefill" not in item or
               "demand_decode" not in item for item in requests):
            raise RuntimeError(f"request token/phase-shape gate failed in {path}")
        for item in requests:
            validate_demand(item["demand_prefill"], f"{item['id']} prefill")
            validate_demand(item["demand_decode"], f"{item['id']} decode")
        if sum(item["split"] == "history" for item in requests) != 64 or \
                sum(item["split"] == "measure" for item in requests) != 32:
            raise RuntimeError(f"request split gate failed in {path}")
        per_run_requests.append(requests)
        measured_requests.extend(item for item in requests if item["split"] == "measure")

    run_output_digests = [one_run_output_digest(path) for path in request_files]
    if len(set(run_output_digests)) != 1:
        raise RuntimeError("generated token streams differ across independent repetitions")

    prefill = phase_stats(measured_requests, "demand_prefill", "prefill_us", "prompt_tokens")
    decode = phase_stats(measured_requests, "demand_decode", "decode_us", "decode_tokens")
    ttft = [int(item["ttft_us"]) for item in measured_requests]
    tpot = [sample for item in measured_requests for sample in item["tpot_us"]]
    total_us = sum(int(item["total_us"]) for item in measured_requests)
    total_tokens = prefill["tokens"] + decode["tokens"]
    cold_ttft = [int(requests[64]["ttft_us"]) for requests in per_run_requests]
    warm_ttft = [int(item["ttft_us"]) for requests in per_run_requests for item in requests[65:]]

    peak_records = [process_peak(root / f"run-{index}" / "gpu-process.csv") for index in range(1, runs + 1)]
    peak_vram = max(record[0] for record in peak_records)
    peak_dram = max(int(result.get("resources", {}).get("process_peak_dram_bytes", 0))
                    for result in results)
    required = prefill["demand"]["required_experts"] + decode["demand"]["required_experts"]
    hits = prefill["demand"]["cache_hits"] + decode["demand"]["cache_hits"]
    misses = prefill["demand"]["cache_misses"] + decode["demand"]["cache_misses"]
    evictions = prefill["demand"]["evictions"] + decode["demand"]["evictions"]
    cache_mib = expert_cache_mib(root)
    total_gib = gpu_total_gib(root / "gpu-before.txt")

    summary = {
        "schema": "moe-v2-formal-lru-summary-v2",
        "mode": "lru-demand",
        "config": config,
        "runs": runs,
        "history_requests_per_run": 64,
        "measured_requests_per_run": 32,
        "measured_requests_total": len(measured_requests),
        "prefill": {
            "tokens": prefill["tokens"], "total_us": prefill["wall_us"],
            "tokens_per_second": prefill["tok_s"], "per_token_ms": prefill["per_token_ms"],
            "demand": prefill["demand"],
        },
        "decode": {
            "tokens": decode["tokens"], "total_us": decode["wall_us"],
            "tokens_per_second": decode["tok_s"], "per_token_ms": decode["per_token_ms"],
            "demand": decode["demand"],
        },
        "ttft_ms": {
            "mean": statistics.fmean(ttft) / 1000,
            "p50": percentile(ttft, 0.50) / 1000,
            "p95": percentile(ttft, 0.95) / 1000,
            "first_measured_mean": statistics.fmean(cold_ttft) / 1000,
            "subsequent_measured_mean": statistics.fmean(warm_ttft) / 1000,
        },
        "tpot_ms": {
            "mean": statistics.fmean(tpot) / 1000,
            "p50": percentile(tpot, 0.50) / 1000,
            "p95": percentile(tpot, 0.95) / 1000,
        },
        "total_ms": total_us / len(measured_requests) / 1000,
        "demand": {
            "required_experts": required, "hits": hits, "misses": misses,
            "evictions": evictions, "cache_hit_rate": hits / max(1, required),
        },
        "resources": {
            "peak_process_vram_mib": peak_vram,
            "vram_sample_sources": [record[1] for record in peak_records],
            "gpu_total_gib": total_gib,
            "expert_cache_mib": cache_mib,
            "peak_process_dram_bytes": peak_dram,
        },
        "output_token_sha256": output_digest(request_files),
        "per_run_output_token_sha256": run_output_digests,
    }
    if peak_vram > 10240:
        raise RuntimeError(f"10 GiB VRAM gate failed: {peak_vram} MiB")
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def pct(demand):
        return 100.0 * demand["cache_hits"] / max(1, demand["required_experts"])

    def gib(value):
        return value / (1024 ** 3)

    def ms_per_token(demand, field, tokens):
        return demand[field] / max(1, tokens) / 1000.0

    def bytes_per_token(demand, field, tokens):
        return gib(demand[field]) / max(1, tokens)

    slots = config.get("slots_per_prefill_wave", config.get("slots_per_layer_per_bank"))
    shared_cache_slots = config.get("shared_cache_slots_per_layer", min(256, 2 * slots))
    pipelines = config.get("transfer_pipelines", config.get("banks", 2))
    cache_text = f"{cache_mib:.0f} MiB" if cache_mib is not None else "measured from runtime log"
    total_text = f" / {total_gib:.2f} GB" if total_gib is not None else ""
    dram_text = f"{gib(peak_dram):.2f} GB" if peak_dram else "unavailable"
    pre = prefill["demand"]
    dec = decode["demand"]
    lines = [
        "model: Qwen3.6-35B-A3B-UD-Q4_K_M",
        f"predictor: lru       cache: {cache_text} GPU slots (shared per layer={shared_cache_slots}, backing: HostRamStore)",
        f"n_prompt: 1024  n_gen: 256  repeats: {runs}",
        "",
        f"ubatch: requested=512 effective=512  slots={slots}/256 per Prefill wave, shared_cache={shared_cache_slots}/layer, transfer_pipelines={pipelines}  mode=streaming-waves",
        "",
        "phase     tokens   total_ms   per_token_ms   tok/s",
        f"prefill   {1024:6d}   {prefill['wall_us'] / len(measured_requests) / 1000:8.1f}        {prefill['per_token_ms']:6.2f}   {prefill['tok_s']:6.0f}",
        f"decode    {256:6d}   {decode['wall_us'] / len(measured_requests) / 1000:8.1f}        {decode['per_token_ms']:6.2f}   {decode['tok_s']:6.0f}",
        "",
        f"cache hit rate (prefill): {pct(pre):.1f}%",
        f"cache hit rate (decode): {pct(dec):.1f}%",
        "SSD bytes read (decode): 0.00 GB  (HostRamStore demand path; initial store population excluded)",
        f"TTFT: {summary['ttft_ms']['mean']:.1f} ms",
        f"TTFT first measured: {summary['ttft_ms']['first_measured_mean']:.1f} ms  (n={runs}; after 64 history requests per run)",
        f"TTFT subsequent: {summary['ttft_ms']['subsequent_measured_mean']:.1f} ms  (n={len(warm_ttft)})",
        f"TPOT: {summary['tpot_ms']['mean']:.2f} ms",
        f"total: {summary['total_ms']:.1f} ms",
        "",
        "I/O breakdown (prefill, mean per token):",
        f"  router_event_wait {ms_per_token(pre, 'router_event_wait_us', prefill['tokens']):8.2f} ms",
        f"  staging_wait      {ms_per_token(pre, 'staging_wait_us', prefill['tokens']):8.2f} ms",
        f"  demand_stall      {ms_per_token(pre, 'demand_stall_us', prefill['tokens']):8.2f} ms",
        f"  H2D bytes         {bytes_per_token(pre, 'h2d_bytes', prefill['tokens']):8.3f} GiB/token",
        f"  mapping H2D       {bytes_per_token(pre, 'mapping_h2d_bytes', prefill['tokens']):8.3f} GiB/token",
        "",
        "Profiler breakdown (prefill, mean per token):",
        "  predictor_observe     0.00 ms (LRU)",
        "  predictor_score       0.00 ms (LRU)",
        f"  router_boundaries     {demand_rate(pre, prefill['tokens'], 'router_boundaries'):.2f} /token",
        f"  expert_waves          {demand_rate(pre, prefill['tokens'], 'expert_waves'):.2f} /token",
        f"  required_experts      {demand_rate(pre, prefill['tokens'], 'required_experts'):.2f} /token",
        f"  cache_hits            {demand_rate(pre, prefill['tokens'], 'cache_hits'):.2f} /token",
        f"  cache_misses          {demand_rate(pre, prefill['tokens'], 'cache_misses'):.2f} /token",
        "",
        "I/O breakdown (decode, mean per token):",
        f"  router_event_wait {ms_per_token(dec, 'router_event_wait_us', decode['tokens']):8.2f} ms",
        f"  staging_wait      {ms_per_token(dec, 'staging_wait_us', decode['tokens']):8.2f} ms",
        f"  demand_stall      {ms_per_token(dec, 'demand_stall_us', decode['tokens']):8.2f} ms",
        f"  H2D bytes         {bytes_per_token(dec, 'h2d_bytes', decode['tokens']):8.3f} GiB/token",
        f"  mapping H2D       {bytes_per_token(dec, 'mapping_h2d_bytes', decode['tokens']):8.3f} GiB/token",
        "",
        "Profiler breakdown (decode, mean per token):",
        "  predictor_observe     0.00 ms (LRU)",
        "  predictor_score       0.00 ms (LRU)",
        f"  router_boundaries     {demand_rate(dec, decode['tokens'], 'router_boundaries'):.2f} /token",
        f"  expert_waves          {demand_rate(dec, decode['tokens'], 'expert_waves'):.2f} /token",
        f"  required_experts      {demand_rate(dec, decode['tokens'], 'required_experts'):.2f} /token",
        f"  cache_hits            {demand_rate(dec, decode['tokens'], 'cache_hits'):.2f} /token",
        f"  cache_misses          {demand_rate(dec, decode['tokens'], 'cache_misses'):.2f} /token",
        "",
        "Wall/profile reconciliation: unavailable (v2 runtime reports event waits, not full GPU compute wall)",
        f"VRAM peak: {peak_vram / 1024:.2f} GB{total_text}  (10 GiB gate: PASS)",
        f"DRAM peak (process): {dram_text}",
        f"demand experts: prefill={pre['required_experts']} decode={dec['required_experts']} total={required}",
        f"demand H2D: prefill={gib(pre['h2d_bytes']):.2f} GiB decode={gib(dec['h2d_bytes']):.2f} GiB",
        f"router boundaries: prefill={pre['router_boundaries']} decode={dec['router_boundaries']}",
        f"output token SHA-256: {summary['output_token_sha256']}",
    ]
    (root / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
