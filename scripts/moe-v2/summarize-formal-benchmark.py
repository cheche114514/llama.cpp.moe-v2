#!/usr/bin/env python3

import csv
import hashlib
import json
import math
import pathlib
import statistics
import struct
import sys


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def sum_metric(results, section, name):
    return sum(result[section]["measured"][name] for result in results)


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
            name = row[2].strip()
            if "test-moe-bench" in name:
                target.append(used)
    if target:
        return max(target), "target-process"
    if all_processes:
        return max(all_processes), "fallback-all-compute-processes"
    raise RuntimeError(f"no process VRAM samples in {path}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: summarize-formal-benchmark.py RESULT_DIR")
    root = pathlib.Path(sys.argv[1])
    run_files = sorted(root.glob("run-*/result.json"))
    if len(run_files) != 3:
        raise RuntimeError(f"expected three runs, found {len(run_files)}")
    results = [json.loads(path.read_text()) for path in run_files]
    request_files = [path.with_name(path.name + ".requests.jsonl") for path in run_files]
    configs = [result["config"] for result in results]
    if any(config != configs[0] for config in configs[1:]):
        raise RuntimeError("run configurations differ")
    for result in results:
        counts = result["counts"]
        if counts["history_requests"] != 64 or counts["measured_requests"] != 32:
            raise RuntimeError("request-count gate failed")
        if counts["early_eog_requests"] != 0:
            raise RuntimeError("a request generated EOG before the 256-token contract")
        for section in ("measured", "total"):
            demand = result["demand"][section]
            if demand["required_experts"] != demand["cache_hits"] + demand["cache_misses"]:
                raise RuntimeError(f"demand metric conservation failed for {section}")
            if demand["capacity_failures"] or demand["stale_ticket_rejections"] or demand["transfer_failures"]:
                raise RuntimeError(f"demand runtime failure counter is nonzero for {section}")

    measured_requests = []
    for path in request_files:
        with path.open() as source:
            requests = [json.loads(line) for line in source]
        if len(requests) != 96:
            raise RuntimeError(f"expected 96 request rows in {path}")
        if any(item["prompt_tokens"] != 1024 or item["decode_tokens"] != 256 or
               len(item["tpot_us"]) != 255 or item["saw_eog"] for item in requests):
            raise RuntimeError(f"request token-shape gate failed in {path}")
        measured_requests.extend(item for item in requests if item["split"] == "measure")
    run_output_digests = [one_run_output_digest(path) for path in request_files]
    if len(set(run_output_digests)) != 1:
        raise RuntimeError("generated token streams differ across independent repetitions")
    ttft = [item["ttft_us"] for item in measured_requests]
    prefill = [item["prefill_us"] for item in measured_requests]
    tpot = [sample for item in measured_requests for sample in item["tpot_us"]]
    total_prompt_tokens = sum(item["prompt_tokens"] for item in measured_requests)
    peak_records = [process_peak(root / f"run-{index}" / "gpu-process.csv") for index in range(1, 4)]
    peak_vram = max(record[0] for record in peak_records)

    required = sum_metric(results, "demand", "required_experts")
    hits = sum_metric(results, "demand", "cache_hits")
    misses = sum_metric(results, "demand", "cache_misses")
    evictions = sum_metric(results, "demand", "evictions")
    h2d_bytes = sum_metric(results, "demand", "h2d_bytes")
    demand_stall_us = sum_metric(results, "demand", "demand_stall_us")
    mode = configs[0]["mode"]

    for result in results:
        eamc_result = result["eamc"]
        if mode == "lru-demand":
            if eamc_result is not None:
                raise RuntimeError("LRU result unexpectedly contains EAMC metrics")
            continue
        if eamc_result is None:
            raise RuntimeError("EAMC mode is missing EAMC metrics")
        total = eamc_result["total"]
        measured = eamc_result["measured"]
        expected_observations = 96 * 256 * 40
        if total["decode_observations"] != expected_observations or total["corpus_queries"] != expected_observations:
            raise RuntimeError("EAMC prefill-isolation or decode-observation gate failed")
        if total["corpus_appends"] != 96 or measured["corpus_appends"] != 32 or total["corpus_size"] != 64:
            raise RuntimeError("EAMC request-lifecycle or corpus-capacity gate failed")
        if total["batch_rejections"] or total["sidecar_writes"]:
            raise RuntimeError("EAMC batch or sidecar gate failed")
        if mode == "eamc-only" and total["prefetch_tasks"] != 0:
            raise RuntimeError("EAMC-only unexpectedly generated prefetch work")
        if mode == "eamc-prefetch":
            if total["prefetch_tasks"] == 0 or total["prefetch_submitted"] == 0:
                raise RuntimeError("EAMC prefetch did not submit predictive work")
            if total["prefetch_useful_bytes"] + total["prefetch_wasted_bytes"] != total["prefetch_h2d_bytes"]:
                raise RuntimeError("EAMC prefetch byte conservation failed")

    eamc = None
    if results[0]["eamc"] is not None:
        fields = results[0]["eamc"]["measured"].keys()
        eamc = {field: sum(result["eamc"]["measured"][field] for result in results)
                for field in fields if not field.endswith("peak") and field not in {"corpus_size", "corpus_capacity"}}
        eamc["prefetch_queue_peak"] = max(result["eamc"]["total"]["prefetch_queue_peak"] for result in results)
        eamc["prefetch_in_flight_peak"] = max(
            result["eamc"]["total"]["prefetch_in_flight_peak"] for result in results)
        eamc["corpus_size"] = results[-1]["eamc"]["total"]["corpus_size"]
        eamc["corpus_capacity"] = results[-1]["eamc"]["total"]["corpus_capacity"]

    summary = {
        "schema": "moe-v2-formal-summary-v1",
        "mode": mode,
        "config": configs[0],
        "runs": 3,
        "history_requests_per_run": 64,
        "measured_requests_per_run": 32,
        "measured_requests_total": len(measured_requests),
        "ttft_ms": {
            "mean": statistics.fmean(ttft) / 1000,
            "p50": percentile(ttft, 0.50) / 1000,
            "p95": percentile(ttft, 0.95) / 1000,
        },
        "tpot_ms": {
            "mean": statistics.fmean(tpot) / 1000,
            "p50": percentile(tpot, 0.50) / 1000,
            "p95": percentile(tpot, 0.95) / 1000,
        },
        "prefill_tokens_per_second": total_prompt_tokens * 1_000_000 / sum(prefill),
        "decode_tokens_per_second": len(tpot) * 1_000_000 / sum(tpot),
        "demand": {
            "required_experts": required,
            "hits": hits,
            "misses": misses,
            "evictions": evictions,
            "cache_hit_rate": hits / required,
            "h2d_bytes": h2d_bytes,
            "demand_stall_us": demand_stall_us,
        },
        "eamc": eamc,
        "peak_process_vram_mib": peak_vram,
        "vram_sample_sources": [record[1] for record in peak_records],
        "vram_10g_gate": peak_vram <= 10240,
        "vram_9g_stability_target": peak_vram <= 9216,
        "output_token_sha256": output_digest(request_files),
        "per_run_output_token_sha256": run_output_digests,
    }
    if not summary["vram_10g_gate"]:
        raise RuntimeError(f"10 GiB VRAM gate failed: {peak_vram} MiB")
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        f"mode: {mode}",
        "model: Qwen3.6-35B-A3B-UD-Q4_K_M",
        "requests: 64 history + 32 measured per run, 3 independent runs",
        "shape: pp1024 + tg256, context=2048, n_batch=2048, n_ubatch=512, decode_batch=1",
        "cache: s32 per layer per bank, 2 banks, expert cache approximately 4666 MiB",
        f"peak process VRAM: {peak_vram} MiB (10 GiB gate: PASS; 9 GiB target: "
        f"{'PASS' if summary['vram_9g_stability_target'] else 'FAIL'})",
        "",
        "performance over 96 measured requests:",
        f"  prefill: {summary['prefill_tokens_per_second']:.3f} tok/s",
        f"  decode:  {summary['decode_tokens_per_second']:.3f} tok/s",
        f"  TTFT:    mean={summary['ttft_ms']['mean']:.3f} ms "
        f"p50={summary['ttft_ms']['p50']:.3f} ms p95={summary['ttft_ms']['p95']:.3f} ms",
        f"  TPOT:    mean={summary['tpot_ms']['mean']:.3f} ms "
        f"p50={summary['tpot_ms']['p50']:.3f} ms p95={summary['tpot_ms']['p95']:.3f} ms",
        "",
        "measured demand-cache accounting:",
        f"  required={required} hits={hits} misses={misses} evictions={evictions}",
        f"  hit rate={100 * hits / required:.3f}%",
        f"  H2D={h2d_bytes / (1024 ** 3):.3f} GiB demand_stall={demand_stall_us / 1_000_000:.3f} s",
    ]
    if eamc is not None:
        lines.extend(["", "measured decode EAMC accounting:"])
        lines.append(
            f"  observations={eamc['decode_observations']} queries={eamc['corpus_queries']} "
            f"appends={eamc['corpus_appends']} replacements={eamc['similar_replacements']} "
            f"victim selections={eamc['victim_selections']}"
        )
        if eamc["prefetch_prediction_candidates"]:
            precision = eamc["prefetch_prediction_true_positives"] / eamc["prefetch_prediction_candidates"]
            recall = eamc["prefetch_prediction_true_positives"] / eamc["prefetch_demand_experts"]
            transfer_precision = (eamc["prefetch_hits"] / eamc["prefetch_submitted"]
                                  if eamc["prefetch_submitted"] else 0)
            lines.append(
                f"  prediction precision={100 * precision:.3f}% recall={100 * recall:.3f}%"
            )
            lines.append(
                f"  prefetch submitted={eamc['prefetch_submitted']} hits={eamc['prefetch_hits']} "
                f"transfer precision={100 * transfer_precision:.3f}%"
            )
            lines.append(
                f"  predictive H2D={eamc['prefetch_h2d_bytes'] / (1024 ** 3):.3f} GiB "
                f"useful={eamc['prefetch_useful_bytes'] / (1024 ** 3):.3f} GiB "
                f"wasted={eamc['prefetch_wasted_bytes'] / (1024 ** 3):.3f} GiB"
            )
    lines.extend(["", f"output token SHA-256: {summary['output_token_sha256']}"])
    (root / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
