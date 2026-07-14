# Phase 0 Reproduction

All commands in this directory are for upstream commit
`14d3ba45f3369e75a308212399cfada5d349883b` and the Stock source tree. The
original model is used. The v1 `.moe.gguf` file is never used for Stock results.

## Container

The initial development container was created from image ID
`sha256:a33d1602aab3aa7740698f87726dd80bbaba66aee4a797d60137d137d631cfa1`
and pinned to host GPU index 1:

```sh
docker run -d \
    --name llama-moe-v2-dev \
    --gpus '"device=1"' \
    --user 1028:1030 \
    --ulimit memlock=-1:-1 \
    -e HOME=/tmp \
    -e CCACHE_DIR=/workspace/build-v2-ccache \
    -e CMAKE_BUILD_PARALLEL_LEVEL=32 \
    -v /home/haozhe.lou/llama.cpp.moe-v2:/workspace:rw \
    -v '/home/haozhe.lou/llama.cpp offloading:/inputs:ro' \
    -v /home/haozhe.lou/models:/models:ro \
    -w /workspace \
    llama-cpp-offload:dev-cuda12.8 \
    sleep infinity
```

The initial CTest run established that this image lacked Git LFS. The fixed
development image is built once from the recorded base image:

```sh
docker build \
    --file /home/haozhe.lou/llama.cpp.moe-v2/.devops/moe-v2.Dockerfile \
    --tag llama-moe-v2-dev:cuda12.8-phase0 \
    /home/haozhe.lou/llama.cpp.moe-v2/.devops
```

The derived image adds only reproducible development and test utilities. It
does not copy or build the source tree. Its final image ID and recreated
container ID are recorded in `environment.txt` after the rebuild.

Host GPU indices are not stable identifiers. The captured GPU UUID and PCI
address in `environment.txt` are authoritative for this run.

## Environment and model identity

```sh
docker exec \
    -e PHASE0_CONTAINER_ID=2653f132afe1434e1fdf367a0b45fe5bd632753ca88d8bf5466293be66413e9b \
    -e PHASE0_IMAGE_ID=sha256:0fec1dff21d554c02573be65f48ebb302c36fbd4a0b67c7217573b2c2ee1a853 \
    -e PHASE0_IMAGE_LABEL=llama-moe-v2-dev:cuda12.8-phase0 \
    llama-moe-v2-dev \
    scripts/moe-v2/phase0-capture-env.sh

docker exec llama-moe-v2-dev bash -lc \
    'sha256sum /models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
                   /models/Qwen3.6-35B-A3B-UD-Q4_K_M.moe.gguf \
     | tee docs/benchmarks/moe-v2/phase0/model-sha256.txt'
```

## Stock build

```sh
docker exec llama-moe-v2-dev scripts/moe-v2/phase0-build-stock.sh
```

The script records the expanded configure and build commands separately from
their full output. It builds only for CUDA compute capability 8.9 and disables
host-native code generation so later binaries use the same explicit build
contract.

## Stock tests

```sh
docker exec llama-moe-v2-dev scripts/moe-v2/phase0-test-stock.sh
```

This runs the upstream `main` CTest label serially with the container's only
visible CUDA device. Tests that require their documented model fixture retain
network access. A reduced offline test set is diagnostic only and does not pass
the Phase 0 gate.

The first run exposed a missing Git LFS dependency and showed that the complete
backend operation matrix needs more than 900 seconds on this host. The original
output is retained as `ctest-output-attempt1.txt`. After rebuilding the fixed
development image, rerun both unchanged tests with:

```sh
docker exec llama-moe-v2-dev \
    scripts/moe-v2/phase0-rerun-failed-tests.sh
```

The backend operation test content is not filtered; only its per-test timeout
is raised to 3600 seconds.

## Stock model verification and benchmarks

After all tests pass and the GPU is idle, run:

```sh
docker exec llama-moe-v2-dev scripts/moe-v2/phase0-run-stock.sh
```

If all required raw files and both GPU snapshots already exist but final
evidence generation was interrupted, rerun only the idempotent finalizer:

```sh
docker exec llama-moe-v2-dev scripts/moe-v2/phase0-finalize-stock.sh
```

The script uses `n_batch=2048` and `n_ubatch=512`. It must not be changed to an
ubatch of 1. It saves:

- Final-logit golden artifacts from a fixed prompt forward pass
- Three warm `llama-bench` samples for pp512 and tg128 in JSON
- Three independent fixed-seed, greedy, 64-token CLI requests
- Byte-level determinism evidence for generated text
- GPU state before and after the measurements

`llama-bench` is a synthetic compute benchmark and is not reported as TTFT or
request TPOT. CLI timing is retained as Stock request evidence, but a dedicated
request harness is still required before final cross-policy TTFT/TPOT claims.

The CLI prints a measured Prompt/Generation throughput line to stdout, so raw
stdout is expected to differ slightly between runs. The finalizer preserves all
raw files, verifies that each contains exactly one such line, removes only that
line into a separate canonical file, and compares the canonical files byte for
byte. It does not filter generated tokens or other program output.

## Recorded result

- Configure completed in 1m45.721s; all 681 build targets completed in
  1m49.273s.
- The initial CTest pass completed 43 of 45 tests. The tokenizer fixture failed
  because Git LFS content was absent, and the unfiltered backend operation
  matrix reached its 900-second timeout.
- After installing Git LFS, the unchanged tokenizer test passed in 6.32s. The
  complete backend matrix passed in 1451.44s with only its timeout raised to
  3600 seconds. The merged gate is therefore 45/45, not a one-shot 45/45 run.
- The pp512 mean is 5130.822847 tok/s with 32.335429 tok/s standard deviation.
- The tg128 mean is 157.730140 tok/s with 2.713471 tok/s standard deviation.
- All three canonical CLI outputs have SHA-256
  `ddb48576e9b29a71d55f5523edd11c147ad619ce21db68268973ccf2dbfdef92`.
- The before and after GPU snapshots both show 0% utilization and the same
  memory use. In this run, however, the after snapshot was recovered about
  9 minutes 33 seconds after run 3 because the old script stopped at its raw
  stdout comparison. It is boundary evidence only and does not prove absence
  of contention throughout the measurement interval.

Exact samples, variance, commands, model and logits hashes, environment state,
and unmodified logs are stored beside this README. `phase0-summary.md` is the
compact generated index into those records.

## Cache-state terminology

Phase 0 does not globally drop the host page cache on this shared server. The
first model run is therefore reported as `page-cache-unclassified`, not cold.
Runs after an explicit warmup are reported as warm. A physical cold-storage
claim requires a separate, controlled experiment in Phase 10.
