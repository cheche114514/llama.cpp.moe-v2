# Phase 3 Reproduction

Phase 3 validates full-resident static GPU expert slots and an explicit page
table. It performs no runtime demand I/O or eviction.

Run inside `llama-moe-v2-dev` from `/workspace`:

```sh
scripts/moe-v2/phase3-build.sh
scripts/moe-v2/phase3-test.sh
scripts/moe-v2/phase3-sanitize.sh
scripts/moe-v2/phase3-compute-sanitize.sh
scripts/moe-v2/phase3-run.sh
scripts/moe-v2/phase3-finalize.sh
scripts/moe-v2/phase3-audit.sh
```

The generated expert store remains in the ignored `build-phase2-data/`
directory and is validated against the exact target GGUF before slot upload.
The committed evidence contains commands, complete output, target golden
artifacts, checksums, sanitizer output, and the disabled-path benchmark.
