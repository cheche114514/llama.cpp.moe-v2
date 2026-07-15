# Phase 2 Reproduction

Phase 2 implements a strict, physically aligned expert store and ordinary-DRAM
HostRamStore. It does not change inference tensor placement.

Run inside `llama-moe-v2-dev` from `/workspace`:

```sh
scripts/moe-v2/phase2-build.sh
scripts/moe-v2/phase2-test.sh
scripts/moe-v2/phase2-sanitize.sh
scripts/moe-v2/phase2-repack.sh
scripts/moe-v2/phase2-run.sh
scripts/moe-v2/phase2-finalize.sh
scripts/moe-v2/phase2-audit.sh
```

The approximately 19 GB generated `.moev2` store remains under the ignored
`build-phase2-data/` directory. This evidence directory records its command,
format summary, file SHA-256, resource use, direct-I/O verification, source
round-trip result, and the inference regression gates without committing a
second copy of model data.

`fault-test-rerun-*` records the final incremental build and unit rerun after
adding the explicit zero-layer rejection case required by the Phase 2 gate.
