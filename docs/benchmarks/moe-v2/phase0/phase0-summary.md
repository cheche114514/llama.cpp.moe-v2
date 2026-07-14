# Phase 0 Stock Baseline Summary

- Upstream commit: `14d3ba45f3369e75a308212399cfada5d349883b`
- Configure: 1m45.721s
- Build: 681/681 targets in 1m49.273s, Release CUDA sm_89
- Tests: 45/45 passed after documented reruns
- pp512 tok/s: `mean=5130.822847 median=5113.65 stddev=32.335429 variance=1045.5799686140408 cv_percent=0.6302191668711885 samples=5113.65,5110.7,5168.12`
- tg128 tok/s: `mean=157.73014 median=159.103 stddev=2.713471 variance=7.362924867841001 cv_percent=1.7203249803747083 samples=154.605,159.482,159.103`
- CLI throughput samples (tok/s): `prompt=128.4 generation=147.0;prompt=128.9 generation=147.1;prompt=128.0 generation=147.3`
- CLI wall samples: `0m6.526s,0m6.524s,0m6.463s`
- CLI deterministic content: PASS (canonical byte comparison)
- Golden logits: saved with checksums in `stock-golden-sha256.txt`
- GPU contention: boundary snapshots only; both recorded 0% utilization
- GPU-after caveat: this run used a delayed recovery snapshot after the old raw comparison failed
- Cache state: golden first access is page-cache-unclassified; benchmark and CLI are warm
- Cold-cache claim: none; the shared host page cache was not dropped
