# References and Disclosures

This document lists the material and tooling used while preparing this
submission for the 2026 Autumn Qiyuan AI Competition (track 1, task 2).

## Third-party material

- **NineToothed upstream repository** (`InfiniTensor/ninetoothed`), local HEAD
  `4295e9c` (`Add AscendC baseline support (#265)`). The LICM pass builds on the
  existing SSA infrastructure (`compiler/passes.py`, `compiler/effects.py`,
  `ir/ssa.py`, `backends/emitters/ssa.py`). No external operator templates or
  kernels were copied.
- **ntops.lab** (`InfiniTensor/ntops.lab`) is the operator library named by the
  competition. Local symbolic analysis used the tiled-reduction / row-reduction
  operator patterns already present in the upstream test suite
  (`tests/test_tiled_reduction_loops.py`,
  `tests/test_row_reductions.py`). The rented MetaX C500 container had no
  Triton runtime, so no ntops.lab GPU run was performed; this is stated in the
  benchmark report.
- **Python standard library** (`time.perf_counter`, `statistics.median`) and
  the repository's own `compiler/benchmark.py` timing helpers informed the
  benchmark design.

## AI assistance

- An AI coding assistant (DeepSeek Harness, Hy model) helped with repository
  exploration, drafting of the LICM implementation and the emitter
  integration, the benchmark script, and the test cases. All reported numbers
  come from executing the included scripts on the local host; the assistant did
  not fabricate measurements.
- The assistant also helped draft this disclosure and the pull-request text.

## Measurement caveats

- The local host has an NVIDIA RTX 4070 Laptop GPU, but no Triton wheel is
  available for Windows and the repository test environment depends on PyTorch,
  which is likewise absent. Tests were run with a minimal Triton import stub
  and a copied test directory; the stub does not participate in source
  generation or in any reported measurement.
- Generated Triton **source** was produced by NineToothed's own SSA emitter and
  counts are real. **GPU kernel latency (`do_bench`) was not measured.**
- The `perf_counter` comparison in `examples/licm_benchmark.py` is a
  pure-Python simulation of an invariant expression inside versus outside a
  loop. It is labelled as CPU simulation and is not presented as GPU latency.
