# Xing4.1-Flash compatibility scaffolding (CPU-tested)

This directory is a clean-room, host-only Xing4.1-Flash compatibility scaffold staged from the
isolated CPU port workspace. It contains:

- `arch_xing41.{hpp,cpp}` — config parsing/serialization, IndexShare scheduler and KV layout helpers.
- `vram_planner.{hpp,cpp}` — pure-arithmetic VRAM planner (IQ2_S / IQ3_S / MXFP4 / FP8, TP 2/3/4/6/8).
- `tests/` — CPU-only host unit tests for the architecture module, IndexShare scheduler, planner and
  chat template framing.
- `tools/xing41_vram_plan.cpp` — CPU-only CLI wrapper around the planner.

**Status: compatibility scaffolding / CPU-tested only. No live Xing4.1-Flash weights have been loaded or
verified against this scaffold yet (live weight verification pending).** No device queries, SYCL kernels
or GPU code are included. Run `./run_tests.sh` (CPU only, `nice -n 10`) to reproduce the host tests.
