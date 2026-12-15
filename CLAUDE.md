# Notes for Claude sessions

## Headless Blender runs: always under the watchdog

Run tests, probes and scratch diagnostics through `tools/run_headless.py`. Don't call `Blender -b` directly:

```bash
python3 tools/run_headless.py tests/test_iges.py
python3 tools/run_headless.py --max-mem 4G --timeout 300 /path/to/scratch/diag.py -- file.igs
python3 tools/run_headless.py --blend scene.blend tools/bench.py
python3 tools/run_headless.py --cmd python3 some_numpy_script.py
```

On a mistake, a run can fill the Mac's memory within a minute, for example a curve sampled per span (hundreds of spans after a refit) fed into an all-pairs `L[:, None] - D[None]` distance. That froze the machine at 74 GB on 2026-12-11. The wrapper kills the whole process tree past `--max-mem` (default 8G, `NURBS_TEST_MAX_MEM`; the full `tests/test_headless.py` peaks near 3 GB with the 0.17.0 kernel, but near 9.5 GB with an older kernel that leaks every tessellation, so update the kernel or pass `--max-mem 12G`) or `--timeout` (default 900 s, `NURBS_TEST_TIMEOUT`). It prints a `WATCHDOG:` line, so include `WATCHDOG` in any `grep` filter, and it exits 125 (memory) or 124 (time). A Python exception in the script exits 1. The last line, `watchdog: peak …`, gives the run's peak memory.

- Give a run that legitimately needs more its own limit (`--max-mem 16G`). Don't raise the default.
- After a timeout or a kill, find the cause before running again, and never start a second copy while one is still running.
- In tests and diagnostics, sample a fixed number of points per curve (not per span), and measure distances point by point (`curvetools._seg_dist`), with a KD-tree or in chunks, never with one N×M broadcast.
