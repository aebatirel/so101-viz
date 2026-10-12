# Vendored scikit-fmm C++ core

These sources are copied **verbatim** from scikit-fmm to give the Rust solver
exact Fast Marching Method parity with the Python planner.

- Upstream: https://github.com/scikit-fmm/scikit-fmm
- Tag: `2025.06.23` (matches the installed `scikit-fmm==2025.6.23` wheel that the
  Python side uses, via its `cfmm`/`pheap` extensions).
- Files: `heap.{h,cpp}`, `base_marcher.{h,cpp}`, `distance_marcher.{h,cpp}`,
  `travel_time_marcher.{h,cpp}` (the pure-algorithm core; no Python/numpy deps).
- `shim.cpp` is local (BSD-3-compatible) and exposes `arm4r_travel_time(...)`, a
  plain-C entry point replicating `skfmm.pfmm.travel_time` with `speed = 1`,
  `self_test = false`, `narrow = 0`, `periodic = false`.
- License: BSD-3-Clause (see `LICENSE.txt`), © the scikit-fmm authors.

Do not edit the vendored files; re-fetch from the tag to update.
