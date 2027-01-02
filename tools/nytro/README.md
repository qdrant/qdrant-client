# Optional local Nytro distance kernels

This is an experimental opt-in companion to the Phase 1 NumPy chunk path in PR #1900. It adds only fixed-shape elementwise absolute and squared difference kernels. NumPy retains row reduction and square root. No sparse path, installed dependency, or built extension is included. `QDRANT_LOCAL_NYTRO_DISTANCE=1` enables dispatch; the default keeps the normal NumPy path.

## Local build

Nytro's documented Windows workflow uses WSL. This repository does not provide a native Windows installer or CI wheel for the optional extension. In a supported Linux or WSL environment, install and verify Nytro 3.1.0 and a C compiler in an isolated environment, then run from the repository root:

```bash
nytro verify tools/nytro/_nytro_distance_native.py --out-dir /tmp/qdrant-nytro-build
nytro build tools/nytro/_nytro_distance_native.py --backend c --out-dir /tmp/qdrant-nytro-build
nytro-check /tmp/qdrant-nytro-build/_nytro_distance_native.pyrcert \
  --pyvir /tmp/qdrant-nytro-build/_nytro_distance_native.pyvir
```

Copy the generated extension module for the current Python ABI and platform from the build output to `qdrant_client/local/` with the name `_nytro_distance_native` (preserving its extension suffix). Keep the extension local; do not commit it. Build output names can vary by Nytro version, so confirm the actual emitted filenames before copying. The adapter checks the kernel's returned element count and uses the ordinary NumPy path if the extension is absent or rejects a call.

Run the local distance tests with the repository's normal test environment:

```bash
python -m pytest qdrant_client/local/tests/test_dense_distance_buffer.py
```

## Evidence and limits

The C11 kernel source is the previously tested elementwise version; reductions stay in NumPy to match the existing row reduction behavior. The original prototype's Nytro 3.1.0 run internally checked 10 obligations with PyVIR and witnesses. This does not establish external SMT replay, machine-code validation, or a proof of the Python adapter.

The inherited public measurements are historical results from prototype revision `b8069bf3`, not measurements of this stacked PR or the current adapter. On WSL2 / Ryzen 5 5600H / Python 3.14.4 / NumPy 2.5.5 / GCC 15.2 / Nytro 3.1.0, the prototype reported Manhattan 7.601 ms baseline, 2.789 ms Phase 1 and 2.066 ms Nytro; Euclid 8.058 ms, 2.760 ms and 2.211 ms. Each candidate had 20 warm samples; the sampled responses were byte-identical. This single-caller sample does not support tail claims, and traced allocation is not RSS. It is not a benchmark result for this PR.

The adapter checks `np.geterr()` and uses NumPy whenever `over`, `under`, or `invalid` is not set to `ignore`, so NumPy warnings, callbacks, and exceptions retain their existing behavior. NumPy's default `over="warn"` and `invalid="warn"` settings therefore select the NumPy path even when the environment switch is enabled. To opt into the native kernel, callers must scope the intended policy locally around the distance call, for example `with np.errstate(over="ignore", under="ignore", invalid="ignore"):`. This does not change process-wide NumPy settings. Deployment compatibility, concurrency behavior, and workload-wide benefit are not established.

Before commercial use or trial, review the [Nytro license](https://github.com/openlumeo/nytro/blob/main/LICENSE); the project guide says commercial activity needs prior written permission and a separate commercial license.

Disable `QDRANT_LOCAL_NYTRO_DISTANCE` on any parity mismatch, checker failure, unsupported platform, extension load failure that does not fall back, or repeated public regression beyond measurement noise. Removing the adapter and opt-in branch restores the Phase 1 NumPy path.
