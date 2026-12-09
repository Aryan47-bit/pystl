# pystl

[![PyPI version](https://img.shields.io/pypi/v/pystl-cpp.svg)](https://pypi.org/project/pystl-cpp/)
[![Python versions](https://img.shields.io/pypi/pyversions/pystl-cpp.svg)](https://pypi.org/project/pystl-cpp/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

High-performance C++17 STL and flat hash containers for Python, built with **nanobind**, **OpenMP**, and zero-copy **NumPy** interop. Published on PyPI as **`pystl-cpp`** (`import pystl`).

`pystl` reduces `PyObject*` memory overhead and Python-to-C++ FFI loop costs by storing contiguous 32-bit primitives (`int32`) in C++ memory and exposing batch, multi-threaded operations directly over NumPy buffers.

---

## Features

- **`pystl.vector`**: Contiguous `std::vector<int>` wrapper with zero-copy NumPy views (`to_numpy`), `memcpy` bulk ingestion (`from_numpy`), parallel 4-pass radix sort (`sort`), and OpenMP reductions (`sum`, `min`, `max`, `add_scalar`, `fill`).
- **`pystl.map`**: Balanced Red-Black tree (`std::map<int, int>`) supporting $O(\log N)$ ordered range queries (`lower_bound`, `upper_bound`), OpenMP batch queries (`lower_bound_batch`), and contiguous sorted NumPy export (`keys_array`).
- **`pystl.unordered_map`**: Cache-local, open-addressing flat hash table powered by Martin Ankerl's `robin_hood::unordered_map`, featuring bucket pre-allocation (`reserve`), parallel Map-Reduce bulk ingestion (`bulk_update`), and OpenMP batch lookups (`bulk_get`).
- **GIL-Aware Execution**: Releases the Python GIL (`nb::gil_scoped_release`) for large workloads while avoiding thread-spawn overhead on small arrays.

---

## Installation

### From PyPI
```bash
pip install pystl-cpp
```

### Build from Source
Requires a C++17 compiler with OpenMP support (MSVC, GCC, or Clang), CMake $\ge$ 3.15, and Python $\ge$ 3.10.

```bash
git clone https://github.com/Aryan47-bit/pystl.git
cd pystl
pip install . --no-cache-dir
```

---

## Quickstart

```python
import numpy as np
import pystl

# 1. Contiguous Vector + Zero-Copy NumPy View
arr = np.arange(1_000_000, dtype=np.int32)
vec = pystl.vector()
vec.from_numpy(arr)          # Single C++ memcpy
vec.add_scalar(10)           # OpenMP parallel loop
vec.sort()                   # 4-pass parallel radix sort
view = vec.to_numpy()        # Zero-copy np.ndarray view over C++ memory

# 2. Ordered Red-Black Tree Map
omap = pystl.map()
keys = np.array([40, 10, 30, 20], dtype=np.int32)
vals = np.array([400, 100, 300, 200], dtype=np.int32)
omap.bulk_update(keys, vals)

print(omap.lower_bound(25))      # (30, 300)
sorted_keys = omap.keys_array()  # Contiguous sorted int32 NumPy array

# 3. Flat Robin Hood Unordered Map
umap = pystl.unordered_map()
umap.bulk_update(keys, vals)
queries = np.array([10, 30, 99], dtype=np.int32)
results = umap.bulk_get(queries, default_val=-1)  # array([100, 300, -1], dtype=int32)
```

---

## Benchmarks

### Benchmark Environment
- Python: `3.14.10` | CPU: `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` | OS: `Windows`

| Container | Operation | Python Baseline | `pystl` (C++) | Ratio |
| :--- | :--- | ---: | ---: | ---: |
| vector vs list | Build (1,000,000 ints, bulk) | 6.40 ms | 1.12 ms | **5.72x** |
| vector vs list | NumPy export (1,000,000, zero-copy) | 16.21 ms | 0.79 ms | **20.40x** |
| vector vs list | Peak RAM (1,000,000 ints) | 7.63 MB | 3.84 MB | **1.99x** |
| map vs bisect | 20k lower_bound queries (batch) | 6.09 ms | 0.91 ms | **6.72x** |
| map vs dict | Sorted keys to NumPy (200,000) | 29.61 ms | 6.45 ms | **4.59x** |
| unordered_map vs dict | Bulk build (500,000 pairs) | 50.05 ms | 12.83 ms | **3.90x** |
| unordered_map vs dict | 100k single-key lookups (FFI test) | 5.24 ms | 12.48 ms | **0.42x** |
| unordered_map vs dict | 100k batch lookups (bulk_get) | 5.46 ms | 0.38 ms | **14.24x** |
| unordered_map vs dict | Peak RAM (500,000 pairs) | 20.01 MB | 9.72 MB | **2.06x** |

---

## Shortcomings & Trade-offs

- **Per-Call FFI Boundary Overhead (`0.42x` on scalar loops):** Crossing the Python-to-C++ FFI boundary inside a Python `for` loop (such as `100k single-key lookups` at `12.48 ms` vs `5.24 ms` for native `dict`) incurs `PyObject*` boxing/unboxing and nanobind dispatch overhead on every iteration, whereas built-in `dict` and `list` execute inside dedicated CPython bytecode. `pystl` is designed for batch workflows (`bulk_get`, `bulk_update`, `lower_bound_batch`, `from_numpy`) that amortise FFI cost into a single call (`0.38 ms`, **14.24x** faster).
- **Fixed `int32` Value Domain:** All containers currently store signed 32-bit C++ `int` (`np.int32`) primitives rather than `int64`, `float64`, or arbitrary Python objects. Values outside $[-2^{31}, 2^{31}-1]$ will overflow, and input NumPy arrays must match `dtype=np.int32`.
- **Node Pointer Overhead in `pystl.map`:** Because `pystl.map` wraps `std::map` (a node-based Red-Black tree), each element allocates a separate heap node with tree pointers. While `lower_bound_batch` and `keys_array` outperform Python's `bisect` and `sorted(dict.keys())`, individual tree traversals have lower CPU cache locality than flat B-tree structures.
- **Zero-Copy Buffer Lifetime (`vector.to_numpy()`):** `to_numpy()` exposes a direct memory view into the underlying `std::vector` buffer without copying. Mutating operations that trigger reallocation (such as `append`, `resize`, or `reserve`) while an active NumPy view exists can invalidate that view's pointer.

---

## API Summary

| Container | Core Methods | Batch & NumPy Methods |
| :--- | :--- | :--- |
| `pystl.vector` | `append`, `get`, `set`, `size`, `resize`, `reserve`, `shrinkFit`, `sort`, `sum`, `min`, `max`, `fill`, `add_scalar` | `from_numpy(arr)`, `to_numpy()` |
| `pystl.map` | `set`, `get`, `erase`, `size`, `clear`, `lower_bound`, `upper_bound`, `keys`, `values`, `items` | `bulk_update(keys, vals)`, `lower_bound_batch(queries, not_found=-1)`, `keys_array()` |
| `pystl.unordered_map` | `set`, `get`, `erase`, `size`, `clear`, `reserve`, `keys`, `values`, `items` | `bulk_update(keys, vals)`, `bulk_get(keys, default_val=-1)`, `keys_array()` |

---

## Contributing

Contributions for additional STL containers (such as `unordered_set` or templated `int64`/`float64` variants) are welcome via pull requests.
