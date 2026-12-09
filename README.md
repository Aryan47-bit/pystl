# pystl

Welcome to `pystl`. This is a project aimed at bringing high-performance C++ Standard Template Library (STL) and flat hash containers directly into Python.

Python's built-in `list` and `dict` are convenient, but they wrap every element in heavy `PyObject` headers and hide underlying memory management from the user. I built this extension using **nanobind**, **OpenMP**, and zero-copy **NumPy** interop to give Python developers direct access to contiguous memory layouts, strict capacity management, and multi-threaded C++ performance.

Currently implemented containers:
- **`pystl.vector`**: Contiguous `std::vector<int>` with OpenMP parallel reductions and 4-pass radix sort.
- **`pystl.map`**: Balanced Red-Black tree (`std::map<int, int>`) for $O(\log N)$ ordered range queries (`lower_bound`, `upper_bound`).
- **`pystl.unordered_map`**: Cache-local flat hash table powered by Martin Ankerl's `robin_hood::unordered_map` with parallel Map-Reduce ingestion and batch lookups.

---

## Features

### 1. `pystl.vector`
* **Hardware-Accelerated Vectorization:** Bulk operations (`fill`, `add_scalar`, `sum`, `min`, `max`) are parallelized across all available CPU cores using OpenMP while releasing the Python GIL.
* **Zero-Copy NumPy Integration:** `to_numpy()` exposes the raw C++ buffer directly as a NumPy `ndarray` without duplicating memory, and `from_numpy()` ingests contiguous arrays via a single `std::memcpy`.
* **$O(N)$ Parallel Radix Sort:** Replaces standard comparison sorting with a custom 4-pass parallel Radix algorithm to crush large integer datasets.
* **Native Python Syntax & Capacity Control:** Supports bracket indexing (`vec[0] = 6`), bounds checking, `capacity()`, `reserve()`, and `shrinkFit()`.

### 2. `pystl.map` (Ordered Red-Black Tree)
* **$O(\log N)$ Range Queries:** Exposes `lower_bound`, `upper_bound`, and OpenMP-accelerated `lower_bound_batch` for fast closest-key lookups without sorting overhead.
* **Fast Ordered Extraction:** `keys_array()` sweeps the balanced tree in $O(N)$ and hands ownership of a contiguous `int32` buffer directly to NumPy via a custom nanobind memory capsule.
* **Bulk Ingestion:** `bulk_update(keys, vals)` ingests NumPy arrays with the GIL released.

### 3. `pystl.unordered_map` (Robin Hood Flat Hash Table)
* **Open-Addressing Cache Locality:** Uses `robin_hood::unordered_map` instead of `std::unordered_map` to eliminate linked-list heap chasing and keep probes inside L1/L2 CPU cache.
* **Zero-Rehash Pre-allocation:** Exposes `reserve()` and automatically pre-sizes buckets during `bulk_update` to eliminate $O(N)$ rehashing pauses.
* **Batch Lookups & Parallel Ingestion:** `bulk_get(keys, default_val=-1)` probes keys in parallel across OpenMP threads in a single FFI call, while `bulk_update` uses a thread-local Map-Reduce strategy for large arrays.

---

## Installation

To build this project, you will need a C++17 (or newer) compiler with OpenMP support (such as MSVC, GCC, or Clang) and CMake installed on your system.

Clone this repository, navigate to the folder, and run:

```bash
pip install .
```

If you are actively developing and want to force a clean rebuild without pip using a cached version, run:

```bash
pip install . --no-cache-dir --force-reinstall
```

---

## Quickstart

```python
import numpy as np
import pystl

# 1. Contiguous Vector + Zero-Copy NumPy View
arr = np.arange(1_000_000, dtype=np.int32)
vec = pystl.vector()
vec.from_numpy(arr)              # Single C++ memcpy
vec.add_scalar(10)               # OpenMP parallel loop
vec.sort()                       # 4-pass parallel radix sort
view = vec.to_numpy()            # Zero-copy np.ndarray view over C++ memory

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
- **Python:** `3.14.10`
- **CPU:** `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`
- **OS:** `Windows`

```text
+-----------------------+------------------------------------+-----------------+--------------+--------+
| Container             | Operation                          | Python Baseline | pystl (C++)  | Ratio  |
+-----------------------+------------------------------------+-----------------+--------------+--------+
| vector vs list        | Build (1,000,000 ints, bulk)       |         7.74 ms |      2.23 ms |  3.47x |
| vector vs list        | NumPy export (1,000,000, zero-copy)|        66.36 ms |      1.93 ms | 34.41x |
| vector vs list        | Peak RAM (1,000,000 ints)          |         7.63 MB |      3.84 MB |  1.99x |
| map vs bisect         | 20k lower_bound queries (batch)    |        12.23 ms |      3.81 ms |  3.21x |
| map vs dict           | Sorted keys to NumPy (200,000)     |        58.27 ms |     10.81 ms |  5.39x |
| unordered_map vs dict | Bulk build (500,000 pairs)         |        81.16 ms |     21.87 ms |  3.71x |
| unordered_map vs dict | 100k single-key lookups (FFI test) |         9.39 ms |     18.92 ms |  0.50x |
| unordered_map vs dict | 100k batch lookups (bulk_get)      |         8.75 ms |      0.77 ms | 11.36x |
| unordered_map vs dict | Peak RAM (500,000 pairs)           |        20.01 MB |      9.65 MB |  2.07x |
+-----------------------+------------------------------------+-----------------+--------------+--------+
```

### Key Takeaways from the Benchmarks
* **Amortizing the FFI Boundary (`11.36x` vs `0.50x`):** Calling `cpp_umap[k]` 100,000 times inside a Python loop crosses the Python-to-C++ FFI boundary and boxes/unboxes `PyObject` wrappers on every iteration (`18.92 ms`), whereas Python's `dict` uses dedicated CPython bytecode. Passing a contiguous NumPy array to `bulk_get()` crosses the FFI boundary once and probes keys in parallel across OpenMP threads in **0.77 ms**.
* **Zero-Copy & Memory Density (`34.41x` export, `~2x` smaller RSS):** Storing raw 32-bit integers without per-element `PyObject` headers cuts peak process RSS roughly in half across both `vector` (`3.84 MB` vs `7.63 MB`) and `unordered_map` (`9.65 MB` vs `20.01 MB`).

---

## Contributing

If you want to help add more data structures (such as `unordered_set` or `priority_queue`) or expand dtype template support in the nanobind bindings, feel free to open a pull request.
