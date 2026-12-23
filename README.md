# pystl

[![PyPI version](https://img.shields.io/pypi/v/pystl-cpp.svg)](https://pypi.org/project/pystl-cpp/)
[![Python versions](https://img.shields.io/pypi/pyversions/pystl-cpp.svg)](https://pypi.org/project/pystl-cpp/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**High-performance C++17 STL and flat hash containers for Python — powered by `nanobind`, OpenMP, and zero-copy Buffer Protocol / NumPy interop.** Published on PyPI as **`pystl-cpp`** (`import pystl`).

`pystl` reduces `PyObject*` boxing overhead and Python-to-C++ FFI loop bottlenecks by storing unboxed, contiguous 32-bit integers (`int32`) in native C++ memory and executing multi-threaded batch operations directly over contiguous buffers—with **zero mandatory runtime dependencies**.

---

## Highlights

- **`pystl.vector`** — Contiguous `std::vector<int>` with **memory-safe zero-copy views** (`to_memoryview` and optional `to_numpy`), `memcpy` bulk ingestion (`from_numpy`) from any contiguous `int32` buffer (`array.array('i')`, `memoryview`, `numpy.ndarray`), **4-pass parallel radix sort** (`sort`), and OpenMP reductions (`sum`, `min`, `max`, `add_scalar`, `fill`).
- **`pystl.map`** — Balanced Red-Black tree (`std::map<int, int>`) offering $O(\log N)$ ordered range lookups (`lower_bound`, `upper_bound`), OpenMP batch queries (`lower_bound_batch`), and contiguous sorted array export (`keys_array`).
- **`pystl.unordered_map`** — Cache-local, open-addressing flat hash table backed by Martin Ankerl's `robin_hood::unordered_map`, featuring bucket pre-allocation (`reserve`), parallel Map-Reduce bulk ingestion (`bulk_update`), and OpenMP batch lookups (`bulk_get`).
- **Zero Mandatory Dependencies** — Installs and runs standalone using only the Python standard library (`array.array`, `memoryview`). NumPy is completely optional and only required if you call `to_numpy()` or NumPy-returning batch exports.
- **Pythonic Container Ergonomics** — Full support for native Python indexing, mutation, deletion, membership checks, and length queries (`len(c)`, `c[i]`, `c[i] = v`, `del c[i]`, `x in c`) alongside high-throughput batch APIs.
- **Smart GIL Management** — Automatically releases the Python GIL (`nb::gil_scoped_release`) on large arrays while avoiding thread-spawn overhead on small workloads.

---

## Installation

### Standalone (Zero Dependencies)
```bash
pip install pystl-cpp
```

### With Optional NumPy Support
```bash
pip install "pystl-cpp[numpy]"
```

Pre-built binary wheels are available on PyPI for **Windows (`x86_64`)**, **Linux (`manylinux_2_28`)**, and **macOS (`Apple Silicon / arm64`)** across **Python 3.10–3.14** — no C++ compiler required.

### Build from Source
Required only when developing locally or targeting an unsupported platform (needs a C++17 compiler with OpenMP support, CMake $\ge$ 3.15, and Python $\ge$ 3.10):

```bash
git clone [https://github.com/Aryan47-bit/pystl.git](https://github.com/Aryan47-bit/pystl.git)
cd pystl
pip install . --no-cache-dir
```

---

## Quickstart

### 1. Standalone Usage (Zero External Dependencies)
```python
import array
import pystl

# Contiguous Vector + Zero-Copy Python memoryview
buf = array.array("i", [40, 10, 30, 20])
vec = pystl.vector()
vec.from_numpy(buf)          # Single C++ memcpy from any contiguous int32 buffer
vec.add_scalar(5)            # OpenMP parallel loop
vec.sort()                   # 4-pass parallel radix sort

mv = vec.to_memoryview()     # Zero-copy native Python memoryview
print(list(mv))              # [15, 25, 35, 45]
mv.release()                 # Release view lock before resizing/appending

# Ordered & Unordered Maps with standard library array.array
keys = array.array("i", [40, 10, 30, 20])
vals = array.array("i", [400, 100, 300, 200])

omap = pystl.map()
omap.bulk_update(keys, vals)
print(omap.lower_bound(25))  # (30, 300)

umap = pystl.unordered_map()
umap.bulk_update(keys, vals)
print(umap[30])              # 300
```

### 2. Optional NumPy Interop
```python
import numpy as np
import pystl

arr = np.arange(1_000_000, dtype=np.int32)
vec = pystl.vector()
vec.from_numpy(arr)          # Single C++ memcpy
vec.sort()                   # 4-pass parallel radix sort
view = vec.to_numpy()        # Zero-copy np.ndarray view over C++ memory

umap = pystl.unordered_map()
keys = np.array([10, 20, 30], dtype=np.int32)
vals = np.array([100, 200, 300], dtype=np.int32)
umap.bulk_update(keys, vals)
results = umap.bulk_get(np.array([10, 30, 99], dtype=np.int32), default_val=-1)
```

---

## Benchmarks

> **Environment:** Python `3.14.10` · CPU: `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` · OS: `Windows`

| Container | Operation | Python Baseline | `pystl` (C++) | Speedup / Savings |
| :--- | :--- | ---: | ---: | ---: |
| `vector` vs `list` | Build (`1,000,000` ints, bulk) | 6.40 ms | **1.12 ms** | **5.72x faster** |
| `vector` vs `list` | NumPy export (`1,000,000`, zero-copy) | 16.21 ms | **0.79 ms** | **20.40x faster** |
| `vector` vs `list` | Peak Container RAM (`1,000,000` ints)\* | 7.63 MB | **3.84 MB** | **1.99x smaller** |
| `map` vs `bisect` | `20k` `lower_bound` queries (batch) | 6.09 ms | **0.91 ms** | **6.72x faster** |
| `map` vs `dict` | Sorted keys to NumPy (`200,000`) | 29.61 ms | **6.45 ms** | **4.59x faster** |
| `unordered_map` vs `dict` | Bulk build (`500,000` pairs) | 50.05 ms | **12.83 ms** | **3.90x faster** |
| `unordered_map` vs `dict` | `100k` single-key lookups (FFI loop) | **5.24 ms** | 12.48 ms | 0.42x *(use batch)* |
| `unordered_map` vs `dict` | `100k` batch lookups (`bulk_get`) | 5.46 ms | **0.38 ms** | **14.24x faster** |
| `unordered_map` vs `dict` | Peak RAM (`500,000` pairs) | 20.01 MB | **9.72 MB** | **2.06x smaller** |

*\*Measured via subprocess RSS delta (`psutil`) after pre-allocating `keys = list(range(N))`: Python's `list` reflects only its 8-byte pointer array (`~7.63 MB`), excluding `~28 MB` of `PyLongObject` instances (`~36 MB` total), whereas `pystl.vector` stores unboxed 32-bit integers contiguously at 4 bytes/element.*

---

## Design Trade-offs & Safety Guarantees

- **Batch Over Scalar Loops (`0.42x`–`0.47x` on Python `for`-loops):** Crossing the Python-to-C++ FFI boundary inside a Python loop (`100k` single-key lookups at `~12.5 ms` vs `~5.2–5.9 ms` for native `dict`) incurs `PyObject*` boxing/unboxing on every step. Always prefer batch methods (`bulk_get`, `bulk_update`, `lower_bound_batch`, `from_numpy`) to amortize FFI overhead into a single call (`0.38 ms`, **14.24x** faster).
- **Active-View Memory Guardrail (`to_memoryview()` / `to_numpy()`):** Both `to_memoryview()` and `to_numpy()` return direct, zero-copy views over the underlying `std::vector` buffer. To ensure memory safety and prevent dangling pointers, `pystl.vector` tracks active views via an atomic reference counter and raises a `RuntimeError` if any reallocating or size-changing operation (`append`, `resize`, `reserve`, `shrink_to_fit`, `from_numpy`, `del vec[i]`) is called while a view is still alive (`mv.release()` or `del view` unlocks the vector).
- **Fixed `int32` Primitive Domain:** Containers currently store signed 32-bit C++ `int` (`int32`) values rather than `int64`, `float64`, or arbitrary Python objects. Values outside $[-2^{31}, 2^{31}-1]$ will overflow, and input buffers must be contiguous 32-bit signed integers (`array.array('i')`, `memoryview`, or `dtype=np.int32`).
- **Node Allocation in `pystl.map`:** Because `pystl.map` wraps `std::map` (a node-based Red-Black tree), each entry allocates a separate heap node with tree pointers. While `lower_bound_batch` and `keys_array` substantially outperform `bisect` and `sorted(dict.keys())`, node pointers have lower cache locality than flat B-trees.

---

## API Reference

| Container | Python Dunders | Core Methods | Batch & Buffer Methods |
| :--- | :--- | :--- | :--- |
| **`pystl.vector`** | `len(v)`, `v[i]`, `v[i] = x`, `del v[i]`, `x in v`, `iter(v)` | `append`, `get`, `set`, `size`, `resize`, `reserve`, `shrink_to_fit`, `sort`, `sum`, `min`, `max`, `fill`, `add_scalar` | `from_numpy(buf)`, `to_memoryview()`, `to_numpy()` |
| **`pystl.map`** | `len(m)`, `m[k]`, `m[k] = v`, `del m[k]`, `k in m` | `set`, `get`, `erase`, `size`, `clear`, `lower_bound`, `upper_bound`, `keys`, `values`, `items` | `bulk_update(keys, vals)`, `lower_bound_batch(queries, not_found=-1)`, `keys_array()` |
| **`pystl.unordered_map`** | `len(u)`, `u[k]`, `u[k] = v`, `del u[k]`, `k in u` | `set`, `get`, `erase`, `size`, `clear`, `reserve`, `keys`, `values`, `items` | `bulk_update(keys, vals)`, `bulk_get(keys, default_val=-1)`, `keys_array()` |

---

## Contributing

Contributions for additional STL containers (such as `unordered_set` or templated `int64`/`float64` variants) are welcome via pull requests.