import bisect
import gc
import os
import platform
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import psutil

import pystl

try:
    from sortedcontainers import SortedDict
    HAS_SORTEDCONTAINERS = True
except ImportError:
    HAS_SORTEDCONTAINERS = False


def make_pystl_vector(data, np_data=None):
    v = pystl.vector()
    if np_data is not None and hasattr(v, "from_numpy"):
        v.from_numpy(np_data)
    else:
        if hasattr(v, "reserve"):
            v.reserve(len(data))
        for x in data:
            v.append(x)
    return v


def make_pystl_map(keys, vals, np_keys=None, np_vals=None):
    m = pystl.map()
    if np_keys is not None and np_vals is not None and hasattr(m, "bulk_update"):
        m.bulk_update(np_keys, np_vals)
    else:
        for k, v in zip(keys, vals):
            m[k] = v
    return m


def make_pystl_umap(keys, vals, np_keys=None, np_vals=None):
    u = pystl.unordered_map()
    if np_keys is not None and np_vals is not None and hasattr(u, "bulk_update"):
        u.bulk_update(np_keys, np_vals)
    else:
        for k, v in zip(keys, vals):
            u[k] = v
    return u


def verify_api():
    v = pystl.vector()
    for x in (10, 20, 30):
        v.append(x)

    assert len(v) == 3
    assert v[0] == 10 and v[-1] == 30
    v[-1] = 99
    assert 99 in v and 30 not in v
    del v[0]
    assert len(v) == 2 and v[0] == 20
    v.shrink_to_fit()

    view = v.to_numpy()
    assert np.array_equal(view, np.array([20, 99], dtype=np.int32))
    for op in (
        lambda: v.append(40),
        lambda: v.resize(5),
        lambda: v.reserve(10),
        lambda: v.shrink_to_fit(),
        lambda: v.from_numpy(np.array([1, 2], dtype=np.int32)),
        lambda: v.__delitem__(0),
    ):
        try:
            op()
            raise AssertionError("Expected RuntimeError while zero-copy view is active")
        except RuntimeError:
            pass

    del view
    gc.collect()
    v.append(40)
    v.shrink_to_fit()
    assert len(v) == 3 and v[-1] == 40

    for container in (pystl.map(), pystl.unordered_map()):
        container[10] = 100
        container[20] = 200
        assert len(container) == 2
        assert 10 in container and container[10] == 100
        del container[10]
        assert len(container) == 1 and 10 not in container


def bench_ms(fn, runs=5, warmup=1):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        gc.collect()
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def measure_rss_mb(kind, n):
    """Spawns a fresh Python process so OS allocator caching does not skew RAM."""
    out = subprocess.check_output(
        [sys.executable, __file__, "--mem-worker", kind, str(n)],
        text=True,
    )
    return float(out.strip())


def _mem_worker(kind, n):
    proc = psutil.Process(os.getpid())
    keys = list(range(n))
    random.Random(42).shuffle(keys)
    np_keys = np.array(keys, dtype=np.int32)
    gc.collect()
    rss_before = proc.memory_info().rss

    if kind == "py_list":
        obj = list(keys)
    elif kind == "pystl_vector":
        obj = make_pystl_vector(keys, np_keys)
    elif kind == "py_dict":
        obj = {k: k for k in keys}
    elif kind == "pystl_umap":
        obj = make_pystl_umap(keys, keys, np_keys, np_keys)
    elif kind == "pystl_map":
        obj = make_pystl_map(keys, keys, np_keys, np_keys)
    elif kind == "sorted_dict" and HAS_SORTEDCONTAINERS:
        obj = SortedDict((k, k) for k in keys)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    rss_after = proc.memory_info().rss
    _ = len(obj)
    print(f"{max(0.0, (rss_after - rss_before) / (1024 * 1024)):.2f}")


def run_all():
    verify_api()
    rng = random.Random(42)
    rows = []

    def record(category, op, py_ms, cpp_ms, unit="ms"):
        speedup = py_ms / cpp_ms if cpp_ms > 0 else float("inf")
        rows.append((category, op, f"{py_ms:.2f} {unit}", f"{cpp_ms:.2f} {unit}", f"{speedup:.2f}x"))

    # --- 1. VECTOR (N = 1,000,000) ---
    N_VEC = 1_000_000
    vec_data = list(range(N_VEC))
    vec_np = np.arange(N_VEC, dtype=np.int32)
    py_list = list(vec_data)
    cpp_vec = make_pystl_vector(vec_data, vec_np)

    record(
        "vector vs list",
        f"Build ({N_VEC:,} ints, bulk)",
        bench_ms(lambda: list(vec_data)),
        bench_ms(lambda: make_pystl_vector(vec_data, vec_np)),
    )
    if hasattr(cpp_vec, "to_numpy"):
        record(
            "vector vs list",
            f"NumPy export ({N_VEC:,}, zero-copy)",
            bench_ms(lambda: np.array(py_list, dtype=np.int32)),
            bench_ms(lambda: cpp_vec.to_numpy()),
        )
    record(
        "vector vs list",
        f"Peak Container RAM ({N_VEC:,} ints)*",
        measure_rss_mb("py_list", N_VEC),
        measure_rss_mb("pystl_vector", N_VEC),
        unit="MB",
    )

    # --- 2. MAP (N = 200,000 ordered keys) ---
    N_MAP = 200_000
    map_keys = list(range(N_MAP))
    rng.shuffle(map_keys)
    np_map_keys = np.array(map_keys, dtype=np.int32)

    queries = [rng.randint(0, N_MAP - 1) for _ in range(20_000)]
    np_queries = np.array(queries, dtype=np.int32)

    cpp_map = make_pystl_map(map_keys, map_keys, np_map_keys, np_map_keys)
    sorted_keys = sorted(map_keys)

    if hasattr(cpp_map, "lower_bound_batch"):
        record(
            "map vs bisect",
            "20k lower_bound queries (batch)",
            bench_ms(lambda: [bisect.bisect_left(sorted_keys, q) for q in queries]),
            bench_ms(lambda: cpp_map.lower_bound_batch(np_queries)),
        )
    else:
        record(
            "map vs bisect",
            "20k lower_bound queries (FFI loop)",
            bench_ms(lambda: [bisect.bisect_left(sorted_keys, q) for q in queries]),
            bench_ms(lambda: [cpp_map.lower_bound(q) for q in queries]),
        )

    if hasattr(cpp_map, "keys_array"):
        py_dict_small = {k: k for k in map_keys}
        record(
            "map vs dict",
            f"Sorted keys to NumPy ({N_MAP:,})",
            bench_ms(lambda: np.array(sorted(py_dict_small.keys()), dtype=np.int32)),
            bench_ms(lambda: cpp_map.keys_array()),
        )

    if HAS_SORTEDCONTAINERS:
        record(
            "map vs SortedDict",
            f"Bulk insert ({N_MAP:,} pairs)",
            bench_ms(lambda: SortedDict((k, k) for k in map_keys), runs=3),
            bench_ms(lambda: make_pystl_map(map_keys, map_keys, np_map_keys, np_map_keys), runs=3),
        )
        record(
            "map vs SortedDict",
            f"Peak RAM ({N_MAP:,} pairs)",
            measure_rss_mb("sorted_dict", N_MAP),
            measure_rss_mb("pystl_map", N_MAP),
            unit="MB",
        )

    # --- 3. UNORDERED_MAP (N = 500,000) ---
    N_UMAP = 500_000
    umap_keys = list(range(N_UMAP))
    rng.shuffle(umap_keys)
    np_umap_keys = np.array(umap_keys, dtype=np.int32)

    lookup_keys = umap_keys[:100_000]
    np_lookup_keys = np_umap_keys[:100_000]

    py_dict = {k: k for k in umap_keys}
    cpp_umap = make_pystl_umap(umap_keys, umap_keys, np_umap_keys, np_umap_keys)

    record(
        "unordered_map vs dict",
        f"Bulk build ({N_UMAP:,} pairs)",
        bench_ms(lambda: dict(zip(umap_keys, umap_keys))),
        bench_ms(lambda: make_pystl_umap(umap_keys, umap_keys, np_umap_keys, np_umap_keys)),
    )
    record(
        "unordered_map vs dict",
        "100k single-key lookups (FFI test)",
        bench_ms(lambda: [py_dict[k] for k in lookup_keys]),
        bench_ms(lambda: [cpp_umap[k] for k in lookup_keys]),
    )
    if hasattr(cpp_umap, "bulk_get"):
        record(
            "unordered_map vs dict",
            "100k batch lookups (bulk_get)",
            bench_ms(lambda: [py_dict[k] for k in lookup_keys]),
            bench_ms(lambda: cpp_umap.bulk_get(np_lookup_keys)),
        )
    record(
        "unordered_map vs dict",
        f"Peak RAM ({N_UMAP:,} pairs)",
        measure_rss_mb("py_dict", N_UMAP),
        measure_rss_mb("pystl_umap", N_UMAP),
        unit="MB",
    )

    # --- PRINT READY-TO-PASTE MARKDOWN ---
    print(f"\n### Benchmark Environment")
    print(f"- Python: `{platform.python_version()}` | CPU: `{platform.processor() or platform.machine()}` | OS: `{platform.system()}`\n")
    print("| Container | Operation | Python Baseline | `pystl` (C++) | Ratio |")
    print("| :--- | :--- | ---: | ---: | ---: |")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | **{r[4]}** |")
    print(
        "\n*\\*Measures container RSS delta (`psutil`) after `keys = list(range(N))` is pre-allocated: "
        "`list` reflects only its 8-byte pointer array (`~7.63 MB`), excluding `~28 MB` of `PyLongObject` instances (`~36 MB` total), "
        "whereas `pystl.vector` stores unboxed 32-bit integers contiguously at 4 bytes/element.*"
    )


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--mem-worker":
        _mem_worker(sys.argv[2], int(sys.argv[3]))
    else:
        run_all()