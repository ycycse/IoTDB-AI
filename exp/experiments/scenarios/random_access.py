"""
scenarios/random_access.py — Scenario 1: Training Random Sampling.

Workload: DataLoader with shuffle=True. Simulates 200 independent random-index
lookups per training step, the dominant access pattern when sampling from a
large multi-file dataset without windowing.

Framework strategies
--------------------
TsFileDataset    ts_obj[idx]                              time-index → batch read
PyArrow Parquet  scanner.take([idx])                      disk-based positional take via Scanner
PyArrow Arrow    ipc_scanner.take([idx])                  disk-based positional take via IPC Scanner
HF Parquet       hf_dev[idx][field]                       O(1) memory-mapped Arrow access
HF Arrow         hf_arrow_dev[idx][field]                 O(1) mmap access via load_from_disk
"""

import numpy as np
import pyarrow as pa
import pyarrow.dataset as pa_ds
from datasets import Dataset, load_from_disk, disable_caching, disable_progress_bars

disable_caching()
disable_progress_bars()

from exp.core.types import measure


def bench_random_access(paths: dict, iterations: int) -> dict:
    """Benchmark 200 random point lookups across all five frameworks.

    All frameworks use lazy/on-demand disk access. HF Arrow uses
    load_from_disk() which returns a memory-mapped Dataset (no RAM preloading).

    Args:
        paths:      PathsDict from generate_shard_data.
        iterations: Timed iterations (from config.BENCH_ITERATIONS).

    Returns:
        {"tsfile": BenchResult, "pyarrow_parquet": BenchResult,
         "pyarrow_arrow": BenchResult, "hf_parquet": BenchResult,
         "hf_arrow": BenchResult, "num_queries": int}
    """
    from iotdb_ai.tsfile.dataframe import TsFileDataFrame

    first_field = paths["field_names"][0]

    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    first_series = tsdf.list_timeseries()[0]
    ts_obj = tsdf[first_series]

    arrow_ds = pa_ds.dataset(paths["parquet_shards"], format="parquet")
    arrow_scanner = arrow_ds.scanner(
        filter=(pa_ds.field("device_id") == "dev_0000"),
        columns=[first_field],
    )

    hf_ds = Dataset.from_parquet(paths["parquet_shards"])
    hf_dev = hf_ds.filter(lambda x: x["device_id"] == "dev_0000", num_proc=1)

    # Arrow IPC: lazy Scanner — same pattern as PyArrow Parquet
    ipc_ds = pa_ds.dataset(paths["arrow_ipc_shards"], format="ipc")
    ipc_scanner = ipc_ds.scanner(
        filter=(pa_ds.field("device_id") == "dev_0000"),
        columns=[first_field],
    )

    # HF Arrow: load_from_disk → memory-mapped Arrow IPC, no RAM preloading
    hf_arrow_dev = load_from_disk(paths["hf_arrow_dirs"]["dev_0000"])

    np.random.seed(123)
    n_queries = min(200, len(ts_obj))
    indices = np.random.randint(0, min(len(ts_obj), len(hf_dev)), size=n_queries)

    def tsfile_fn():
        for idx in indices:
            _ = ts_obj[int(idx)]

    def arrow_fn():
        for idx in indices:
            tbl = arrow_scanner.take(pa.array([int(idx)]))
            _ = tbl.column(first_field)[0].as_py() if tbl.num_rows > 0 else None

    def hf_fn():
        for idx in indices:
            _ = hf_dev[int(idx)][first_field]

    def arrow_ipc_fn():
        for idx in indices:
            tbl = ipc_scanner.take(pa.array([int(idx)]))
            _ = tbl.column(first_field)[0].as_py() if tbl.num_rows > 0 else None

    def hf_arrow_fn():
        for idx in indices:
            _ = hf_arrow_dev[int(idx)][first_field]

    result = {
        "tsfile":          measure(tsfile_fn,    name="TsFileDataset",   iterations=iterations),
        "pyarrow_parquet": measure(arrow_fn,     name="PyArrow Parquet", iterations=iterations),
        "pyarrow_arrow":   measure(arrow_ipc_fn, name="PyArrow Arrow",   iterations=iterations),
        "hf_parquet":      measure(hf_fn,        name="HF Parquet",      iterations=iterations),
        "hf_arrow":        measure(hf_arrow_fn,  name="HF Arrow",        iterations=iterations),
        "num_queries": n_queries,
    }
    tsdf.close()
    return result
