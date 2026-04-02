"""
scenarios/window_sample.py — Scenario 2: Training Window Sampling.

Workload: sequence model (LSTM / Transformer) training. Each step reads a
contiguous window of N time-steps. Windows are deliberately positioned to
cross shard boundaries, exposing cross-file seek overhead.

Framework strategies
--------------------
TsFileDataset    ts_obj[start : start+win]                row-slice (cross-shard transparent)
PyArrow Parquet  scanner.take(range(start, end))          disk-based positional take via Scanner
PyArrow Arrow    ipc_scanner.take(range(start, end))      disk-based positional take via IPC Scanner
HF Parquet       hf_dev[start : start+win][field]         slice of memory-mapped Arrow array
HF Arrow         hf_arrow_dev[start : start+win][field]   slice of mmap Arrow via load_from_disk
"""

import pyarrow as pa
import pyarrow.dataset as pa_ds
from datasets import Dataset, load_from_disk, disable_caching, disable_progress_bars

disable_caching()
disable_progress_bars()

from exp.config import NUM_SHARDS, WINDOW_SIZES
from exp.core.types import measure


def bench_window_sample(paths: dict, iterations: int) -> dict:
    """Benchmark contiguous window reads at multiple window sizes.

    Window start is placed near the first shard boundary to force cross-file
    reads. An additional 10%-of-scale window is always tested.

    All frameworks use lazy/on-demand disk access. HF Arrow uses
    load_from_disk() which returns a memory-mapped Dataset backed by a
    single contiguous Arrow IPC file — slices trigger only the needed pages.

    Args:
        paths:      PathsDict from generate_shard_data.
        iterations: Timed iterations.

    Returns:
        {win_size: {"tsfile": BR, "pyarrow_parquet": BR, "pyarrow_arrow": BR,
                    "hf_parquet": BR, "hf_arrow": BR, "label": str}, ...}
    """
    from iotdb_ai.tsfile.dataframe import TsFileDataFrame

    cfg = paths["cfg"]
    ppd = cfg["points_per_device"]
    first_field = paths["field_names"][0]
    chunk_size = ppd // NUM_SHARDS

    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    first_series = tsdf.list_timeseries()[0]
    ts_obj = tsdf[first_series]

    arrow_ds = pa_ds.dataset(paths["parquet_shards"], format="parquet")
    arrow_scanner = arrow_ds.scanner(
        filter=(pa_ds.field("device_id") == "dev_0000"),
        columns=["time", first_field],
    )
    hf_ds = Dataset.from_parquet(paths["parquet_shards"])
    hf_dev = hf_ds.filter(lambda x: x["device_id"] == "dev_0000", num_proc=1)

    # Arrow IPC: lazy Scanner — same pattern as PyArrow Parquet
    ipc_ds = pa_ds.dataset(paths["arrow_ipc_shards"], format="ipc")
    ipc_scanner = ipc_ds.scanner(
        filter=(pa_ds.field("device_id") == "dev_0000"),
        columns=["time", first_field],
    )

    # HF Arrow: load_from_disk → memory-mapped Arrow IPC, no RAM preloading
    hf_arrow_dev = load_from_disk(paths["hf_arrow_dirs"]["dev_0000"])

    window_sizes = list(WINDOW_SIZES)
    ten_pct = max(1, ppd // 10)
    if ten_pct > max(window_sizes, default=0):
        window_sizes.append(ten_pct)

    results = {}
    for win in window_sizes:
        if win > len(ts_obj):
            continue

        start = max(0, chunk_size - win // 2)
        end = start + win
        label = f"{win:,}" + (" (10%)" if win == ten_pct else "")

        def tsfile_fn(s=start, e=end):
            return ts_obj[s:e]

        def arrow_fn(s=start, e=end):
            return arrow_scanner.take(pa.array(range(s, e)))

        def hf_fn(s=start, e=end):
            return hf_dev[s:e][first_field]

        def arrow_ipc_fn(s=start, e=end):
            return ipc_scanner.take(pa.array(range(s, e)))

        def hf_arrow_fn(s=start, e=end):
            return hf_arrow_dev[s:e][first_field]

        results[win] = {
            "tsfile":          measure(tsfile_fn,    name="TsFileDataset",   iterations=iterations),
            "pyarrow_parquet": measure(arrow_fn,     name="PyArrow Parquet", iterations=iterations),
            "pyarrow_arrow":   measure(arrow_ipc_fn, name="PyArrow Arrow",   iterations=iterations),
            "hf_parquet":      measure(hf_fn,        name="HF Parquet",      iterations=iterations),
            "hf_arrow":        measure(hf_arrow_fn,  name="HF Arrow",        iterations=iterations),
            "label":     label,
        }

    tsdf.close()
    return results
