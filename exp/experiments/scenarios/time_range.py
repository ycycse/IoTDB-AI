"""
scenarios/time_range.py — Scenario 3: Inference Time-Range Query.

Workload: online inference. The application requests "all sensor data between
t_start and t_end" — the canonical IoT query. Tested at three selectivities
(1%, 10%, 50%) to measure how predicate pushdown benefits each framework as
the result set grows.

Framework strategies
--------------------
TsFileDataset    tsdf.loc[t1:t2, [series]]              native time index (sorted segment list)
PyArrow Parquet  dataset.to_table(filter= t1 ≤ time ≤ t2)  row-group statistics pushdown
PyArrow Arrow    ipc_ds.to_table(filter= t1 ≤ time ≤ t2)  IPC dataset row-group pushdown
HF Parquet       hf_ds.filter(lambda: t1 ≤ time ≤ t2)  full scan + Python predicate
HF Arrow         hf_arrow.filter(lambda: t1 ≤ time ≤ t2)  mmap scan via load_from_disk
"""

import pyarrow.dataset as pa_ds
from datasets import Dataset, load_from_disk, disable_caching, disable_progress_bars

disable_caching()
disable_progress_bars()

from exp.config import BASE_TS, TIME_RANGE_SELECTIVITIES
from exp.core.types import measure


def bench_time_range(paths: dict, iterations: int) -> dict:
    """Benchmark time-range queries at 1%, 10%, and 50% selectivity.

    Args:
        paths:      PathsDict from generate_shard_data.
        iterations: Timed iterations.

    Returns:
        {sel_label: {"tsfile": BR, "pyarrow_parquet": BR, "pyarrow_arrow": BR,
                     "hf_parquet": BR, "hf_arrow": BR, "num_points": int}, ...}
    """
    from iotdb_ai.tsfile.dataframe import TsFileDataFrame

    cfg = paths["cfg"]
    ppd = cfg["points_per_device"]
    first_field = paths["field_names"][0]

    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    first_series = tsdf.list_timeseries()[0]
    arrow_ds = pa_ds.dataset(paths["parquet_shards"], format="parquet")
    hf_ds = Dataset.from_parquet(paths["parquet_shards"])

    # Arrow IPC dataset (feather files opened as an IPC dataset)
    ipc_ds = pa_ds.dataset(paths["arrow_ipc_shards"], format="ipc")

    # HF Arrow: load_from_disk → memory-mapped Arrow IPC, no RAM preloading
    hf_arrow = load_from_disk(paths["hf_arrow_dirs"]["dev_0000"])

    results = {}
    for sel_name, sel in TIME_RANGE_SELECTIVITIES.items():
        num_pts = max(1, int(ppd * sel))
        start_ts = BASE_TS
        end_ts = BASE_TS + (num_pts - 1) * 1000

        def tsfile_fn(s=start_ts, e=end_ts, sn=first_series):
            return tsdf.loc[s:e, [sn]]

        def arrow_fn(s=start_ts, e=end_ts):
            return arrow_ds.to_table(
                filter=(pa_ds.field("time") >= s) & (pa_ds.field("time") <= e)
                        & (pa_ds.field("device_id") == "dev_0000"),
                columns=["time", first_field],
            )

        def hf_fn(s=start_ts, e=end_ts):
            return hf_ds.filter(
                lambda x: x["time"] >= s and x["time"] <= e
                           and x["device_id"] == "dev_0000"
            )

        def arrow_ipc_fn(s=start_ts, e=end_ts):
            return ipc_ds.to_table(
                filter=(pa_ds.field("time") >= s) & (pa_ds.field("time") <= e)
                        & (pa_ds.field("device_id") == "dev_0000"),
                columns=["time", first_field],
            )

        def hf_arrow_fn(s=start_ts, e=end_ts):
            return hf_arrow.filter(
                lambda x: x["time"] >= s and x["time"] <= e
            )

        results[sel_name] = {
            "tsfile":          measure(tsfile_fn,    name="TsFileDataset",   iterations=iterations),
            "pyarrow_parquet": measure(arrow_fn,     name="PyArrow Parquet", iterations=iterations),
            "pyarrow_arrow":   measure(arrow_ipc_fn, name="PyArrow Arrow",   iterations=iterations),
            "hf_parquet":      measure(hf_fn,        name="HF Parquet",      iterations=iterations),
            "hf_arrow":        measure(hf_arrow_fn,  name="HF Arrow",        iterations=iterations),
            "num_points": num_pts,
        }

    tsdf.close()
    return results
