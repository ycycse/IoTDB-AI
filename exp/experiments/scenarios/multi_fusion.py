"""
scenarios/multi_fusion.py — Scenario 4: Multi-Sensor Fusion.

Workload: multi-modal / multi-sensor training. The model requires time-aligned
data from multiple series simultaneously. Two structurally different sub-cases
expose different strengths and weaknesses of each framework.

Sub-case A — Same-device, multiple fields (e.g. temp + humidity + pressure)
  TsFile batches all fields under the same TAG value in a single read.
  Parquet/HF need to select additional columns from the same filter result.

Sub-case B — Cross-device, same field (e.g. f0 from 5 different stations)
  TsFile auto-aligns across series via loc[]. Parquet/HF must run one
  query per device and then join on timestamp — exposing join overhead.

Arrow IPC and HF Arrow follow the same patterns as Parquet / HF Dataset
but read from Feather v2 (Arrow IPC) files / mmap Arrow via load_from_disk.

Uses 10% selectivity to exercise alignment at non-trivial result size.
"""

import pandas as pd
import pyarrow.dataset as pa_ds
from datasets import Dataset, load_from_disk, disable_caching, disable_progress_bars

disable_caching()
disable_progress_bars()

from exp.config import BASE_TS
from exp.core.types import measure


def bench_multi_fusion(paths: dict, iterations: int) -> dict:
    """Benchmark same-device multi-field and cross-device alignment queries.

    Args:
        paths:      PathsDict from generate_shard_data.
        iterations: Timed iterations.

    Returns:
        {
          "same_dev_2f": {"tsfile": BR, ..., "hf_arrow": BR,
                          "label": str, "num_points": int, "num_series": int},
          ...
        }
    """
    from iotdb_ai.tsfile.dataframe import TsFileDataFrame

    cfg = paths["cfg"]
    ppd = cfg["points_per_device"]
    field_names = paths["field_names"]

    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    all_series = tsdf.list_timeseries()
    arrow_ds = pa_ds.dataset(paths["parquet_shards"], format="parquet")
    hf_ds = Dataset.from_parquet(paths["parquet_shards"])

    # Arrow IPC dataset
    ipc_ds = pa_ds.dataset(paths["arrow_ipc_shards"], format="ipc")

    # HF Arrow: load_from_disk → memory-mapped Arrow IPC, one Dataset per device
    hf_arrow_by_dev = {
        dev_id: load_from_disk(path)
        for dev_id, path in paths["hf_arrow_dirs"].items()
    }

    num_pts = max(1, int(ppd * 0.10))
    start_ts = BASE_TS
    end_ts = BASE_TS + (num_pts - 1) * 1000

    results = {}

    # ── Sub-case A: same device, multiple fields ──────────────────────────────
    same_dev_series = [s for s in all_series if "dev_0000" in s]
    for n_fields in sorted({2, min(len(same_dev_series), 5)}):
        selected = same_dev_series[:n_fields]
        sel_fields = [s.split(".")[-1] for s in selected]
        key = f"same_dev_{n_fields}f"
        hf_arrow_dev0 = hf_arrow_by_dev.get("dev_0000")

        def tsfile_fn(s=start_ts, e=end_ts, sl=list(selected)):
            return tsdf.loc[s:e, sl]

        def arrow_fn(s=start_ts, e=end_ts, flds=list(sel_fields)):
            return arrow_ds.to_table(
                filter=(pa_ds.field("time") >= s) & (pa_ds.field("time") <= e)
                        & (pa_ds.field("device_id") == "dev_0000"),
                columns=["time"] + flds,
            )

        def hf_fn(s=start_ts, e=end_ts, flds=list(sel_fields)):
            filtered = hf_ds.filter(
                lambda x: x["time"] >= s and x["time"] <= e
                           and x["device_id"] == "dev_0000"
            )
            return filtered.select_columns(["time"] + flds)

        def arrow_ipc_fn(s=start_ts, e=end_ts, flds=list(sel_fields)):
            return ipc_ds.to_table(
                filter=(pa_ds.field("time") >= s) & (pa_ds.field("time") <= e)
                        & (pa_ds.field("device_id") == "dev_0000"),
                columns=["time"] + flds,
            )

        def hf_arrow_fn(s=start_ts, e=end_ts, flds=list(sel_fields), ds=hf_arrow_dev0):
            filtered = ds.filter(lambda x: x["time"] >= s and x["time"] <= e)
            return filtered.select_columns(["time"] + flds)

        results[key] = {
            "tsfile":          measure(tsfile_fn,    name="TsFileDataset",   iterations=iterations),
            "pyarrow_parquet": measure(arrow_fn,     name="PyArrow Parquet", iterations=iterations),
            "pyarrow_arrow":   measure(arrow_ipc_fn, name="PyArrow Arrow",   iterations=iterations),
            "hf_parquet":      measure(hf_fn,        name="HF Parquet",      iterations=iterations),
            "hf_arrow":        measure(hf_arrow_fn,  name="HF Arrow",        iterations=iterations),
            "label":      f"Same-device, {n_fields} fields",
            "num_points": num_pts,
            "num_series": n_fields,
        }

    # ── Sub-case B: cross-device, same field (f0) ─────────────────────────────
    cross_dev_series = [s for s in all_series if s.endswith(".f0")]
    for n_devs in sorted({2, min(len(cross_dev_series), 5)}):
        selected = cross_dev_series[:n_devs]
        device_ids = [s.split(".")[1] for s in selected]
        key = f"cross_dev_{n_devs}d"

        def tsfile_fn(s=start_ts, e=end_ts, sl=list(selected)):
            return tsdf.loc[s:e, sl]

        def arrow_fn(s=start_ts, e=end_ts, devs=list(device_ids)):
            frames = []
            for dev_id in devs:
                tbl = arrow_ds.to_table(
                    filter=(pa_ds.field("time") >= s) & (pa_ds.field("time") <= e)
                            & (pa_ds.field("device_id") == dev_id),
                    columns=["time", "f0"],
                )
                frames.append(tbl.to_pandas().rename(
                    columns={"f0": f"{dev_id}_f0"}
                ).set_index("time"))
            aligned = frames[0]
            for f in frames[1:]:
                aligned = aligned.join(f, how="outer")
            return aligned

        def hf_fn(s=start_ts, e=end_ts, devs=list(device_ids)):
            frames = []
            for dev_id in devs:
                filtered = hf_ds.filter(
                    lambda x, d=dev_id: x["time"] >= s and x["time"] <= e
                                         and x["device_id"] == d
                )
                frames.append(filtered.to_pandas()[["time", "f0"]].rename(
                    columns={"f0": f"{dev_id}_f0"}
                ).set_index("time"))
            aligned = frames[0]
            for f in frames[1:]:
                aligned = aligned.join(f, how="outer")
            return aligned

        def arrow_ipc_fn(s=start_ts, e=end_ts, devs=list(device_ids)):
            frames = []
            for dev_id in devs:
                tbl = ipc_ds.to_table(
                    filter=(pa_ds.field("time") >= s) & (pa_ds.field("time") <= e)
                            & (pa_ds.field("device_id") == dev_id),
                    columns=["time", "f0"],
                )
                frames.append(tbl.to_pandas().rename(
                    columns={"f0": f"{dev_id}_f0"}
                ).set_index("time"))
            aligned = frames[0]
            for f in frames[1:]:
                aligned = aligned.join(f, how="outer")
            return aligned

        def hf_arrow_fn(s=start_ts, e=end_ts, devs=list(device_ids),
                        by_dev=hf_arrow_by_dev):
            frames = []
            for dev_id in devs:
                filtered = by_dev[dev_id].filter(
                    lambda x: x["time"] >= s and x["time"] <= e
                )
                frames.append(filtered.to_pandas()[["time", "f0"]].rename(
                    columns={"f0": f"{dev_id}_f0"}
                ).set_index("time"))
            aligned = frames[0]
            for f in frames[1:]:
                aligned = aligned.join(f, how="outer")
            return aligned

        results[key] = {
            "tsfile":          measure(tsfile_fn,    name="TsFileDataset",   iterations=iterations),
            "pyarrow_parquet": measure(arrow_fn,     name="PyArrow Parquet", iterations=iterations),
            "pyarrow_arrow":   measure(arrow_ipc_fn, name="PyArrow Arrow",   iterations=iterations),
            "hf_parquet":      measure(hf_fn,        name="HF Parquet",      iterations=iterations),
            "hf_arrow":        measure(hf_arrow_fn,  name="HF Arrow",        iterations=iterations),
            "label":      f"Cross-device, {n_devs} devices, field f0",
            "num_points": num_pts,
            "num_series": n_devs,
        }

    tsdf.close()
    return results
