"""
experiments/file_count_scaling.py — Performance vs. number of files (was "Group B").

Experiment design:
  - Each file holds exactly one device; per-device data volume is constant.
  - File count varies: FILE_COUNT_LIST = [1, 10, 20, …, 100].
  - Total data volume grows proportionally with file count.
  - The same four ML scenarios as scale_benchmark are run at each file count.
  - This isolates framework overhead from pure file-management operations.

Results structure:
    {
      n_files: {
        "n_files": int,
        "random_access": {"tsfile": BR, "pyarrow_parquet": BR, "pyarrow_arrow": BR,
                          "hf_parquet": BR, "hf_arrow": BR, "num_queries": int},
        "window_sample":  {"tsfile": BR, "pyarrow_parquet": BR, "pyarrow_arrow": BR,
                           "hf_parquet": BR, "hf_arrow": BR},
        "time_range":     {"tsfile": BR, "pyarrow_parquet": BR, "pyarrow_arrow": BR,
                           "hf_parquet": BR, "hf_arrow": BR},
        "multi_fusion":   {"tsfile": BR, "pyarrow_parquet": BR, "pyarrow_arrow": BR,
                           "hf_parquet": BR, "hf_arrow": BR, "num_series": int},
      }, ...
    }

Note: All five framework variants are benchmarked across all four scenarios.
hf_arrow uses load_from_disk() with memory-mapped Arrow IPC (no full RAM preloading).
"""

import gc
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.dataset as pa_ds
from datasets import Dataset, load_from_disk, disable_caching, disable_progress_bars

disable_caching()
disable_progress_bars()

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from iotdb_ai.tsfile.dataframe import TsFileDataFrame

from exp.config import BASE_TS, SCALE_CONFIGS, FILE_COUNT_LIST
from exp.core.types import BenchResult, measure
from exp.data.generate import generate_file_count_data, generate_file_count_device_data


def bench_file_count_scaling(fc_paths_dict: dict, iterations: int) -> dict:
    """Benchmark all four scenarios at every file count in fc_paths_dict.

    Each file count is tested independently: frameworks are opened, measured,
    and closed before moving to the next count.

    Args:
        fc_paths_dict: {n_files: PathsDict} from generate_file_count_data.
        iterations:    Number of timed iterations per scenario.

    Returns:
        Nested dict keyed by n_files.
    """
    results = {}

    for n_files, paths in sorted(fc_paths_dict.items()):
        cfg = paths["cfg"]
        ppd = cfg["points_per_device"]
        first_field = paths["field_names"][0]
        pq_shards = paths["parquet_shards"]
        ipc_shards = paths["arrow_ipc_shards"]

        print(f"    [{n_files:3d} files] ", end="", flush=True)
        entry = {"n_files": n_files}

        # ── Setup (not timed) ──────────────────────────────────────────
        tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
        first_series = tsdf.list_timeseries()[0]
        ts_obj = tsdf[first_series]
        timestamps = ts_obj.timestamps

        arrow_ds_obj = pa_ds.dataset(pq_shards, format="parquet")
        hf_ds = Dataset.from_parquet(pq_shards)
        hf_dev = hf_ds.filter(lambda x: x["device_id"] == "dev_0000", num_proc=1)

        # Arrow IPC: lazy Dataset (no preloading)
        ipc_ds_obj = pa_ds.dataset(ipc_shards, format="ipc")
        # IPC scanner for positional access (random_access / window_sample)
        ipc_scanner = ipc_ds_obj.scanner(
            filter=(pa_ds.field("device_id") == "dev_0000"),
            columns=[first_field],
        )

        # HF Arrow: load_from_disk → memory-mapped Arrow IPC, no RAM preloading
        hf_arrow_by_dev = {
            dev_id: load_from_disk(path)
            for dev_id, path in paths["hf_arrow_dirs"].items()
        }
        hf_arrow_dev0 = hf_arrow_by_dev.get("dev_0000")

        # ── 1. Random access ───────────────────────────────────────────
        np.random.seed(123)
        n_q = min(100, len(ts_obj))
        indices = np.random.randint(0, min(len(ts_obj), len(hf_dev)), size=n_q)
        query_ts = timestamps[indices]

        def ts_pt():
            for i in indices:
                _ = ts_obj[int(i)]

        def ar_pt():
            for t in query_ts:
                arrow_ds_obj.to_table(
                    filter=(pa_ds.field("time") == int(t))
                            & (pa_ds.field("device_id") == "dev_0000"),
                    columns=[first_field],
                )

        def hf_pt():
            for i in indices:
                _ = hf_dev[int(i)][first_field]

        def ipc_pt():
            for i in indices:
                tbl = ipc_scanner.take(pa.array([int(i)]))
                _ = tbl.column(first_field)[0].as_py() if tbl.num_rows > 0 else None

        def hf_arrow_pt(ds=hf_arrow_dev0):
            for i in indices:
                _ = ds[int(i)][first_field]

        entry["random_access"] = {
            "tsfile":          measure(ts_pt,       name="TsFileDataset",   iterations=iterations),
            "pyarrow_parquet": measure(ar_pt,       name="PyArrow Parquet", iterations=iterations),
            "pyarrow_arrow":   measure(ipc_pt,      name="PyArrow Arrow",   iterations=iterations),
            "hf_parquet":      measure(hf_pt,       name="HF Parquet",      iterations=iterations),
            "hf_arrow":        measure(hf_arrow_pt, name="HF Arrow",        iterations=iterations),
            "num_queries": n_q,
        }

        # ── 2. Window sample (10% window) ──────────────────────────────
        win = max(1, ppd // 10)
        st_ts = int(timestamps[0])
        et_ts = int(timestamps[min(win - 1, len(timestamps) - 1)])

        # IPC scanner with time column for window sample
        ipc_scanner_win = ipc_ds_obj.scanner(
            filter=(pa_ds.field("device_id") == "dev_0000"),
            columns=["time", first_field],
        )

        def ts_win():
            return ts_obj[0:win]

        def ar_win():
            return arrow_ds_obj.to_table(
                filter=(pa_ds.field("time") >= st_ts) & (pa_ds.field("time") <= et_ts)
                        & (pa_ds.field("device_id") == "dev_0000"),
                columns=["time", first_field],
            )

        def hf_win():
            return hf_dev[0:win][first_field]

        def ipc_win():
            return ipc_scanner_win.take(pa.array(range(0, win)))

        def hf_arrow_win(ds=hf_arrow_dev0):
            return ds[0:win][first_field]

        entry["window_sample"] = {
            "tsfile":          measure(ts_win,       name="TsFileDataset",   iterations=iterations),
            "pyarrow_parquet": measure(ar_win,       name="PyArrow Parquet", iterations=iterations),
            "pyarrow_arrow":   measure(ipc_win,      name="PyArrow Arrow",   iterations=iterations),
            "hf_parquet":      measure(hf_win,       name="HF Parquet",      iterations=iterations),
            "hf_arrow":        measure(hf_arrow_win, name="HF Arrow",        iterations=iterations),
        }

        # ── 3. Time-range query (10%) ──────────────────────────────────
        num_pts = max(1, ppd // 10)
        s_ts = BASE_TS
        e_ts = BASE_TS + (num_pts - 1) * 1000

        def ts_tr():
            return tsdf.loc[s_ts:e_ts, [first_series]]

        def ar_tr():
            return arrow_ds_obj.to_table(
                filter=(pa_ds.field("time") >= s_ts) & (pa_ds.field("time") <= e_ts)
                        & (pa_ds.field("device_id") == "dev_0000"),
                columns=["time", first_field],
            )

        def hf_tr():
            return hf_ds.filter(
                lambda x: x["time"] >= s_ts and x["time"] <= e_ts
                           and x["device_id"] == "dev_0000"
            )

        def ipc_tr():
            return ipc_ds_obj.to_table(
                filter=(pa_ds.field("time") >= s_ts) & (pa_ds.field("time") <= e_ts)
                        & (pa_ds.field("device_id") == "dev_0000"),
                columns=["time", first_field],
            )

        def hf_arrow_tr(ds=hf_arrow_dev0):
            return ds.filter(
                lambda x: x["time"] >= s_ts and x["time"] <= e_ts
            )

        entry["time_range"] = {
            "tsfile":          measure(ts_tr,       name="TsFileDataset",   iterations=iterations),
            "pyarrow_parquet": measure(ar_tr,       name="PyArrow Parquet", iterations=iterations),
            "pyarrow_arrow":   measure(ipc_tr,      name="PyArrow Arrow",   iterations=iterations),
            "hf_parquet":      measure(hf_tr,       name="HF Parquet",      iterations=iterations),
            "hf_arrow":        measure(hf_arrow_tr, name="HF Arrow",        iterations=iterations),
        }

        # ── 4. Multi-sensor fusion (cross-device, up to 5 devices) ────
        all_series = tsdf.list_timeseries()
        cross_dev = [s for s in all_series if s.endswith(".f0")][:min(5, n_files)]
        dev_ids = [s.split(".")[1] for s in cross_dev]

        def ts_fuse():
            return tsdf.loc[s_ts:e_ts, cross_dev]

        def ar_fuse():
            frames = []
            for dev_id in dev_ids:
                tbl = arrow_ds_obj.to_table(
                    filter=(pa_ds.field("time") >= s_ts) & (pa_ds.field("time") <= e_ts)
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

        def hf_fuse():
            frames = []
            for dev_id in dev_ids:
                filtered = hf_ds.filter(
                    lambda x, d=dev_id: x["time"] >= s_ts and x["time"] <= e_ts
                                         and x["device_id"] == d
                )
                frames.append(filtered.to_pandas()[["time", "f0"]].rename(
                    columns={"f0": f"{dev_id}_f0"}
                ).set_index("time"))
            aligned = frames[0]
            for f in frames[1:]:
                aligned = aligned.join(f, how="outer")
            return aligned

        def ipc_fuse():
            frames = []
            for dev_id in dev_ids:
                tbl = ipc_ds_obj.to_table(
                    filter=(pa_ds.field("time") >= s_ts) & (pa_ds.field("time") <= e_ts)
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

        def hf_arrow_fuse(by_dev=hf_arrow_by_dev, devs=list(dev_ids)):
            frames = []
            for dev_id in devs:
                filtered = by_dev[dev_id].filter(
                    lambda x: x["time"] >= s_ts and x["time"] <= e_ts
                )
                frames.append(filtered.to_pandas()[["time", "f0"]].rename(
                    columns={"f0": f"{dev_id}_f0"}
                ).set_index("time"))
            aligned = frames[0]
            for f in frames[1:]:
                aligned = aligned.join(f, how="outer")
            return aligned

        entry["multi_fusion"] = {
            "tsfile":          measure(ts_fuse,       name="TsFileDataset",   iterations=iterations),
            "pyarrow_parquet": measure(ar_fuse,       name="PyArrow Parquet", iterations=iterations),
            "pyarrow_arrow":   measure(ipc_fuse,      name="PyArrow Arrow",   iterations=iterations),
            "hf_parquet":      measure(hf_fuse,       name="HF Parquet",      iterations=iterations),
            "hf_arrow":        measure(hf_arrow_fuse, name="HF Arrow",        iterations=iterations),
            "num_series": len(cross_dev),
        }

        tsdf.close()
        gc.collect()
        results[n_files] = entry
        print("done")

    return results


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_file_count_scaling(
    fc_scale: str,
    data_dir: Path,
    iterations: int,
    file_counts: List[int] = None,
    shard_mode: str = "time",
) -> dict:
    """Run the file_count_scaling experiment and return all results.

    Args:
        fc_scale:    Scale name for per-device data size (e.g. "medium").
        data_dir:    Root data directory.
        iterations:  Number of timed iterations per scenario.
        file_counts: Override FILE_COUNT_LIST if provided.
        shard_mode:  "time" for one file per device (default),
                     "device" for one device per file split into NUM_SHARDS time shards.

    Returns:
        {n_files: entry_dict} as documented in bench_file_count_scaling.
    """
    if file_counts is None:
        file_counts = FILE_COUNT_LIST

    cfg = SCALE_CONFIGS[fc_scale]
    print(f"\n  file_count_scaling: scale={fc_scale}, counts={file_counts}, shard_mode={shard_mode}")
    print(f"  Generating datasets ...")
    if shard_mode == "device":
        fc_paths = generate_file_count_device_data(cfg, data_dir, file_counts)
    else:
        fc_paths = generate_file_count_data(cfg, data_dir, file_counts)

    print(f"\n  Running benchmarks ...")
    return bench_file_count_scaling(fc_paths, iterations)
