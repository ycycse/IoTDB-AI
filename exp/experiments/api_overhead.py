"""
experiments/api_overhead.py — TsFileDataFrame wrapper overhead vs. native API (was "Group C").

Experiment design:
  - Operates on a single shard file (first shard from scale_benchmark data).
  - In device-shard mode each file holds exactly one device, so tag
    filtering is a no-op.  We therefore compare three access layers:

      L0        : Native TsFile C++ batch API, direct read (no tag filter).
                  Lower bound on TsFile I/O cost.
      L2 Dataset: TsFileDataFrame.loc[...] — the full wrapper stack.
                  Includes metadata management, merging, NaN alignment.
      Parquet   : PyArrow pq.read_table with predicate pushdown.
                  Reference baseline: a mature columnar format.

  - Three sub-scenarios:
      1. time_range:    query by selectivity (10%, 50%, 100% of shard data).
      2. multi_field:   multi-field read at 10% selectivity (2 fields, 5 fields).
      3. random_access: 100 independent point lookups.

Results structure:
    {
      scale_name: {
        "shard_ppd": int, "shard_total": int,
        "tsfile_path": str, "parquet_path": str,
        "time_range": {
          pct_label: {"l0": BR, "l2": BR, "pq": BR, "num_points": int}, ...
        },
        "multi_field": {
          n_fields: {"l0": BR, "l2": BR, "pq": BR,
                     "num_points": int, "num_fields": int}, ...
        },
        "random_access": {"l0": BR, "l2": BR, "pq": BR, "num_queries": int},
      }, ...
    }
"""

import sys
from pathlib import Path
from typing import List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from iotdb_ai import TsFileDataFrame
from tsfile import TsFileReader as NativeReader

from exp.config import BASE_TS, NUM_SHARDS, SCALE_CONFIGS
from exp.core.types import BenchResult, measure
from exp.data.generate import generate_shard_data, generate_device_shard_data


# ── L0 native batch reader helper ────────────────────────────────────────────

def _l0_read_arrow(
    l0_reader: NativeReader,
    table_name: str,
    query_cols: List[str],
    start_time: int,
    end_time: int,
) -> pa.Table:
    """Read from native TsFile API and return a concatenated PyArrow Table.

    Uses query_table_batch + read_arrow_batch for streaming batch reads.

    Args:
        l0_reader:  Open NativeReader instance.
        table_name: TsFile table name (e.g. "bench").
        query_cols: Column names to read.
        start_time: Inclusive start timestamp (ms).
        end_time:   Inclusive end timestamp (ms).

    Returns:
        Concatenated pa.Table, or None if no rows matched.
    """
    with l0_reader.query_table_batch(
        table_name, query_cols,
        start_time=start_time, end_time=end_time, batch_size=65536,
    ) as rs:
        batches = []
        while True:
            batch = rs.read_arrow_batch()
            if batch is None:
                break
            if batch.num_rows > 0:
                batches.append(batch)
    return pa.concat_tables(batches) if batches else None


# ── Core benchmark function ───────────────────────────────────────────────────

def bench_api_overhead(scale_paths: dict, iterations: int) -> dict:
    """Run the api_overhead experiment on the first shard of scale_paths.

    Compares three access layers (L0 native, L2 Dataset, Parquet)
    across three sub-scenarios.

    Args:
        scale_paths: PathsDict from generate_shard_data (one scale).
        iterations:  Number of timed iterations per scenario.

    Returns:
        Nested dict as documented in the module docstring.
    """
    tsfile_path = scale_paths["tsfile_shards"][0]
    parquet_path = scale_paths["parquet_shards"][0]
    field_names = scale_paths["field_names"]
    cfg = scale_paths["cfg"]

    ppd = cfg["points_per_device"]
    num_devices = cfg["num_devices"]
    table_name = "bench"
    target_device = "dev_0000"
    first_field = field_names[0]

    shard_ppd = ppd // NUM_SHARDS
    shard_total = num_devices * shard_ppd

    # Open persistent readers (shared across sub-scenarios)
    l0_reader = NativeReader(tsfile_path)
    l2_tsdf = TsFileDataFrame(tsfile_path, show_progress=False)
    l2_all_series = l2_tsdf.list_timeseries()
    l2_target_series = [s for s in l2_all_series if target_device in s]

    results = {
        "shard_ppd":    shard_ppd,
        "shard_total":  shard_total,
        "tsfile_path":  tsfile_path,
        "parquet_path": parquet_path,
    }

    # ── Sub-scenario 1: Time-Range Query ─────────────────────────────────────
    time_range_results = {}
    for pct_label, pct in [("10%", 0.10), ("50%", 0.50), ("100%", 1.0)]:
        num_pts = max(1, int(shard_ppd * pct))
        start_ts = BASE_TS
        end_ts = BASE_TS + (num_pts - 1) * 1000

        def l0_fn(st=start_ts, et=end_ts):
            tbl = _l0_read_arrow(l0_reader, table_name, [first_field], st, et)
            return tbl.column(first_field).to_numpy() if tbl else np.array([])

        l2_sn = [s for s in l2_target_series if s.endswith(f".{first_field}")][0]

        def l2_fn(st=start_ts, et=end_ts, sn=l2_sn):
            return l2_tsdf.loc[st:et, [sn]]

        def pq_fn(st=start_ts, et=end_ts):
            return pq.read_table(
                parquet_path,
                filters=[("time", ">=", st), ("time", "<=", et),
                         ("device_id", "==", target_device)],
                columns=["time", first_field],
                use_threads=False,
            ).column(first_field).to_numpy()

        time_range_results[pct_label] = {
            "l0":        measure(l0_fn,     name="L0 TsFile SDK", iterations=iterations),
            "l2":        measure(l2_fn,     name="L2 Dataset",    iterations=iterations),
            "pq":        measure(pq_fn,     name="Parquet",       iterations=iterations),
            "num_points": num_pts,
        }

    results["time_range"] = time_range_results

    # ── Sub-scenario 2: Multi-Field Query (same device, 10% rows) ────────────
    multi_field_results = {}
    num_pts = max(1, int(shard_ppd * 0.10))
    start_ts = BASE_TS
    end_ts = BASE_TS + (num_pts - 1) * 1000

    for n_fields in sorted({2, min(len(field_names), 5)}):
        sel_fields = field_names[:n_fields]

        def l0_fn(st=start_ts, et=end_ts, flds=list(sel_fields)):
            tbl = _l0_read_arrow(l0_reader, table_name, flds, st, et)
            if tbl is None:
                return np.array([])
            return {fc: tbl.column(fc).to_numpy() for fc in flds}

        l2_sel = [s for s in l2_target_series
                  if s.split(".")[-1] in sel_fields][:n_fields]

        def l2_fn(st=start_ts, et=end_ts, sl=list(l2_sel)):
            return l2_tsdf.loc[st:et, sl]

        def pq_fn(st=start_ts, et=end_ts, flds=list(sel_fields)):
            return pq.read_table(
                parquet_path,
                filters=[("time", ">=", st), ("time", "<=", et),
                         ("device_id", "==", target_device)],
                columns=["time"] + flds,
                use_threads=False,
            ).to_pandas()[flds].values

        multi_field_results[n_fields] = {
            "l0":        measure(l0_fn,     name="L0 TsFile SDK", iterations=iterations),
            "l2":        measure(l2_fn,     name="L2 Dataset",    iterations=iterations),
            "pq":        measure(pq_fn,     name="Parquet",       iterations=iterations),
            "num_points": num_pts,
            "num_fields": n_fields,
        }

    results["multi_field"] = multi_field_results

    # ── Sub-scenario 3: Random Point Access ──────────────────────────────────
    np.random.seed(456)
    n_queries = 100
    l2_sn = [s for s in l2_target_series if s.endswith(f".{first_field}")][0]
    l2_ts_obj = l2_tsdf[l2_sn]
    all_timestamps = l2_ts_obj.timestamps
    indices = np.random.randint(0, len(all_timestamps), size=n_queries)
    query_timestamps = all_timestamps[indices]

    def l0_pt():
        for t in query_timestamps:
            t_int = int(t)
            _l0_read_arrow(
                l0_reader, table_name, [first_field],
                t_int, t_int,
            )

    def l2_pt():
        for idx in indices:
            _ = l2_ts_obj[int(idx)]

    def pq_pt():
        for t in query_timestamps:
            t_int = int(t)
            pq.read_table(
                parquet_path,
                filters=[("time", "==", t_int), ("device_id", "==", target_device)],
                columns=[first_field],
                use_threads=False,
            )

    results["random_access"] = {
        "l0":     measure(l0_pt,     name="L0 TsFile SDK", iterations=iterations),
        "l2":     measure(l2_pt,     name="L2 Dataset",    iterations=iterations),
        "pq":     measure(pq_pt,     name="Parquet",       iterations=iterations),
        "num_queries": n_queries,
    }

    l0_reader.close()
    l2_tsdf.close()
    return results


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_api_overhead(
    scales: List[str],
    data_dir: Path,
    iterations: int,
    shard_mode: str = "time",
) -> dict:
    """Run the api_overhead experiment for each requested scale.

    Reuses the first shard of scale_benchmark data (generates if needed).

    Args:
        scales:     List of scale names, e.g. ["medium", "large"].
        data_dir:   Root data directory (DATA_DIR from config).
        iterations: Number of timed iterations per scenario.
        shard_mode: "time" for time-sharded files (all devices per file),
                    "device" for device-sharded files (one device per file).

    Returns:
        {scale_name: bench_api_overhead result dict}
    """
    all_results = {}

    mode_label = "device-shards" if shard_mode == "device" else "shards"
    print(f"\n  Preparing data (reusing scale_benchmark {mode_label}) ...")
    scale_paths = {}
    for scale in scales:
        if shard_mode == "device":
            scale_paths[scale] = generate_device_shard_data(scale, SCALE_CONFIGS[scale], data_dir)
        else:
            scale_paths[scale] = generate_shard_data(scale, SCALE_CONFIGS[scale], data_dir)

    for scale in scales:
        cfg = SCALE_CONFIGS[scale]
        shard_ppd = cfg["points_per_device"] // NUM_SHARDS
        shard_total = cfg["num_devices"] * shard_ppd
        print(f"\n  ── api_overhead [{scale}] "
              f"({shard_total:,} rows per shard = "
              f"{cfg['num_devices']} dev × {shard_ppd:,} pts) ──")
        all_results[scale] = bench_api_overhead(scale_paths[scale], iterations)

    return all_results
