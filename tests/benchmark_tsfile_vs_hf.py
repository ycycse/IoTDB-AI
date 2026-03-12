"""
Benchmark: TsFileDataFrame vs HuggingFace Dataset (Arrow/Parquet)

Multi-file dataset benchmark with four query scenarios:
1. Single-series point query     — ts[idx] random single-point access
2. Single-series segment query   — ts[start:end] contiguous slice
3. Multi-series aligned query    — tsdf.loc[t1:t2, [s1, s2, ...]] time-aligned
4. Single-series time-range query — tsdf.loc[t1:t2, [s]] by timestamp

Data is split into multiple time-sharded files to simulate real IoTDB storage.

Usage:
    python tests/benchmark_tsfile_vs_hf.py --scales small
    python tests/benchmark_tsfile_vs_hf.py --scales small medium large --plot
    python tests/benchmark_tsfile_vs_hf.py --skip-generate --scales medium
"""

import os
import sys
import gc
import time
import argparse
from dataclasses import dataclass, field
from typing import List, Callable

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from datasets import Dataset, disable_caching

# Disable HuggingFace result caching to ensure fair benchmarking
disable_caching()

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from iotdb_ai.tsfile.dataframe import TsFileDataFrame
from tsfile.utils import dataframe_to_tsfile

# ── Constants ────────────────────────────────────────────────────────────────

BASE_TS = 1769443200000  # 2026-01-28 00:00:00 UTC+8
BENCHMARK_DIR = os.path.join(os.path.dirname(__file__), "benchmark_data")

NUM_SHARDS = 5  # number of time-sharded files per scale

SCALE_CONFIGS = {
    "small":  {"num_devices": 5,  "num_fields": 3, "points_per_device": 1_000},
    "medium": {"num_devices": 20, "num_fields": 5, "points_per_device": 10_000},
    "large":  {"num_devices": 50, "num_fields": 5, "points_per_device": 50_000},
}

# File-count scaling: 1, 10, 20, ..., 100
FILE_COUNT_LIST = [1] + list(range(10, 101, 10))

# ── Benchmark Result ─────────────────────────────────────────────────────────

@dataclass
class BenchResult:
    name: str
    times: List[float] = field(default_factory=list)
    memory_mb: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def mean(self):
        return np.mean(self.times) if self.times else 0.0

    @property
    def std(self):
        return np.std(self.times) if self.times else 0.0


def measure(func: Callable, warmup: int = 1, iterations: int = 5):
    """Run func with warmup, return (times_list, memory_delta_mb)."""
    proc = psutil.Process(os.getpid())

    for _ in range(warmup):
        result = func()
        del result
        gc.collect()

    times = []
    gc.collect()
    mem_before = proc.memory_info().rss
    for _ in range(iterations):
        gc.collect()
        t0 = time.perf_counter()
        result = func()
        t1 = time.perf_counter()
        times.append(t1 - t0)
        del result
    gc.collect()
    mem_after = proc.memory_info().rss
    mem_delta = (mem_after - mem_before) / (1024 * 1024)
    return times, mem_delta


# ── Data Generation ──────────────────────────────────────────────────────────

def _generate_raw_data(cfg):
    """Generate raw numpy data for a given scale config."""
    np.random.seed(42)
    num_devices = cfg["num_devices"]
    num_fields = cfg["num_fields"]
    ppd = cfg["points_per_device"]
    field_names = [f"f{i}" for i in range(num_fields)]

    all_times = {}
    all_data = {}
    for dev_idx in range(num_devices):
        device_id = f"dev_{dev_idx:04d}"
        times = BASE_TS + np.arange(ppd, dtype=np.int64) * 1000
        all_times[device_id] = times
        all_data[device_id] = {
            fn: np.random.uniform(0, 100, ppd).round(2) for fn in field_names
        }
    return all_times, all_data, field_names


def _write_tsfile(all_times, all_data, field_names, output_path):
    """Write data to a single TsFile."""
    rows = []
    for device_id, times in all_times.items():
        df_dev = pd.DataFrame({"time": times, "device_id": device_id})
        for fn in field_names:
            df_dev[fn] = all_data[device_id][fn]
        rows.append(df_dev)
    df = pd.concat(rows, ignore_index=True)
    dataframe_to_tsfile(df, output_path, table_name="bench", tag_column=["device_id"])


def _write_parquet(all_times, all_data, field_names, output_path):
    """Write data to a single Parquet file."""
    col_time = []
    col_device = []
    col_fields = {fn: [] for fn in field_names}
    for device_id, times in all_times.items():
        col_time.append(times)
        col_device.extend([device_id] * len(times))
        for fn in field_names:
            col_fields[fn].append(all_data[device_id][fn])
    data_dict = {"time": np.concatenate(col_time), "device_id": col_device}
    for fn in field_names:
        data_dict[fn] = np.concatenate(col_fields[fn])
    ds = Dataset.from_dict(data_dict)
    ds.to_parquet(output_path)


def generate_benchmark_data(scale_name, cfg, output_dir, num_shards=None):
    """Generate time-sharded multi-file datasets in both formats."""
    if num_shards is None:
        num_shards = NUM_SHARDS

    scale_dir = os.path.join(output_dir, scale_name)
    ts_dir = os.path.join(scale_dir, "tsfile")
    pq_dir = os.path.join(scale_dir, "parquet")
    os.makedirs(ts_dir, exist_ok=True)
    os.makedirs(pq_dir, exist_ok=True)

    ppd = cfg["points_per_device"]
    total_rows = cfg["num_devices"] * ppd
    print(f"\n  [{scale_name}] {total_rows:,} rows "
          f"({cfg['num_devices']} devices x {cfg['num_fields']} fields x {ppd:,} pts) "
          f"x {num_shards} shards")

    # Check if already generated
    ts_paths = sorted(os.path.join(ts_dir, f) for f in os.listdir(ts_dir)
                      if f.endswith(".tsfile"))
    pq_paths = sorted(os.path.join(pq_dir, f) for f in os.listdir(pq_dir)
                      if f.endswith(".parquet"))
    if len(ts_paths) == num_shards and len(pq_paths) == num_shards:
        print(f"    Already generated ({num_shards} shards)")
        return {
            "tsfile_shards": ts_paths,
            "parquet_shards": pq_paths,
            "field_names": [f"f{i}" for i in range(cfg["num_fields"])],
            "cfg": cfg,
        }

    all_times, all_data, field_names = _generate_raw_data(cfg)

    # Split each device's data into num_shards time-based shards
    chunk_size = ppd // num_shards
    t0_gen = time.perf_counter()

    ts_paths = []
    pq_paths = []
    for shard_idx in range(num_shards):
        start = shard_idx * chunk_size
        end = ppd if shard_idx == num_shards - 1 else (shard_idx + 1) * chunk_size

        shard_times = {}
        shard_data = {}
        for device_id in all_times:
            shard_times[device_id] = all_times[device_id][start:end]
            shard_data[device_id] = {
                fn: all_data[device_id][fn][start:end] for fn in field_names
            }

        ts_path = os.path.join(ts_dir, f"shard_{shard_idx:02d}.tsfile")
        pq_path = os.path.join(pq_dir, f"shard_{shard_idx:02d}.parquet")

        _write_tsfile(shard_times, shard_data, field_names, ts_path)
        _write_parquet(shard_times, shard_data, field_names, pq_path)

        ts_paths.append(ts_path)
        pq_paths.append(pq_path)

    elapsed = time.perf_counter() - t0_gen
    ts_total = sum(os.path.getsize(p) for p in ts_paths)
    pq_total = sum(os.path.getsize(p) for p in pq_paths)
    print(f"    Generated in {elapsed:.1f}s  "
          f"TsFile {ts_total/(1024*1024):.1f}MB  Parquet {pq_total/(1024*1024):.1f}MB")

    return {
        "tsfile_shards": ts_paths,
        "parquet_shards": pq_paths,
        "field_names": field_names,
        "cfg": cfg,
    }


def generate_file_count_data(cfg, output_dir, file_counts):
    """
    Generate datasets with variable file counts for file-count scaling experiment.

    Each file contains exactly ONE device (one table). File count = device count.
    points_per_device stays constant, so total data grows with file count.
    Returns dict: {file_count: paths_dict}.
    """
    np.random.seed(42)
    num_fields = cfg["num_fields"]
    ppd = cfg["points_per_device"]
    field_names = [f"f{i}" for i in range(num_fields)]
    max_devices = max(file_counts)

    # Pre-generate data for all possible devices
    all_device_times = {}
    all_device_data = {}
    for dev_idx in range(max_devices):
        device_id = f"dev_{dev_idx:04d}"
        times = BASE_TS + np.arange(ppd, dtype=np.int64) * 1000
        all_device_times[device_id] = times
        all_device_data[device_id] = {
            fn: np.random.uniform(0, 100, ppd).round(2) for fn in field_names
        }

    results = {}
    for n_files in file_counts:
        scale_name = f"fc_{n_files:03d}"
        scale_dir = os.path.join(output_dir, scale_name)
        ts_dir = os.path.join(scale_dir, "tsfile")
        pq_dir = os.path.join(scale_dir, "parquet")
        os.makedirs(ts_dir, exist_ok=True)
        os.makedirs(pq_dir, exist_ok=True)

        total_rows = n_files * ppd
        print(f"\n  [{scale_name}] {total_rows:,} rows "
              f"({n_files} devices x {num_fields} fields x {ppd:,} pts) "
              f"x {n_files} files (1 device/file)")

        # Check if already generated
        ts_paths = sorted(os.path.join(ts_dir, f) for f in os.listdir(ts_dir)
                          if f.endswith(".tsfile"))
        pq_paths = sorted(os.path.join(pq_dir, f) for f in os.listdir(pq_dir)
                          if f.endswith(".parquet"))
        if len(ts_paths) == n_files and len(pq_paths) == n_files:
            print(f"    Already generated ({n_files} files)")
            results[n_files] = {
                "tsfile_shards": ts_paths,
                "parquet_shards": pq_paths,
                "field_names": field_names,
                "cfg": {**cfg, "num_devices": n_files},
            }
            continue

        t0_gen = time.perf_counter()
        ts_paths = []
        pq_paths = []
        for dev_idx in range(n_files):
            device_id = f"dev_{dev_idx:04d}"
            times = all_device_times[device_id]
            data = all_device_data[device_id]

            ts_path = os.path.join(ts_dir, f"dev_{dev_idx:04d}.tsfile")
            pq_path = os.path.join(pq_dir, f"dev_{dev_idx:04d}.parquet")

            # Write TsFile: single device per file
            _write_tsfile(
                {device_id: times},
                {device_id: data},
                field_names, ts_path,
            )
            # Write Parquet: single device per file
            _write_parquet(
                {device_id: times},
                {device_id: data},
                field_names, pq_path,
            )

            ts_paths.append(ts_path)
            pq_paths.append(pq_path)

        elapsed = time.perf_counter() - t0_gen
        ts_total = sum(os.path.getsize(p) for p in ts_paths)
        pq_total = sum(os.path.getsize(p) for p in pq_paths)
        print(f"    Generated in {elapsed:.1f}s  "
              f"TsFile {ts_total/(1024*1024):.1f}MB  Parquet {pq_total/(1024*1024):.1f}MB")

        results[n_files] = {
            "tsfile_shards": ts_paths,
            "parquet_shards": pq_paths,
            "field_names": field_names,
            "cfg": {**cfg, "num_devices": n_files},
        }

    return results


# ── Correctness Verification ─────────────────────────────────────────────────

def verify_correctness(paths):
    """
    Verify that TsFile, HF Dataset, and PyArrow return identical data
    when querying across multiple files.
    """
    cfg = paths["cfg"]
    ppd = cfg["points_per_device"]
    field_names = paths["field_names"]
    first_field = field_names[0]
    errors = []

    print("    Verifying correctness...")

    # Load multi-file datasets
    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    ds = Dataset.from_parquet(paths["parquet_shards"])
    ds_dev = ds.filter(lambda x: x["device_id"] == "dev_0000", num_proc=1)
    arrow_table = pq.read_table(paths["parquet_shards"],
                                filters=[("device_id", "=", "dev_0000")])

    first_series = tsdf.list_timeseries()[0]
    ts_obj = tsdf[first_series]

    # 1. Verify length
    ts_len = len(ts_obj)
    hf_len = len(ds_dev)
    ar_len = arrow_table.num_rows
    if not (ts_len == hf_len == ar_len):
        errors.append(f"Length mismatch: TsFile={ts_len}, HF={hf_len}, Arrow={ar_len}")

    # 2. Verify point values (sample 20 random points)
    np.random.seed(999)
    n = min(ts_len, hf_len, ar_len)
    check_indices = np.random.randint(0, n, size=20)
    for idx in check_indices:
        idx = int(idx)
        ts_val = ts_obj[idx]
        hf_val = ds_dev[idx][first_field]
        ar_val = arrow_table.column(first_field)[idx].as_py()
        if not (np.isclose(ts_val, hf_val, atol=1e-6) and
                np.isclose(ts_val, ar_val, atol=1e-6)):
            errors.append(
                f"Point[{idx}] mismatch: TsFile={ts_val}, HF={hf_val}, Arrow={ar_val}")

    # 3. Verify segment across shard boundary
    # Pick a segment that spans two shards
    chunk_size = ppd // NUM_SHARDS
    boundary = chunk_size - 5
    seg_len = 20  # 10 points in shard 0, 10 in shard 1
    if boundary > 0 and boundary + seg_len <= ts_len:
        ts_seg = ts_obj[boundary:boundary + seg_len]
        hf_seg = ds_dev[boundary:boundary + seg_len][first_field]
        ar_seg = arrow_table.column(first_field).slice(boundary, seg_len).to_numpy()
        if not np.allclose(ts_seg, hf_seg, atol=1e-6):
            errors.append(f"Cross-shard segment TsFile vs HF mismatch")
        if not np.allclose(ts_seg, ar_seg, atol=1e-6):
            errors.append(f"Cross-shard segment TsFile vs Arrow mismatch")

    # 4. Verify time-range query (10%)
    num_points = max(1, ppd // 10)
    start_ts = BASE_TS
    end_ts = BASE_TS + (num_points - 1) * 1000

    ts_result = tsdf.loc[start_ts:end_ts, [first_series]]
    ts_vals = ts_result.values[:, 0]

    ar_tr = pq.read_table(paths["parquet_shards"],
                          filters=[("time", ">=", start_ts), ("time", "<=", end_ts),
                                   ("device_id", "=", "dev_0000")],
                          columns=["time", first_field])
    ar_vals = ar_tr.column(first_field).to_numpy()

    if len(ts_vals) != len(ar_vals):
        errors.append(f"Time-range length mismatch: TsFile={len(ts_vals)}, Arrow={len(ar_vals)}")
    elif not np.allclose(ts_vals, ar_vals, atol=1e-6):
        mismatches = np.where(~np.isclose(ts_vals, ar_vals, atol=1e-6))[0]
        errors.append(f"Time-range value mismatch at {len(mismatches)} positions")

    # 5. Verify multi-series aligned query
    if len(tsdf.list_timeseries()) >= 2:
        two_series = tsdf.list_timeseries()[:2]
        ts_aligned = tsdf.loc[start_ts:end_ts, two_series]
        if ts_aligned.values.shape[1] != 2:
            errors.append(f"Aligned query returned {ts_aligned.values.shape[1]} cols, expected 2")
        for col_idx in range(ts_aligned.values.shape[1]):
            if np.all(np.isnan(ts_aligned.values[:, col_idx])):
                errors.append(f"Aligned query col {col_idx} is all NaN")

    tsdf.close()

    if errors:
        print("    VERIFICATION FAILED:")
        for e in errors:
            print(f"      - {e}")
        raise AssertionError(f"Correctness verification failed with {len(errors)} error(s)")
    else:
        print(f"    Verification passed ({NUM_SHARDS} shards, cross-shard queries correct)")


# ── Benchmark 1: Single-Series Point Query ───────────────────────────────────

def bench_point_query(paths, iterations):
    """
    单序列点查询: ts[idx] — 随机单点访问（跨多文件）
    """
    cfg = paths["cfg"]
    first_field = paths["field_names"][0]

    # TsFile: multi-file
    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    first_series = tsdf.list_timeseries()[0]
    ts_obj = tsdf[first_series]
    ts_len = len(ts_obj)

    # HF: multi-file
    ds = Dataset.from_parquet(paths["parquet_shards"])
    ds_dev = ds.filter(lambda x: x["device_id"] == "dev_0000", num_proc=1)

    # Arrow: multi-file
    arrow_table = pq.read_table(paths["parquet_shards"],
                                filters=[("device_id", "=", "dev_0000")])
    arrow_col = arrow_table.column(first_field)

    np.random.seed(123)
    num_queries = min(200, ts_len)
    indices = np.random.randint(0, min(ts_len, len(ds_dev)), size=num_queries)

    def ts_point():
        for idx in indices:
            _ = ts_obj[int(idx)]

    def hf_point():
        for idx in indices:
            _ = ds_dev[int(idx)][first_field]

    def arrow_point():
        for idx in indices:
            _ = arrow_col[int(idx)].as_py()

    ts_times, _ = measure(ts_point, warmup=0, iterations=iterations)
    hf_times, _ = measure(hf_point, warmup=0, iterations=iterations)
    ar_times, _ = measure(arrow_point, warmup=0, iterations=iterations)

    tsdf.close()

    return {
        "tsfile": BenchResult("TsFile", ts_times),
        "hf": BenchResult("HF Dataset", hf_times),
        "arrow": BenchResult("PyArrow", ar_times),
        "num_queries": num_queries,
    }


# ── Benchmark 2: Single-Series Segment Query ─────────────────────────────────

def bench_segment_query(paths, iterations):
    """
    单序列段查询: ts[start:end] — 连续切片（可能跨分片）
    """
    cfg = paths["cfg"]
    ppd = cfg["points_per_device"]
    first_field = paths["field_names"][0]

    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    first_series = tsdf.list_timeseries()[0]
    ts_obj = tsdf[first_series]
    ts_len = len(ts_obj)

    ds = Dataset.from_parquet(paths["parquet_shards"])
    ds_dev = ds.filter(lambda x: x["device_id"] == "dev_0000", num_proc=1)

    arrow_table = pq.read_table(paths["parquet_shards"],
                                filters=[("device_id", "=", "dev_0000")])
    arrow_col = arrow_table.column(first_field)

    # Segment sizes including one that crosses shard boundary
    chunk_size = ppd // NUM_SHARDS
    segment_sizes = [100, 1000]
    ten_pct = max(1, ppd // 10)
    if ten_pct > 1000:
        segment_sizes.append(ten_pct)

    results = {}
    for seg_len in segment_sizes:
        if seg_len > ts_len:
            continue
        # Start near shard boundary to test cross-shard reads
        start = max(0, chunk_size - seg_len // 2)

        def ts_seg(s=start, l=seg_len):
            return ts_obj[s:s + l]

        def hf_seg(s=start, l=seg_len):
            return ds_dev[s:s + l][first_field]

        def arrow_seg(s=start, l=seg_len):
            return arrow_col.slice(s, l).to_numpy()

        ts_times, _ = measure(ts_seg, warmup=0, iterations=iterations)
        hf_times, _ = measure(hf_seg, warmup=0, iterations=iterations)
        ar_times, _ = measure(arrow_seg, warmup=0, iterations=iterations)

        label = f"{seg_len:,}" if seg_len != ten_pct else f"{seg_len:,} (10%)"
        results[seg_len] = {
            "tsfile": BenchResult("TsFile", ts_times),
            "hf": BenchResult("HF Dataset", hf_times),
            "arrow": BenchResult("PyArrow", ar_times),
            "label": label,
        }

    tsdf.close()
    return results


# ── Benchmark 3: Multi-Series Aligned Time-Range Query ───────────────────────

def bench_multi_aligned(paths, iterations):
    """
    多序列对齐时间段查询: tsdf.loc[t1:t2, [s1, s2, ...]]（跨多文件）
    """
    cfg = paths["cfg"]
    ppd = cfg["points_per_device"]
    field_names = paths["field_names"]

    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    all_series = tsdf.list_timeseries()
    ds = Dataset.from_parquet(paths["parquet_shards"])

    series_groups = {
        "2 series": all_series[:2],
        "5 series": all_series[:min(5, len(all_series))],
    }
    if len(all_series) > 10:
        series_groups["10 series"] = all_series[:10]

    selectivities = {"1%": 0.01, "10%": 0.10, "50%": 0.50}

    results = {}
    for sel_name, sel in selectivities.items():
        num_points = max(1, int(ppd * sel))
        start_ts = BASE_TS
        end_ts = BASE_TS + (num_points - 1) * 1000

        for grp_name, series_list in series_groups.items():
            key = f"{sel_name} x {grp_name}"

            def ts_query(s=start_ts, e=end_ts, sl=series_list):
                return tsdf.loc[s:e, sl]

            def hf_query(s=start_ts, e=end_ts):
                return ds.filter(lambda x: x["time"] >= s and x["time"] <= e)

            def arrow_query(s=start_ts, e=end_ts):
                return pq.read_table(paths["parquet_shards"],
                                     filters=[("time", ">=", s), ("time", "<=", e)])

            ts_times, _ = measure(ts_query, warmup=0, iterations=iterations)
            hf_times, _ = measure(hf_query, warmup=0, iterations=iterations)
            ar_times, _ = measure(arrow_query, warmup=0, iterations=iterations)

            results[key] = {
                "tsfile": BenchResult("TsFile", ts_times),
                "hf": BenchResult("HF Dataset", hf_times),
                "arrow": BenchResult("PyArrow", ar_times),
                "num_points": num_points,
                "num_series": len(series_list),
            }

    tsdf.close()
    return results


# ── Benchmark 4: Single-Series Time-Range Query ──────────────────────────────

def bench_single_time_range(paths, iterations):
    """
    单序列时间段查询: tsdf.loc[t1:t2, [series]]（跨多文件）
    """
    cfg = paths["cfg"]
    ppd = cfg["points_per_device"]
    first_field = paths["field_names"][0]

    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    first_series = tsdf.list_timeseries()[0]

    ds = Dataset.from_parquet(paths["parquet_shards"])

    selectivities = {"1%": 0.01, "10%": 0.10, "50%": 0.50}
    results = {}

    for sel_name, sel in selectivities.items():
        num_points = max(1, int(ppd * sel))
        start_ts = BASE_TS
        end_ts = BASE_TS + (num_points - 1) * 1000

        def ts_query(s=start_ts, e=end_ts, sn=first_series):
            return tsdf.loc[s:e, [sn]]

        def hf_query(s=start_ts, e=end_ts):
            return ds.filter(
                lambda x: x["time"] >= s and x["time"] <= e
                           and x["device_id"] == "dev_0000"
            )

        def arrow_query(s=start_ts, e=end_ts):
            return pq.read_table(
                paths["parquet_shards"],
                filters=[("time", ">=", s), ("time", "<=", e),
                         ("device_id", "=", "dev_0000")],
                columns=["time", first_field],
            )

        ts_times, _ = measure(ts_query, warmup=0, iterations=iterations)
        hf_times, _ = measure(hf_query, warmup=0, iterations=iterations)
        ar_times, _ = measure(arrow_query, warmup=0, iterations=iterations)

        results[sel_name] = {
            "tsfile": BenchResult("TsFile", ts_times),
            "hf": BenchResult("HF Dataset", hf_times),
            "arrow": BenchResult("PyArrow", ar_times),
            "num_points": num_points,
        }

    tsdf.close()
    return results


# ── Benchmark 5: File-Count Scaling ──────────────────────────────────────────

def bench_file_count_scaling(fc_paths_dict, iterations):
    """
    文件数量扩展性实验：每文件一个设备，文件数=设备数。
    每设备数据量不变，总数据量随文件数线性增长。
    测试 5 个场景下的延迟随文件数变化的趋势。
    """
    results = {}

    for n_files, paths in sorted(fc_paths_dict.items()):
        cfg = paths["cfg"]
        ppd = cfg["points_per_device"]
        first_field = paths["field_names"][0]
        num_fields = len(paths["field_names"])

        print(f"    [{n_files} files, {n_files} devices, "
              f"{n_files * ppd:,} total rows] ...")
        entry = {"n_files": n_files}

        # --- Load phase ---
        t0 = time.perf_counter()
        tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
        ts_load = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = Dataset.from_parquet(paths["parquet_shards"])
        hf_load = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = pq.read_table(paths["parquet_shards"])
        ar_load = time.perf_counter() - t0

        entry["load"] = {
            "tsfile": BenchResult("TsFile", [ts_load]),
            "hf": BenchResult("HF Dataset", [hf_load]),
            "arrow": BenchResult("PyArrow", [ar_load]),
        }

        first_series = tsdf.list_timeseries()[0]
        ts_obj = tsdf[first_series]
        ts_len = len(ts_obj)

        # For point/segment: pre-compute timestamps for HF/Arrow time-based queries
        ts_timestamps = ts_obj.timestamps
        pq_shard_paths = paths["parquet_shards"]

        # --- 1. Point query (100 random for TsFile/Arrow, 10 for HF) ---
        np.random.seed(123)
        n_queries = min(100, ts_len)
        indices = np.random.randint(0, ts_len, size=n_queries)
        # Pre-compute the timestamps for these indices
        query_timestamps = ts_timestamps[indices]
        # HF point query is very slow (full scan per query), use fewer
        hf_n_queries = min(10, n_queries)
        hf_query_timestamps = query_timestamps[:hf_n_queries]

        def ts_pt():
            for idx in indices:
                _ = ts_obj[int(idx)]

        def hf_pt():
            """Each query: from_parquet -> filter by timestamp + device."""
            for ts_val in hf_query_timestamps:
                t = int(ts_val)
                _ds = Dataset.from_parquet(pq_shard_paths)
                row = _ds.filter(
                    lambda x: x["time"] == t and x["device_id"] == "dev_0000"
                )
                _ = row[0][first_field] if len(row) > 0 else None

        def ar_pt():
            """Each query: read_table with exact timestamp filter."""
            for ts_val in query_timestamps:
                t = int(ts_val)
                tbl = pq.read_table(pq_shard_paths,
                                    filters=[("time", "=", t),
                                             ("device_id", "=", "dev_0000")],
                                    columns=[first_field])
                _ = tbl.column(first_field)[0].as_py() if tbl.num_rows > 0 else None

        ts_t, _ = measure(ts_pt, warmup=0, iterations=iterations)
        hf_t, _ = measure(hf_pt, warmup=0, iterations=1)  # HF per-file is very slow, 1 iter
        ar_t, _ = measure(ar_pt, warmup=0, iterations=iterations)

        # Normalize HF to per-query and scale to n_queries for fair comparison
        hf_per_query = hf_t[0] / hf_n_queries
        hf_t_normalized = [hf_per_query * n_queries]

        entry["point"] = {
            "tsfile": BenchResult("TsFile", ts_t),
            "hf": BenchResult("HF Dataset", hf_t_normalized),
            "arrow": BenchResult("PyArrow", ar_t),
            "num_queries": n_queries,
        }

        # --- 2. Segment query (10% of data, time-range based) ---
        seg_len = max(1, ppd // 10)
        seg_start_ts = int(ts_timestamps[0])
        seg_end_ts = int(ts_timestamps[min(seg_len - 1, ts_len - 1)])

        def ts_seg():
            return ts_obj[0:seg_len]

        def hf_seg():
            _ds = Dataset.from_parquet(pq_shard_paths)
            return _ds.filter(
                lambda x: x["time"] >= seg_start_ts and x["time"] <= seg_end_ts
                           and x["device_id"] == "dev_0000"
            )

        def ar_seg():
            return pq.read_table(
                pq_shard_paths,
                filters=[("time", ">=", seg_start_ts), ("time", "<=", seg_end_ts),
                         ("device_id", "=", "dev_0000")],
                columns=["time", first_field],
            )

        ts_t, _ = measure(ts_seg, warmup=0, iterations=iterations)
        hf_t, _ = measure(hf_seg, warmup=0, iterations=iterations)
        ar_t, _ = measure(ar_seg, warmup=0, iterations=iterations)
        entry["segment"] = {
            "tsfile": BenchResult("TsFile", ts_t),
            "hf": BenchResult("HF Dataset", hf_t),
            "arrow": BenchResult("PyArrow", ar_t),
            "seg_len": seg_len,
        }

        # --- 3. Single-series time-range (10%) ---
        num_pts = max(1, ppd // 10)
        start_ts = BASE_TS
        end_ts = BASE_TS + (num_pts - 1) * 1000

        def ts_tr():
            return tsdf.loc[start_ts:end_ts, [first_series]]

        def hf_tr():
            _ds = Dataset.from_parquet(pq_shard_paths)
            return _ds.filter(
                lambda x: x["time"] >= start_ts and x["time"] <= end_ts
                           and x["device_id"] == "dev_0000"
            )

        def ar_tr():
            return pq.read_table(
                pq_shard_paths,
                filters=[("time", ">=", start_ts), ("time", "<=", end_ts),
                         ("device_id", "=", "dev_0000")],
                columns=["time", first_field],
            )

        ts_t, _ = measure(ts_tr, warmup=0, iterations=iterations)
        hf_t, _ = measure(hf_tr, warmup=0, iterations=iterations)
        ar_t, _ = measure(ar_tr, warmup=0, iterations=iterations)
        entry["time_range"] = {
            "tsfile": BenchResult("TsFile", ts_t),
            "hf": BenchResult("HF Dataset", hf_t),
            "arrow": BenchResult("PyArrow", ar_t),
            "num_points": num_pts,
        }

        # --- 4. Multi-series aligned (5 series, 10%) ---
        all_series = tsdf.list_timeseries()
        series_5 = all_series[:min(5, len(all_series))]

        def ts_ma():
            return tsdf.loc[start_ts:end_ts, series_5]

        def hf_ma():
            _ds = Dataset.from_parquet(pq_shard_paths)
            return _ds.filter(lambda x: x["time"] >= start_ts and x["time"] <= end_ts)

        def ar_ma():
            return pq.read_table(pq_shard_paths,
                                 filters=[("time", ">=", start_ts), ("time", "<=", end_ts)])

        ts_t, _ = measure(ts_ma, warmup=0, iterations=iterations)
        hf_t, _ = measure(hf_ma, warmup=0, iterations=iterations)
        ar_t, _ = measure(ar_ma, warmup=0, iterations=iterations)
        entry["multi_aligned"] = {
            "tsfile": BenchResult("TsFile", ts_t),
            "hf": BenchResult("HF Dataset", hf_t),
            "arrow": BenchResult("PyArrow", ar_t),
            "num_series": len(series_5),
            "num_points": num_pts,
        }

        tsdf.close()
        gc.collect()

        results[n_files] = entry

    return results


def print_file_count_results(fc_results, cfg):
    """Print file-count scaling results as a table."""
    ppd = cfg["points_per_device"]
    print_header(f"File-Count Scaling (1 device/file, {ppd:,} pts/device, "
                 f"{cfg['num_fields']} fields)")

    scenarios = [
        ("Load", "load"),
        ("Point Query", "point"),
        ("Segment Query (10%)", "segment"),
        ("Time-Range Query (10%)", "time_range"),
        ("Multi-Aligned (5 series, 10%)", "multi_aligned"),
    ]

    for scenario_name, scenario_key in scenarios:
        print(f"\n  {scenario_name}:")
        print(f"     {'Files':>6}  {'TotalRows':>12}  {'TsFile':>12}  {'HF Dataset':>12}  {'PyArrow':>12}")
        print(f"     {'-----':>6}  {'---------':>12}  {'------':>12}  {'----------':>12}  {'------':>12}")

        for n_files in sorted(fc_results.keys()):
            entry = fc_results[n_files]
            data = entry[scenario_key]
            total_rows = n_files * ppd
            ts_val = _fmt_time(data["tsfile"].mean)
            hf_val = _fmt_time(data["hf"].mean)
            ar_val = _fmt_time(data["arrow"].mean)
            print(f"     {n_files:>6}  {total_rows:>12,}  {ts_val:>12}  {hf_val:>12}  {ar_val:>12}")


def plot_file_count_results(fc_results, output_dir):
    """Generate file-count scaling charts."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n  matplotlib not installed, skipping file-count plots.")
        return

    os.makedirs(output_dir, exist_ok=True)
    file_counts = sorted(fc_results.keys())

    scenarios = [
        ("Load Time", "load"),
        ("Point Query (100 random)", "point"),
        ("Segment Query (10%)", "segment"),
        ("Time-Range Query (10%)", "time_range"),
        ("Multi-Aligned (5 series, 10%)", "multi_aligned"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for ax_idx, (title, key) in enumerate(scenarios):
        ax = axes[ax_idx]
        for fmt_key, label, marker, color in [
            ("tsfile", "TsFile", "o", "tab:blue"),
            ("hf", "HF Dataset", "s", "tab:orange"),
            ("arrow", "PyArrow", "^", "tab:green"),
        ]:
            vals = [fc_results[n][key][fmt_key].mean * 1000 for n in file_counts]
            ax.plot(file_counts, vals, marker=marker, label=label, color=color, linewidth=1.5)
        ax.set_xlabel("Number of Files")
        ax.set_ylabel("Latency (ms)")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Hide unused subplot
    axes[-1].set_visible(False)

    plt.suptitle("File-Count Scaling: 1 device/file, ppd constant, total data grows",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "file_count_scaling.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  File-count scaling chart saved to {output_dir}/file_count_scaling.png")


# ── Results Reporting ────────────────────────────────────────────────────────

def _fmt_time(seconds):
    if seconds < 0.001:
        return f"{seconds*1e6:.0f} us"
    elif seconds < 1.0:
        return f"{seconds*1e3:.2f} ms"
    else:
        return f"{seconds:.3f} s"


def _fmt_size(size_bytes):
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes/1024:.1f} KB"
    else:
        return f"{size_bytes/(1024*1024):.1f} MB"


def print_header(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def _print_3col_table(rows, headers=("Format", "Mean", "Std")):
    """Print a 3-column comparison table."""
    w0 = max(len(headers[0]), max(len(r[0]) for r in rows))
    print(f"     {headers[0]:<{w0}}  {headers[1]:>12}  {headers[2]:>10}")
    print(f"     {'-'*w0}  {'-'*12}  {'-'*10}")
    for name, mean, std in rows:
        print(f"     {name:<{w0}}  {_fmt_time(mean):>12}  {_fmt_time(std):>10}")


def print_results(scale_name, cfg, all_results):
    total_rows = cfg["num_devices"] * cfg["points_per_device"]
    ts_size = sum(os.path.getsize(p) for p in all_results["_paths"]["tsfile_shards"])
    pq_size = sum(os.path.getsize(p) for p in all_results["_paths"]["parquet_shards"])

    print_header(f"Results: {scale_name} ({total_rows:,} rows, "
                 f"{cfg['num_devices']} devices x {cfg['num_fields']} fields, "
                 f"{NUM_SHARDS} shards)")

    print(f"\n  File Size: TsFile {_fmt_size(ts_size)} | "
          f"Parquet {_fmt_size(pq_size)} | "
          f"ratio {ts_size/pq_size:.2f}x")

    # 1. Point query
    pq_res = all_results["point_query"]
    n = pq_res["num_queries"]
    print(f"\n  1. Single-Series Point Query (ts[idx], {n} random accesses)")
    rows = []
    for key in ["tsfile", "hf", "arrow"]:
        r = pq_res[key]
        rows.append((r.name, r.mean, r.std))
    _print_3col_table(rows, ("Format", "Total", "Std"))
    print(f"     Per-access: TsFile {_fmt_time(pq_res['tsfile'].mean/n)} | "
          f"HF {_fmt_time(pq_res['hf'].mean/n)} | "
          f"Arrow {_fmt_time(pq_res['arrow'].mean/n)}")

    # 2. Segment query
    seg_res = all_results["segment_query"]
    print(f"\n  2. Single-Series Segment Query (ts[start:end], cross-shard)")
    for seg_len, data in seg_res.items():
        label = data["label"]
        print(f"     Segment length = {label}:")
        rows = [(data[k].name, data[k].mean, data[k].std)
                for k in ["tsfile", "hf", "arrow"]]
        _print_3col_table(rows)

    # 3. Multi-series aligned
    ma_res = all_results["multi_aligned"]
    print(f"\n  3. Multi-Series Aligned Time-Range Query (tsdf.loc[t1:t2, series_list])")
    for key, data in ma_res.items():
        print(f"     {key} ({data['num_points']:,} pts x {data['num_series']} series):")
        rows = [(data[k].name, data[k].mean, data[k].std)
                for k in ["tsfile", "hf", "arrow"]]
        _print_3col_table(rows)

    # 4. Single-series time-range
    st_res = all_results["single_time_range"]
    print(f"\n  4. Single-Series Time-Range Query (tsdf.loc[t1:t2, [series]])")
    for sel_name, data in st_res.items():
        print(f"     Selectivity {sel_name} ({data['num_points']:,} points):")
        rows = [(data[k].name, data[k].mean, data[k].std)
                for k in ["tsfile", "hf", "arrow"]]
        _print_3col_table(rows)


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_results(all_scale_results, output_dir):
    """Generate matplotlib charts."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n  matplotlib not installed, skipping plots.")
        return

    os.makedirs(output_dir, exist_ok=True)
    scales = list(all_scale_results.keys())
    w = 0.25

    # 1. Point query per-access latency (log scale)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(scales))
    for i, key in enumerate(["tsfile", "hf", "arrow"]):
        vals = []
        for s in scales:
            r = all_scale_results[s]["point_query"]
            vals.append(r[key].mean / r["num_queries"] * 1e6)
        ax.bar(x + (i - 1) * w, vals, w,
               label=all_scale_results[scales[0]]["point_query"][key].name)
    ax.set_ylabel("Per-access latency (us)")
    ax.set_title("1. Single-Series Point Query (multi-file)")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_yscale("log")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "point_query.png"), dpi=150)
    plt.close()

    # 2. Segment query — largest segment per scale
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(scales))
    for i, key in enumerate(["tsfile", "hf", "arrow"]):
        vals = []
        for s in scales:
            seg_res = all_scale_results[s]["segment_query"]
            largest = max(seg_res.keys())
            vals.append(seg_res[largest][key].mean * 1e3)
        ax.bar(x + (i - 1) * w, vals, w,
               label=all_scale_results[scales[0]]["point_query"][key].name)
    ax.set_ylabel("Time (ms)")
    ax.set_title("2. Single-Series Segment Query (cross-shard)")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "segment_query.png"), dpi=150)
    plt.close()

    # 3. Multi-aligned — "10% x 5 series"
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(scales))
    for i, key in enumerate(["tsfile", "hf", "arrow"]):
        vals = []
        for s in scales:
            ma_res = all_scale_results[s]["multi_aligned"]
            target = None
            for k in ma_res:
                if "10%" in k and "5" in k:
                    target = k
                    break
            if target is None:
                target = list(ma_res.keys())[len(ma_res) // 2]
            vals.append(ma_res[target][key].mean * 1e3)
        ax.bar(x + (i - 1) * w, vals, w,
               label=all_scale_results[scales[0]]["point_query"][key].name)
    ax.set_ylabel("Time (ms)")
    ax.set_title("3. Multi-Series Aligned Query (multi-file)")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "multi_aligned.png"), dpi=150)
    plt.close()

    # 4. Single-series time-range per scale
    fig, axes = plt.subplots(1, len(scales), figsize=(5 * len(scales), 5),
                             squeeze=False)
    for si, s in enumerate(scales):
        ax = axes[0][si]
        st_res = all_scale_results[s]["single_time_range"]
        sel_names = list(st_res.keys())
        x = np.arange(len(sel_names))
        for i, key in enumerate(["tsfile", "hf", "arrow"]):
            vals = [st_res[sn][key].mean * 1e3 for sn in sel_names]
            ax.bar(x + (i - 1) * w, vals, w,
                   label=all_scale_results[scales[0]]["point_query"][key].name)
        ax.set_ylabel("Time (ms)")
        ax.set_title(f"4. Time-Range ({s})")
        ax.set_xticks(x)
        ax.set_xticklabels(sel_names)
        if si == 0:
            ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "single_time_range.png"), dpi=150)
    plt.close()

    print(f"\n  Charts saved to {output_dir}/")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark TsFileDataFrame vs HuggingFace Dataset (multi-file)")
    parser.add_argument("--scales", nargs="+", default=["small"],
                        choices=["small", "medium", "large"])
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--output-dir", default=BENCHMARK_DIR)
    parser.add_argument("--file-count-scaling", action="store_true",
                        help="Run file-count scaling experiment (1 to 100 files)")
    parser.add_argument("--fc-scale", default="medium",
                        choices=["small", "medium", "large"],
                        help="Data scale for file-count scaling experiment")
    args = parser.parse_args()

    print("=" * 70)
    print("  TsFileDataFrame vs HuggingFace Dataset Benchmark")
    print(f"  Multi-file ({NUM_SHARDS} shards) | 4 query scenarios")
    print("=" * 70)

    # Generate data
    scale_paths = {}
    if not args.file_count_scaling:
        print("\n  Preparing data...")
        for scale in args.scales:
            cfg = SCALE_CONFIGS[scale]
            scale_paths[scale] = generate_benchmark_data(scale, cfg, args.output_dir)

    # Run standard benchmarks
    all_scale_results = {}
    if not args.file_count_scaling:
        for scale in args.scales:
            cfg = SCALE_CONFIGS[scale]
            paths = scale_paths[scale]
            total_rows = cfg["num_devices"] * cfg["points_per_device"]
            print(f"\n  Running benchmarks for [{scale}] ({total_rows:,} rows, {NUM_SHARDS} shards)...")

            results = {"_paths": paths}

            verify_correctness(paths)

            print("    [1/4] Single-series point query...")
            results["point_query"] = bench_point_query(paths, args.iterations)

            print("    [2/4] Single-series segment query...")
            results["segment_query"] = bench_segment_query(paths, args.iterations)

            print("    [3/4] Multi-series aligned time-range query...")
            results["multi_aligned"] = bench_multi_aligned(paths, args.iterations)

            print("    [4/4] Single-series time-range query...")
            results["single_time_range"] = bench_single_time_range(paths, args.iterations)

            all_scale_results[scale] = results
            print_results(scale, cfg, results)

        if args.plot:
            plot_dir = os.path.join(args.output_dir, "plots")
            plot_results(all_scale_results, plot_dir)

    # File-count scaling experiment
    if args.file_count_scaling:
        fc_cfg = SCALE_CONFIGS[args.fc_scale]
        total_rows = fc_cfg["num_devices"] * fc_cfg["points_per_device"]
        print(f"\n  File-Count Scaling Experiment")
        print(f"  Data scale: {args.fc_scale} ({total_rows:,} rows)")
        print(f"  File counts: {FILE_COUNT_LIST}")
        print(f"\n  Generating datasets...")

        fc_paths = generate_file_count_data(fc_cfg, args.output_dir, FILE_COUNT_LIST)

        print(f"\n  Running file-count scaling benchmarks...")
        fc_results = bench_file_count_scaling(fc_paths, args.iterations)
        print_file_count_results(fc_results, fc_cfg)

        if args.plot:
            plot_dir = os.path.join(args.output_dir, "plots")
            plot_file_count_results(fc_results, plot_dir)

    print(f"\n{'='*70}")
    print(f"  Benchmark complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
