"""
data/generate.py — Synthetic dataset generation for all experiments.

This module is purely I/O: it writes TsFile and Parquet files to disk,
and checks correctness. No benchmark timing code lives here.

Generated files are cached on disk; re-running skips generation automatically.

HF Arrow format
---------------
HuggingFace Datasets saved with save_to_disk() are backed by memory-mapped
Arrow IPC files. load_from_disk() returns a Dataset without reading any data
into RAM; slices and filters trigger only the required page-faults.

One sub-directory is created per device:
    <data_dir>/<scale>/hf_arrow/dev_NNNN/
        dataset_info.json
        data-00000-of-00001.arrow
        ...

The PathsDict key "hf_arrow_dirs" maps device_id → directory path string so
that each scenario can call Dataset.load_from_disk(path) at setup time.
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pa_ds
import pyarrow.feather as pf
import pyarrow.parquet as pq

from tsfile import (
    TsFileTableWriter, TableSchema, ColumnSchema,
    ColumnCategory, TSDataType, Tablet,
)

from exp.config import BASE_TS, NUM_SHARDS, FILE_COUNT_LIST


# ── Type alias ────────────────────────────────────────────────────────────────

PathsDict = Dict  # {"tsfile_shards": [...], "parquet_shards": [...],
                  #  "arrow_ipc_shards": [...], "hf_arrow_dirs": {device_id: path},
                  #  "field_names": [...], "cfg": {...}}


# ── Raw data generation ───────────────────────────────────────────────────────

def _generate_raw_data(cfg: dict) -> Tuple[dict, dict, List[str]]:
    """Generate deterministic synthetic time-series data.

    Uses seed 42 for reproducibility across runs.

    Returns:
        all_times:   {device_id: np.ndarray of int64 timestamps (ms)}
        all_data:    {device_id: {field_name: np.ndarray of float64}}
        field_names: list of field column names
    """
    np.random.seed(42)
    num_devices = cfg["num_devices"]
    num_fields = cfg["num_fields"]
    ppd = cfg["points_per_device"]
    field_names = [f"f{i}" for i in range(num_fields)]

    all_times, all_data = {}, {}
    for dev_idx in range(num_devices):
        device_id = f"dev_{dev_idx:04d}"
        all_times[device_id] = BASE_TS + np.arange(ppd, dtype=np.int64) * 1000
        all_data[device_id] = {
            fn: np.random.uniform(0, 100, ppd).round(2) for fn in field_names
        }
    return all_times, all_data, field_names


def _write_tsfile(all_times: dict, all_data: dict, field_names: List[str], output_path: Path) -> None:
    """Write data to a single TsFile using the Tablet API.

    Removes any existing file first: TsFileWriter raises AlreadyExistsError
    if the target path already exists.
    """
    output_path = Path(output_path)
    if output_path.exists():
        output_path.unlink()
    col_schemas = [ColumnSchema("device_id", TSDataType.STRING, ColumnCategory.TAG)]
    for fn in field_names:
        col_schemas.append(ColumnSchema(fn, TSDataType.DOUBLE, ColumnCategory.FIELD))
    schema = TableSchema("bench", col_schemas)

    col_names = ["device_id"] + field_names
    col_types = [TSDataType.STRING] + [TSDataType.DOUBLE] * len(field_names)

    with TsFileTableWriter(str(output_path), schema) as writer:
        for device_id, times in all_times.items():
            n = len(times)
            tablet = Tablet(col_names, col_types, n)
            tablet.set_table_name("bench")
            tablet.set_timestamp_list(times.tolist())
            for i in range(n):
                tablet.add_value_by_name("device_id", i, device_id)
                for fn in field_names:
                    tablet.add_value_by_name(fn, i, float(all_data[device_id][fn][i]))
            writer.write_table(tablet)


def _write_parquet(all_times: dict, all_data: dict, field_names: List[str], output_path: Path) -> None:
    """Write data to a single Parquet file using PyArrow."""
    col_time = np.concatenate([all_times[d] for d in all_times])
    col_device = []
    for d, t in all_times.items():
        col_device.extend([d] * len(t))
    data_dict = {"time": col_time, "device_id": col_device}
    for fn in field_names:
        data_dict[fn] = np.concatenate([all_data[d][fn] for d in all_data])
    table = pa.table(data_dict)
    pq.write_table(table, str(output_path))


def _write_arrow_ipc(all_times: dict, all_data: dict, field_names: List[str], output_path: Path) -> None:
    """Write data to an Arrow IPC (Feather v2) file using PyArrow."""
    col_time = np.concatenate([all_times[d] for d in all_times])
    col_device = []
    for d, t in all_times.items():
        col_device.extend([d] * len(t))
    data_dict = {"time": col_time, "device_id": col_device}
    for fn in field_names:
        data_dict[fn] = np.concatenate([all_data[d][fn] for d in all_data])
    table = pa.table(data_dict)
    pf.write_feather(table, str(output_path), compression="uncompressed")


def _write_hf_arrow(all_times: dict, all_data: dict, field_names: List[str],
                    output_dir: Path) -> Dict[str, str]:
    """Write per-device HuggingFace Arrow datasets using save_to_disk().

    Each device gets its own sub-directory so that load_from_disk() returns a
    memory-mapped Dataset backed by a single contiguous Arrow file — enabling
    O(1) mmap slice access without loading all data into RAM.

    Directory layout:
        <output_dir>/dev_NNNN/
            dataset_info.json
            data-00000-of-00001.arrow

    Args:
        all_times:  {device_id: np.ndarray of int64 timestamps}
        all_data:   {device_id: {field_name: np.ndarray}}
        field_names: ordered list of field column names
        output_dir: root directory; per-device sub-dirs created here

    Returns:
        {device_id: str(path)} mapping for PathsDict["hf_arrow_dirs"]
    """
    from datasets import Dataset

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_dirs: Dict[str, str] = {}

    for device_id, times in all_times.items():
        dev_dir = output_dir / device_id
        # Cache: skip if already written (presence of dataset_info.json)
        if (dev_dir / "dataset_info.json").exists():
            hf_dirs[device_id] = str(dev_dir)
            continue

        data_dict = {
            "time": times.tolist(),
            "device_id": [device_id] * len(times),
        }
        for fn in field_names:
            data_dict[fn] = all_data[device_id][fn].tolist()

        ds = Dataset.from_dict(data_dict)
        ds.save_to_disk(str(dev_dir))
        hf_dirs[device_id] = str(dev_dir)

    return hf_dirs


def _make_paths_dict(ts_paths: List[Path], pq_paths: List[Path], cfg: dict,
                     arrow_ipc_paths: List[Path] = None,
                     hf_arrow_dirs: Dict[str, str] = None) -> PathsDict:
    field_names = [f"f{i}" for i in range(cfg["num_fields"])]
    return {
        "tsfile_shards":    [str(p) for p in ts_paths],
        "parquet_shards":   [str(p) for p in pq_paths],
        "arrow_ipc_shards": [str(p) for p in (arrow_ipc_paths or [])],
        "hf_arrow_dirs":    hf_arrow_dirs or {},
        "field_names":      field_names,
        "cfg":              cfg,
    }


# ── Scale-benchmark data (5 time shards per scale) ────────────────────────────

def generate_shard_data(scale_name: str, cfg: dict, data_dir: Path) -> PathsDict:
    """Generate time-sharded datasets for the scale_benchmark experiment.

    Creates NUM_SHARDS TsFile, Parquet, and Arrow IPC files, plus one
    HF Arrow directory per device, under:
        <data_dir>/<scale_name>/tsfile/shard_NN.tsfile
        <data_dir>/<scale_name>/parquet/shard_NN.parquet
        <data_dir>/<scale_name>/arrow_ipc/shard_NN.arrow
        <data_dir>/<scale_name>/hf_arrow/dev_NNNN/  (save_to_disk, mmap)

    Files are cached: if the correct count already exists, generation is skipped.

    Args:
        scale_name: One of "small", "medium", "large".
        cfg:        Matching entry from SCALE_CONFIGS.
        data_dir:   Root data directory (DATA_DIR from config).

    Returns:
        PathsDict with tsfile_shards, parquet_shards, arrow_ipc_shards,
        hf_arrow_dirs, field_names, cfg.
    """
    scale_dir = Path(data_dir) / scale_name
    ts_dir   = scale_dir / "tsfile"
    pq_dir   = scale_dir / "parquet"
    ipc_dir  = scale_dir / "arrow_ipc"
    hf_dir   = scale_dir / "hf_arrow"
    ts_dir.mkdir(parents=True, exist_ok=True)
    pq_dir.mkdir(parents=True, exist_ok=True)
    ipc_dir.mkdir(parents=True, exist_ok=True)
    hf_dir.mkdir(parents=True, exist_ok=True)

    ppd = cfg["points_per_device"]
    total_rows = cfg["num_devices"] * ppd
    print(f"\n  [{scale_name}] {total_rows:,} rows "
          f"({cfg['num_devices']} dev × {cfg['num_fields']} fields × {ppd:,} pts) "
          f"× {NUM_SHARDS} shards")

    ts_paths  = sorted(ts_dir.glob("*.tsfile"))
    pq_paths  = sorted(pq_dir.glob("*.parquet"))
    ipc_paths = sorted(ipc_dir.glob("*.arrow"))
    num_hf_devs = sum(1 for d in hf_dir.iterdir() if (d / "dataset_info.json").exists()) if hf_dir.exists() else 0
    if (len(ts_paths) == NUM_SHARDS and len(pq_paths) == NUM_SHARDS
            and len(ipc_paths) == NUM_SHARDS and num_hf_devs == cfg["num_devices"]):
        print(f"    Cached ({NUM_SHARDS} shards)")
        hf_dirs = {d.name: str(d) for d in sorted(hf_dir.iterdir()) if d.is_dir()}
        return _make_paths_dict(ts_paths, pq_paths, cfg, ipc_paths, hf_dirs)

    all_times, all_data, field_names = _generate_raw_data(cfg)
    chunk_size = ppd // NUM_SHARDS
    t0 = time.perf_counter()
    ts_paths, pq_paths, ipc_paths = [], [], []

    for shard_idx in range(NUM_SHARDS):
        start = shard_idx * chunk_size
        end = ppd if shard_idx == NUM_SHARDS - 1 else (shard_idx + 1) * chunk_size
        shard_times = {d: all_times[d][start:end] for d in all_times}
        shard_data  = {d: {fn: all_data[d][fn][start:end] for fn in field_names} for d in all_data}

        ts_path  = ts_dir  / f"shard_{shard_idx:02d}.tsfile"
        pq_path  = pq_dir  / f"shard_{shard_idx:02d}.parquet"
        ipc_path = ipc_dir / f"shard_{shard_idx:02d}.arrow"
        _write_tsfile(shard_times, shard_data, field_names, ts_path)
        _write_parquet(shard_times, shard_data, field_names, pq_path)
        _write_arrow_ipc(shard_times, shard_data, field_names, ipc_path)
        ts_paths.append(ts_path)
        pq_paths.append(pq_path)
        ipc_paths.append(ipc_path)

    # HF Arrow: write full per-device data (not sharded) for mmap access
    hf_dirs = _write_hf_arrow(all_times, all_data, field_names, hf_dir)

    elapsed = time.perf_counter() - t0
    ts_mb  = sum(p.stat().st_size for p in ts_paths)  / 1024 / 1024
    pq_mb  = sum(p.stat().st_size for p in pq_paths)  / 1024 / 1024
    ipc_mb = sum(p.stat().st_size for p in ipc_paths) / 1024 / 1024
    print(f"    Generated in {elapsed:.1f}s — "
          f"TsFile {ts_mb:.1f} MB, Parquet {pq_mb:.1f} MB, Arrow IPC {ipc_mb:.1f} MB")
    return _make_paths_dict(ts_paths, pq_paths, cfg, ipc_paths, hf_dirs)


# ── Device-shard data (1 device per file, time-sharded) ────────────────────────

def generate_device_shard_data(scale_name: str, cfg: dict, data_dir: Path) -> PathsDict:
    """Generate device-sharded datasets for the scale_benchmark experiment.

    Creates one file per (device, time-shard) pair, plus one HF Arrow
    directory per device (full data, not sharded) under:
        <data_dir>/<scale_name>_device/tsfile/dev_NNNN_shard_NN.tsfile
        <data_dir>/<scale_name>_device/parquet/dev_NNNN_shard_NN.parquet
        <data_dir>/<scale_name>_device/arrow_ipc/dev_NNNN_shard_NN.arrow
        <data_dir>/<scale_name>_device/hf_arrow/dev_NNNN/

    Each file contains exactly one device's data for one time slice.
    Total file count = num_devices × NUM_SHARDS.

    Files are cached: if the correct count already exists, generation is skipped.

    Args:
        scale_name: One of "small", "medium", "large".
        cfg:        Matching entry from SCALE_CONFIGS.
        data_dir:   Root data directory (DATA_DIR from config).

    Returns:
        PathsDict with tsfile_shards, parquet_shards, arrow_ipc_shards,
        hf_arrow_dirs, field_names, cfg.
    """
    scale_dir = Path(data_dir) / f"{scale_name}_device"
    ts_dir   = scale_dir / "tsfile"
    pq_dir   = scale_dir / "parquet"
    ipc_dir  = scale_dir / "arrow_ipc"
    hf_dir   = scale_dir / "hf_arrow"
    ts_dir.mkdir(parents=True, exist_ok=True)
    pq_dir.mkdir(parents=True, exist_ok=True)
    ipc_dir.mkdir(parents=True, exist_ok=True)
    hf_dir.mkdir(parents=True, exist_ok=True)

    num_devices = cfg["num_devices"]
    ppd = cfg["points_per_device"]
    total_rows = num_devices * ppd
    expected_files = num_devices * NUM_SHARDS
    print(f"\n  [{scale_name}] {total_rows:,} rows "
          f"({num_devices} dev × {cfg['num_fields']} fields × {ppd:,} pts) "
          f"× {expected_files} device-shards ({num_devices} dev × {NUM_SHARDS} shards)")

    ts_paths  = sorted(ts_dir.glob("*.tsfile"))
    pq_paths  = sorted(pq_dir.glob("*.parquet"))
    ipc_paths = sorted(ipc_dir.glob("*.arrow"))
    num_hf_devs = sum(1 for d in hf_dir.iterdir() if (d / "dataset_info.json").exists()) if hf_dir.exists() else 0
    if (len(ts_paths) == expected_files and len(pq_paths) == expected_files
            and len(ipc_paths) == expected_files and num_hf_devs == num_devices):
        print(f"    Cached ({expected_files} device-shards)")
        hf_dirs = {d.name: str(d) for d in sorted(hf_dir.iterdir()) if d.is_dir()}
        return _make_paths_dict(ts_paths, pq_paths, cfg, ipc_paths, hf_dirs)

    all_times, all_data, field_names = _generate_raw_data(cfg)
    chunk_size = ppd // NUM_SHARDS
    t0 = time.perf_counter()
    ts_paths, pq_paths, ipc_paths = [], [], []

    for device_id in sorted(all_times.keys()):
        for shard_idx in range(NUM_SHARDS):
            start = shard_idx * chunk_size
            end = ppd if shard_idx == NUM_SHARDS - 1 else (shard_idx + 1) * chunk_size
            t_map = {device_id: all_times[device_id][start:end]}
            d_map = {device_id: {fn: all_data[device_id][fn][start:end] for fn in field_names}}

            ts_path  = ts_dir  / f"{device_id}_shard_{shard_idx:02d}.tsfile"
            pq_path  = pq_dir  / f"{device_id}_shard_{shard_idx:02d}.parquet"
            ipc_path = ipc_dir / f"{device_id}_shard_{shard_idx:02d}.arrow"
            _write_tsfile(t_map, d_map, field_names, ts_path)
            _write_parquet(t_map, d_map, field_names, pq_path)
            _write_arrow_ipc(t_map, d_map, field_names, ipc_path)
            ts_paths.append(ts_path)
            pq_paths.append(pq_path)
            ipc_paths.append(ipc_path)

    # HF Arrow: write full per-device data (not sharded) for mmap access
    hf_dirs = _write_hf_arrow(all_times, all_data, field_names, hf_dir)

    elapsed = time.perf_counter() - t0
    ts_mb  = sum(p.stat().st_size for p in ts_paths)  / 1024 / 1024
    pq_mb  = sum(p.stat().st_size for p in pq_paths)  / 1024 / 1024
    ipc_mb = sum(p.stat().st_size for p in ipc_paths) / 1024 / 1024
    print(f"    Generated in {elapsed:.1f}s — "
          f"TsFile {ts_mb:.1f} MB, Parquet {pq_mb:.1f} MB, Arrow IPC {ipc_mb:.1f} MB")
    return _make_paths_dict(ts_paths, pq_paths, cfg, ipc_paths, hf_dirs)


# ── File-count scaling data (1 file per device) ───────────────────────────────

def generate_file_count_data(cfg: dict, data_dir: Path, file_counts: List[int]) -> Dict[int, PathsDict]:
    """Generate per-file-count datasets for the file_count_scaling experiment.

    Creates one TsFile, one Parquet, one Arrow IPC file, and one HF Arrow
    directory per device under:
        <data_dir>/fc_<NNN>/tsfile/dev_NNNN.tsfile
        <data_dir>/fc_<NNN>/parquet/dev_NNNN.parquet
        <data_dir>/fc_<NNN>/arrow_ipc/dev_NNNN.arrow
        <data_dir>/fc_<NNN>/hf_arrow/dev_NNNN/

    Args:
        cfg:         A SCALE_CONFIGS entry (used for num_fields, points_per_device).
        data_dir:    Root data directory.
        file_counts: List of file counts to generate (e.g. FILE_COUNT_LIST).

    Returns:
        {n_files: PathsDict} for each count in file_counts.
    """
    np.random.seed(42)
    num_fields = cfg["num_fields"]
    ppd = cfg["points_per_device"]
    field_names = [f"f{i}" for i in range(num_fields)]
    max_dev = max(file_counts)

    # Pre-generate all device data to avoid repeated seeding
    all_dev_times: Dict[str, np.ndarray] = {}
    all_dev_data: Dict[str, Dict[str, np.ndarray]] = {}
    for i in range(max_dev):
        did = f"dev_{i:04d}"
        all_dev_times[did] = BASE_TS + np.arange(ppd, dtype=np.int64) * 1000
        all_dev_data[did] = {fn: np.random.uniform(0, 100, ppd).round(2) for fn in field_names}

    results: Dict[int, PathsDict] = {}
    for n in file_counts:
        name = f"fc_{n:03d}"
        scale_dir = Path(data_dir) / name
        ts_dir   = scale_dir / "tsfile"
        pq_dir   = scale_dir / "parquet"
        ipc_dir  = scale_dir / "arrow_ipc"
        hf_dir   = scale_dir / "hf_arrow"
        ts_dir.mkdir(parents=True, exist_ok=True)
        pq_dir.mkdir(parents=True, exist_ok=True)
        ipc_dir.mkdir(parents=True, exist_ok=True)
        hf_dir.mkdir(parents=True, exist_ok=True)

        ts_paths  = sorted(ts_dir.glob("*.tsfile"))
        pq_paths  = sorted(pq_dir.glob("*.parquet"))
        ipc_paths = sorted(ipc_dir.glob("*.arrow"))
        num_hf = sum(1 for d in hf_dir.iterdir() if (d / "dataset_info.json").exists()) if hf_dir.exists() else 0
        if len(ts_paths) == n and len(pq_paths) == n and len(ipc_paths) == n and num_hf == n:
            print(f"    [{name}] Cached ({n} files)")
            hf_dirs = {d.name: str(d) for d in sorted(hf_dir.iterdir()) if d.is_dir()}
            results[n] = _make_paths_dict(ts_paths, pq_paths, {**cfg, "num_devices": n}, ipc_paths, hf_dirs)
            continue

        print(f"    [{name}] Generating {n} files ...")
        t0 = time.perf_counter()
        ts_paths, pq_paths, ipc_paths = [], [], []
        devs_for_n = {f"dev_{i:04d}": all_dev_times[f"dev_{i:04d}"] for i in range(n)}
        data_for_n = {f"dev_{i:04d}": all_dev_data[f"dev_{i:04d}"] for i in range(n)}
        for i in range(n):
            did = f"dev_{i:04d}"
            t_map = {did: all_dev_times[did]}
            d_map = {did: all_dev_data[did]}
            ts_p  = ts_dir  / f"{did}.tsfile"
            pq_p  = pq_dir  / f"{did}.parquet"
            ipc_p = ipc_dir / f"{did}.arrow"
            _write_tsfile(t_map, d_map, field_names, ts_p)
            _write_parquet(t_map, d_map, field_names, pq_p)
            _write_arrow_ipc(t_map, d_map, field_names, ipc_p)
            ts_paths.append(ts_p)
            pq_paths.append(pq_p)
            ipc_paths.append(ipc_p)
        hf_dirs = _write_hf_arrow(devs_for_n, data_for_n, field_names, hf_dir)
        print(f"      Done in {time.perf_counter() - t0:.1f}s")
        results[n] = _make_paths_dict(ts_paths, pq_paths, {**cfg, "num_devices": n}, ipc_paths, hf_dirs)

    return results


def generate_file_count_device_data(cfg: dict, data_dir: Path, file_counts: List[int]) -> Dict[int, PathsDict]:
    """Generate device-sharded per-file-count datasets for file_count_scaling.

    Like generate_file_count_data but each device is further split into
    NUM_SHARDS time-shard files. Total files per count = n_devices × NUM_SHARDS.
    HF Arrow directories are written with full per-device data (not sharded).

    Output layout:
        <data_dir>/fc_<NNN>_device/tsfile/dev_NNNN_shard_NN.tsfile
        <data_dir>/fc_<NNN>_device/parquet/dev_NNNN_shard_NN.parquet
        <data_dir>/fc_<NNN>_device/arrow_ipc/dev_NNNN_shard_NN.arrow
        <data_dir>/fc_<NNN>_device/hf_arrow/dev_NNNN/

    Args:
        cfg:         A SCALE_CONFIGS entry (used for num_fields, points_per_device).
        data_dir:    Root data directory.
        file_counts: List of device counts to generate (e.g. FILE_COUNT_LIST).

    Returns:
        {n_devices: PathsDict} for each count in file_counts.
    """
    np.random.seed(42)
    num_fields = cfg["num_fields"]
    ppd = cfg["points_per_device"]
    field_names = [f"f{i}" for i in range(num_fields)]
    max_dev = max(file_counts)
    chunk_size = ppd // NUM_SHARDS

    # Pre-generate all device data to avoid repeated seeding
    all_dev_times: Dict[str, np.ndarray] = {}
    all_dev_data: Dict[str, Dict[str, np.ndarray]] = {}
    for i in range(max_dev):
        did = f"dev_{i:04d}"
        all_dev_times[did] = BASE_TS + np.arange(ppd, dtype=np.int64) * 1000
        all_dev_data[did] = {fn: np.random.uniform(0, 100, ppd).round(2) for fn in field_names}

    results: Dict[int, PathsDict] = {}
    for n in file_counts:
        expected_files = n * NUM_SHARDS
        name = f"fc_{n:03d}_device"
        scale_dir = Path(data_dir) / name
        ts_dir   = scale_dir / "tsfile"
        pq_dir   = scale_dir / "parquet"
        ipc_dir  = scale_dir / "arrow_ipc"
        hf_dir   = scale_dir / "hf_arrow"
        ts_dir.mkdir(parents=True, exist_ok=True)
        pq_dir.mkdir(parents=True, exist_ok=True)
        ipc_dir.mkdir(parents=True, exist_ok=True)
        hf_dir.mkdir(parents=True, exist_ok=True)

        ts_paths  = sorted(ts_dir.glob("*.tsfile"))
        pq_paths  = sorted(pq_dir.glob("*.parquet"))
        ipc_paths = sorted(ipc_dir.glob("*.arrow"))
        num_hf = sum(1 for d in hf_dir.iterdir() if (d / "dataset_info.json").exists()) if hf_dir.exists() else 0
        if (len(ts_paths) == expected_files and len(pq_paths) == expected_files
                and len(ipc_paths) == expected_files and num_hf == n):
            print(f"    [{name}] Cached ({expected_files} files = {n} dev × {NUM_SHARDS} shards)")
            hf_dirs = {d.name: str(d) for d in sorted(hf_dir.iterdir()) if d.is_dir()}
            results[n] = _make_paths_dict(ts_paths, pq_paths, {**cfg, "num_devices": n}, ipc_paths, hf_dirs)
            continue

        print(f"    [{name}] Generating {expected_files} files ({n} dev × {NUM_SHARDS} shards) ...")
        t0 = time.perf_counter()
        ts_paths, pq_paths, ipc_paths = [], [], []
        devs_for_n = {f"dev_{i:04d}": all_dev_times[f"dev_{i:04d}"] for i in range(n)}
        data_for_n = {f"dev_{i:04d}": all_dev_data[f"dev_{i:04d}"] for i in range(n)}
        for i in range(n):
            did = f"dev_{i:04d}"
            for shard_idx in range(NUM_SHARDS):
                start = shard_idx * chunk_size
                end = ppd if shard_idx == NUM_SHARDS - 1 else (shard_idx + 1) * chunk_size
                t_map = {did: all_dev_times[did][start:end]}
                d_map = {did: {fn: all_dev_data[did][fn][start:end] for fn in field_names}}
                ts_p  = ts_dir  / f"{did}_shard_{shard_idx:02d}.tsfile"
                pq_p  = pq_dir  / f"{did}_shard_{shard_idx:02d}.parquet"
                ipc_p = ipc_dir / f"{did}_shard_{shard_idx:02d}.arrow"
                _write_tsfile(t_map, d_map, field_names, ts_p)
                _write_parquet(t_map, d_map, field_names, pq_p)
                _write_arrow_ipc(t_map, d_map, field_names, ipc_p)
                ts_paths.append(ts_p)
                pq_paths.append(pq_p)
                ipc_paths.append(ipc_p)
        hf_dirs = _write_hf_arrow(devs_for_n, data_for_n, field_names, hf_dir)
        print(f"      Done in {time.perf_counter() - t0:.1f}s")
        results[n] = _make_paths_dict(ts_paths, pq_paths, {**cfg, "num_devices": n}, ipc_paths, hf_dirs)

    return results


# ── Correctness verification ───────────────────────────────────────────────────

def verify_correctness(paths: PathsDict) -> None:
    """Sanity-check that TsFile and Parquet return identical values.

    Runs two checks:
      1. Point check — 10 random index lookups, compare float values.
      2. Time-range check — 10% of data, compare arrays element-wise.

    Raises:
        AssertionError: on any mismatch.
    """
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    from iotdb_ai.tsfile.dataframe import TsFileDataFrame

    cfg = paths["cfg"]
    ppd = cfg["points_per_device"]

    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    first_series = tsdf.list_timeseries()[0]
    ts_obj = tsdf[first_series]

    arrow_ds = pa_ds.dataset(paths["parquet_shards"], format="parquet")

    # 1. Point check
    np.random.seed(999)
    for idx in np.random.randint(0, len(ts_obj), 10):
        ts_val = ts_obj[int(idx)]
        t = int(ts_obj.timestamps[idx])
        tbl = arrow_ds.to_table(
            filter=(pa_ds.field("time") == t) & (pa_ds.field("device_id") == "dev_0000"),
            columns=["f0"],
        )
        pq_val = tbl.column("f0")[0].as_py()
        assert np.isclose(ts_val, pq_val, atol=1e-6), f"Point mismatch at idx={idx}"

    # 2. Time-range check
    num_pts = max(1, ppd // 10)
    start_ts, end_ts = BASE_TS, BASE_TS + (num_pts - 1) * 1000
    ts_result = tsdf.loc[start_ts:end_ts, [first_series]]
    ts_vals = ts_result.values[:, 0]

    tbl = arrow_ds.to_table(
        filter=(pa_ds.field("time") >= start_ts) & (pa_ds.field("time") <= end_ts)
                & (pa_ds.field("device_id") == "dev_0000"),
        columns=["time", "f0"],
    )
    pq_vals = tbl.column("f0").to_numpy()
    assert len(ts_vals) == len(pq_vals), f"Length mismatch: {len(ts_vals)} vs {len(pq_vals)}"
    assert np.allclose(ts_vals, pq_vals, atol=1e-6), "Time-range value mismatch"

    tsdf.close()
    print("    Correctness verified ✓")
