"""
experiments/training_time_benchmark.py — End-to-end training loop benchmark (time-index).

Experiment design
-----------------
Measures wall-clock time for a complete PyTorch training epoch:
  data loading (DataLoader iteration) + forward + backward + optimizer step.

All five data sources use **time-range queries** as the window access method.
Each __getitem__ receives (device_id, start_timestamp, end_timestamp) and
calls the framework's native time-filtering API:
  - TsFile:       Timeseries._query_time_range(start_ts, end_ts)
  - PyArrow:      ds.to_table(filter=time∧device, columns=[field])
  - HF Parquet:   HF Dataset.filter(lambda) on Parquet-backed data
  - HF Arrow:     HF Dataset.filter(lambda) on mmap'd Arrow data

This ensures a fair comparison: every framework performs the same logical
operation (filter by time range + device, return field values).

Model: 3-layer MLP identical to examples/baseline_training.py.
Task:  Self-supervised — predict mean of window (no external labels needed).
Device: auto-detects GPU; falls back to CPU if unavailable.
"""

import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset, DataLoader
import pyarrow.dataset as pa_ds
from datasets import load_from_disk, disable_caching, disable_progress_bars

disable_caching()
disable_progress_bars()

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from iotdb_ai.tsfile.dataframe import TsFileDataFrame

from exp.config import (
    BASE_TS, SCALE_CONFIGS,
    TRAINING_WINDOW_SIZE, TRAINING_STRIDE,
    TRAINING_BATCH_SIZE, TRAINING_LEARNING_RATE,
)
from exp.core.types import measure
from exp.data.generate import generate_shard_data, generate_device_shard_data

F32_MAX = np.float32(np.finfo(np.float32).max)
TS_INTERVAL = 1000  # milliseconds between consecutive data points


def _clean_window(window: np.ndarray) -> np.ndarray:
    """NaN/inf → 0, clip to float32 range, reject garbage, cast to float32."""
    window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
    window = np.clip(window, -F32_MAX, F32_MAX)
    f32 = window.astype(np.float32)
    f32 = np.where(np.isfinite(f32), f32, np.float32(0.0))
    return f32


def _build_time_windows(
    device_ids: list, ppd: int, window_size: int, stride: int,
) -> list:
    """Build a list of (device_id, start_ts, end_ts) for all sliding windows.

    Timestamps follow the synthetic data layout: BASE_TS + i * TS_INTERVAL.
    Windows are sampled across ALL devices.

    Args:
        device_ids: Sorted list of device ID strings.
        ppd:        Points per device.
        window_size: Number of data points per window.
        stride:     Stride between consecutive windows (in points).

    Returns:
        List of (device_id, start_ts, end_ts) tuples.
    """
    windows = []
    num_windows = (ppd - window_size) // stride + 1
    for dev_id in sorted(device_ids):
        for w in range(num_windows):
            start_idx = w * stride
            start_ts = BASE_TS + start_idx * TS_INTERVAL
            end_ts = BASE_TS + (start_idx + window_size - 1) * TS_INTERVAL
            windows.append((dev_id, start_ts, end_ts))
    return windows


# ── Model ────────────────────────────────────────────────────────────────────

class SimpleModel(nn.Module):
    """Three-layer MLP for time-series window → scalar prediction."""

    def __init__(self, input_size: int = 120):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


# ── Datasets (all time-range based) ─────────────────────────────────────────

class TsFileTimeDataset(TorchDataset):
    """Time-range query dataset using TsFileDataFrame.loc[start:end, [series]].

    This is the standard user API for time-range queries on TsFileDataFrame.
    Internally it merges across shards, applies TAG filtering, and aligns
    timestamps — the full TsFileDataFrame query pipeline.
    """

    def __init__(self, tsdf: TsFileDataFrame, field_names: list,
                 windows: list):
        self.tsdf = tsdf
        self.first_field = field_names[0]
        # Map device_id → series_name for .loc queries
        self._series_names = {}
        for series_name in tsdf.list_timeseries():
            if series_name.endswith(f".{self.first_field}"):
                parts = series_name.split(".")
                dev_id = parts[-2]
                self._series_names[dev_id] = series_name
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        dev_id, start_ts, end_ts = self.windows[idx]
        series_name = self._series_names[dev_id]
        result = self.tsdf.loc[start_ts:end_ts, [series_name]]
        window = result.values[:, 0]
        return torch.from_numpy(_clean_window(window))

    __getitems__ = None


class ParquetTimeDataset(TorchDataset):
    """Time-range query dataset using PyArrow Dataset over Parquet files.

    Each __getitem__ calls ds.to_table() with a compound filter:
    (time >= start_ts) & (time <= end_ts) & (device_id == dev).
    PyArrow uses row-group statistics for predicate pushdown.
    """

    def __init__(self, parquet_paths: list, field_names: list,
                 windows: list):
        self.ds = pa_ds.dataset(parquet_paths, format="parquet")
        self.first_field = field_names[0]
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        dev_id, start_ts, end_ts = self.windows[idx]
        tbl = self.ds.to_table(
            filter=(pa_ds.field("time") >= start_ts)
                 & (pa_ds.field("time") <= end_ts)
                 & (pa_ds.field("device_id") == dev_id),
            columns=[self.first_field],
        )
        window = tbl.column(self.first_field).to_numpy().astype(np.float64)
        return torch.from_numpy(_clean_window(window))

    __getitems__ = None


class ArrowIpcTimeDataset(TorchDataset):
    """Time-range query dataset using PyArrow Dataset over Arrow IPC files.

    Same API as ParquetTimeDataset but backed by Arrow IPC (Feather v2) files.
    """

    def __init__(self, ipc_paths: list, field_names: list,
                 windows: list):
        self.ds = pa_ds.dataset(ipc_paths, format="ipc")
        self.first_field = field_names[0]
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        dev_id, start_ts, end_ts = self.windows[idx]
        tbl = self.ds.to_table(
            filter=(pa_ds.field("time") >= start_ts)
                 & (pa_ds.field("time") <= end_ts)
                 & (pa_ds.field("device_id") == dev_id),
            columns=[self.first_field],
        )
        window = tbl.column(self.first_field).to_numpy().astype(np.float64)
        return torch.from_numpy(_clean_window(window))

    __getitems__ = None


class HfParquetTimeDataset(TorchDataset):
    """Time-range query dataset using HuggingFace Dataset from Parquet.

    Dataset.from_parquet() loads Parquet files into an HF Dataset.
    Each __getitem__ calls ds.filter(lambda) — the standard HF filter API.
    """

    def __init__(self, parquet_paths: list, field_names: list,
                 windows: list):
        from datasets import Dataset

        self.first_field = field_names[0]
        full_ds = Dataset.from_parquet(parquet_paths)
        # Build per-device HF datasets
        dev_table = pa_ds.dataset(parquet_paths, format="parquet").to_table(
            columns=["device_id"])
        all_devices = sorted(
            dev_table.column("device_id").unique().to_pylist())
        self._datasets = {}
        for dev in all_devices:
            self._datasets[dev] = full_ds.filter(
                lambda x, d=dev: x["device_id"] == d, num_proc=1)
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        dev_id, start_ts, end_ts = self.windows[idx]
        ds = self._datasets[dev_id]
        sub = ds.filter(lambda x: x["time"] >= start_ts and x["time"] <= end_ts)
        window = np.array(sub[self.first_field], dtype=np.float64)
        return torch.from_numpy(_clean_window(window))

    __getitems__ = None


class HfArrowTimeDataset(TorchDataset):
    """Time-range query dataset using HuggingFace Dataset (mmap'd via load_from_disk).

    Each __getitem__ calls HF Dataset.filter(lambda) — the standard user API
    for filtering HuggingFace datasets. The lambda tests each row's time value
    against the target range. This exercises the full HF Dataset filter pipeline
    including fingerprint computation, row iteration, and result construction.
    """

    def __init__(self, hf_arrow_dirs: dict, field_names: list,
                 windows: list):
        self.first_field = field_names[0]
        self._datasets = {}  # device_id -> HF Dataset (mmap-backed)
        for dev_id, path in sorted(hf_arrow_dirs.items()):
            self._datasets[dev_id] = load_from_disk(path)
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        dev_id, start_ts, end_ts = self.windows[idx]
        ds = self._datasets[dev_id]
        sub = ds.filter(lambda x: x["time"] >= start_ts and x["time"] <= end_ts)
        window = np.array(sub[self.first_field], dtype=np.float64)
        return torch.from_numpy(_clean_window(window))

    __getitems__ = None


# ── Benchmark Harnesses ──────────────────────────────────────────────────────

def _bench_data_loading(
    dataset: TorchDataset,
    batch_size: int,
    device: torch.device,
    iterations: int,
    name: str,
) -> "BenchResult":
    """Benchmark DataLoader iteration time (no model computation)."""
    def fn():
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            num_workers=0, pin_memory=(device.type == "cuda"),
                            persistent_workers=False)
        for batch in loader:
            batch = batch.to(device)

    return measure(fn, name=name, iterations=iterations)


def _bench_training_epoch(
    dataset: TorchDataset,
    batch_size: int,
    device: torch.device,
    window_size: int,
    iterations: int,
    name: str,
) -> "BenchResult":
    """Benchmark one full training epoch: data load + forward + backward + step."""
    criterion = nn.MSELoss()

    def fn():
        model = SimpleModel(input_size=window_size).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING_LEARNING_RATE)
        model.train()
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            num_workers=0, pin_memory=(device.type == "cuda"))
        for data in loader:
            data = data.to(device)
            if not torch.isfinite(data).all():
                continue
            optimizer.zero_grad()
            output = model(data)
            target = data.mean(dim=1, keepdim=True)
            loss = criterion(output, target)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()

    return measure(fn, name=name, iterations=iterations)


# ── Core benchmark for one scale ─────────────────────────────────────────────

def bench_training(paths: dict, iterations: int) -> dict:
    """Run time-index training benchmarks for one data scale.

    Args:
        paths:      PathsDict from generate_shard_data / generate_device_shard_data.
        iterations: Timed iterations.

    Returns:
        {"data_loading": {...}, "training_epoch": {...}, "metadata": {...}}
    """
    field_names = paths["field_names"]
    cfg = paths["cfg"]
    ppd = cfg["points_per_device"]
    window_size = TRAINING_WINDOW_SIZE
    stride = TRAINING_STRIDE
    batch_size = TRAINING_BATCH_SIZE

    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else None
    device = torch.device("cuda") if gpu_available else torch.device("cpu")
    dev_label = "gpu" if gpu_available else "cpu"

    # Discover device IDs
    device_ids = sorted(paths["hf_arrow_dirs"].keys())

    # Build shared time-window list
    windows = _build_time_windows(device_ids, ppd, window_size, stride)

    # Build datasets — all using time-range queries
    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    ts_dataset = TsFileTimeDataset(tsdf, field_names, windows)
    pq_dataset = ParquetTimeDataset(paths["parquet_shards"], field_names, windows)
    ipc_dataset = ArrowIpcTimeDataset(paths["arrow_ipc_shards"], field_names, windows)
    hf_pq_dataset = HfParquetTimeDataset(paths["parquet_shards"], field_names, windows)
    hf_ar_dataset = HfArrowTimeDataset(paths["hf_arrow_dirs"], field_names, windows)

    num_windows = len(windows)
    print(f"      Windows: {num_windows} (shared, time-range based)")

    data_loading_results = {}
    training_epoch_results = {}

    source_map = {
        "tsfile": ts_dataset,
        "pyarrow_parquet": pq_dataset,
        "pyarrow_arrow": ipc_dataset,
        "hf_parquet": hf_pq_dataset,
        "hf_arrow": hf_ar_dataset,
    }

    label_dev = "GPU" if dev_label == "gpu" else "CPU"
    for src_name, dataset in source_map.items():
        key = f"{src_name}_{dev_label}"
        label_src = {
            "tsfile":          "TsFileDataset",
            "pyarrow_parquet": "PyArrow Parquet",
            "pyarrow_arrow":   "PyArrow Arrow",
            "hf_parquet":      "HF Parquet",
            "hf_arrow":        "HF Arrow",
        }.get(src_name, src_name)
        label = f"{label_src} ({label_dev})"

        print(f"      [{key}] data_loading ...")
        data_loading_results[key] = _bench_data_loading(
            dataset, batch_size, device, iterations, name=label)

        print(f"      [{key}] training_epoch ...")
        training_epoch_results[key] = _bench_training_epoch(
            dataset, batch_size, device, window_size, iterations, name=label)

    tsdf.close()

    return {
        "data_loading": data_loading_results,
        "training_epoch": training_epoch_results,
        "metadata": {
            "batch_size": batch_size,
            "window_size": window_size,
            "num_windows": num_windows,
            "gpu_available": gpu_available,
            "gpu_name": gpu_name,
            "device": dev_label,
        },
    }


# ── Top-level orchestrator ───────────────────────────────────────────────────

def run_training_time_benchmark(
    scales: List[str],
    data_dir: Path,
    iterations: int,
    shard_mode: str = "time",
) -> dict:
    """Generate data (if needed) and run time-index training benchmarks.

    Args:
        scales:     Scale names from SCALE_CONFIGS, e.g. ["small", "large"].
        data_dir:   Root data directory (DATA_DIR from config.py).
        iterations: Timed iterations (BENCH_ITERATIONS from config.py).
        shard_mode: "time" or "device".

    Returns:
        Nested dict keyed by scale name.
    """
    all_results = {}

    print(f"\n  Preparing data (shard_mode={shard_mode}) ...")
    scale_paths = {}
    for scale in scales:
        if shard_mode == "device":
            scale_paths[scale] = generate_device_shard_data(
                scale, SCALE_CONFIGS[scale], data_dir)
        else:
            scale_paths[scale] = generate_shard_data(
                scale, SCALE_CONFIGS[scale], data_dir)

    for scale in scales:
        cfg = SCALE_CONFIGS[scale]
        total = cfg["num_devices"] * cfg["points_per_device"]
        n_files = len(scale_paths[scale]["tsfile_shards"])
        mode_label = "device-shards" if shard_mode == "device" else "shards"
        print(f"\n  -- training_time_benchmark [{scale}] ({total:,} rows, {n_files} {mode_label}) --")
        all_results[scale] = bench_training(scale_paths[scale], iterations)

    return all_results
