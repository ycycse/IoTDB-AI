"""
experiments/training_benchmark.py — End-to-end training loop benchmark (positional index).

Experiment design
-----------------
Measures wall-clock time for a complete PyTorch training epoch:
  data loading (DataLoader iteration) + forward + backward + optimizer step.

Each framework uses its native positional-index access pattern:
  - TsFile:       Timeseries[start:stop] → index→timestamp→C++ time-range query
  - PyArrow:      scanner.take(row_indices) → stateless positional take
  - HF Parquet:   ds[start:end][field] → standard HF Dataset slice API
  - HF Arrow:     ds[start:end][field] → standard HF Dataset slice API (mmap-backed)

Model: 3-layer MLP identical to examples/baseline_training.py.
Task:  Self-supervised — predict mean of window (no external labels needed).
Device: auto-detects GPU; falls back to CPU if unavailable.
"""

import sys
from pathlib import Path
from typing import List

import numpy as np
import pyarrow as pa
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
    SCALE_CONFIGS,
    TRAINING_WINDOW_SIZE, TRAINING_STRIDE,
    TRAINING_BATCH_SIZE, TRAINING_LEARNING_RATE,
)
from exp.core.types import measure
from exp.data.generate import generate_shard_data, generate_device_shard_data

F32_MAX = np.float32(np.finfo(np.float32).max)


def _clean_window(window: np.ndarray) -> np.ndarray:
    """NaN/inf → 0, clip to float32 range, reject garbage, cast to float32."""
    window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
    window = np.clip(window, -F32_MAX, F32_MAX)
    f32 = window.astype(np.float32)
    f32 = np.where(np.isfinite(f32), f32, np.float32(0.0))
    return f32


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


# ── Datasets (positional index) ─────────────────────────────────────────────

class TsFileWindowDataset(TorchDataset):
    """Sliding-window dataset using TsFileDataFrame positional slicing.

    Timeseries[start:stop] converts indices to timestamps internally,
    then issues a C++ time-range query + Python TAG filter.
    """

    def __init__(self, tsdf: TsFileDataFrame, field_names: list,
                 window_size: int, stride: int):
        self.tsdf = tsdf
        self.window_size = window_size
        first_field = field_names[0]
        self.windows: list = []
        for series_name in tsdf.list_timeseries():
            if series_name.endswith(f".{first_field}"):
                n = len(tsdf[series_name])
                if n >= window_size:
                    num_windows = (n - window_size) // stride + 1
                    for w in range(num_windows):
                        self.windows.append((series_name, w * stride))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        series_name, start = self.windows[idx]
        ts = self.tsdf[series_name]
        window = ts[start : start + self.window_size]
        return torch.from_numpy(_clean_window(window))

    __getitems__ = None


class ParquetWindowDataset(TorchDataset):
    """Sliding-window dataset using PyArrow Scanner positional take on Parquet."""

    def __init__(self, parquet_paths: list, field_names: list,
                 window_size: int, stride: int):
        self.window_size = window_size
        self.first_field = field_names[0]
        ds = pa_ds.dataset(parquet_paths, format="parquet")
        dev_table = ds.to_table(columns=["device_id"])
        all_devices = sorted(dev_table.column("device_id").unique().to_pylist())
        self.scanners = {}
        self.windows = []
        for dev in all_devices:
            scanner = ds.scanner(
                filter=(pa_ds.field("device_id") == dev),
                columns=[self.first_field],
            )
            n = scanner.count_rows()
            if n < window_size:
                continue
            self.scanners[dev] = scanner
            num_windows = (n - window_size) // stride + 1
            for w in range(num_windows):
                self.windows.append((dev, w * stride))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        device_id, start = self.windows[idx]
        scanner = self.scanners[device_id]
        tbl = scanner.take(pa.array(range(start, start + self.window_size)))
        window = tbl.column(self.first_field).to_numpy().astype(np.float64)
        return torch.from_numpy(_clean_window(window))

    __getitems__ = None


class ArrowIpcWindowDataset(TorchDataset):
    """Sliding-window dataset using PyArrow Scanner positional take on Arrow IPC."""

    def __init__(self, ipc_paths: list, field_names: list,
                 window_size: int, stride: int):
        self.window_size = window_size
        self.first_field = field_names[0]
        ds = pa_ds.dataset(ipc_paths, format="ipc")
        dev_table = ds.to_table(columns=["device_id"])
        all_devices = sorted(dev_table.column("device_id").unique().to_pylist())
        self.scanners = {}
        self.windows = []
        for dev in all_devices:
            scanner = ds.scanner(
                filter=(pa_ds.field("device_id") == dev),
                columns=[self.first_field],
            )
            n = scanner.count_rows()
            if n < window_size:
                continue
            self.scanners[dev] = scanner
            num_windows = (n - window_size) // stride + 1
            for w in range(num_windows):
                self.windows.append((dev, w * stride))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        device_id, start = self.windows[idx]
        scanner = self.scanners[device_id]
        tbl = scanner.take(pa.array(range(start, start + self.window_size)))
        window = tbl.column(self.first_field).to_numpy().astype(np.float64)
        return torch.from_numpy(_clean_window(window))

    __getitems__ = None


class HfParquetWindowDataset(TorchDataset):
    """Sliding-window dataset using HuggingFace Dataset from Parquet.

    Dataset.from_parquet() loads Parquet files into an HF Dataset.
    __getitem__ uses standard HF slice API: ds[start:end][field].
    """

    def __init__(self, parquet_paths: list, field_names: list,
                 window_size: int, stride: int):
        from datasets import Dataset

        self.window_size = window_size
        self.first_field = field_names[0]
        full_ds = Dataset.from_parquet(parquet_paths)
        dev_table = pa_ds.dataset(parquet_paths, format="parquet").to_table(
            columns=["device_id"])
        all_devices = sorted(
            dev_table.column("device_id").unique().to_pylist())
        self.datasets = {}
        self.windows = []
        for dev in all_devices:
            dev_ds = full_ds.filter(
                lambda x, d=dev: x["device_id"] == d, num_proc=1)
            n = len(dev_ds)
            if n < window_size:
                continue
            self.datasets[dev] = dev_ds
            num_windows = (n - window_size) // stride + 1
            for w in range(num_windows):
                self.windows.append((dev, w * stride))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        device_id, start = self.windows[idx]
        ds = self.datasets[device_id]
        window = np.array(
            ds[start : start + self.window_size][self.first_field],
            dtype=np.float64)
        return torch.from_numpy(_clean_window(window))

    __getitems__ = None


class HfArrowWindowDataset(TorchDataset):
    """Sliding-window dataset using HuggingFace Arrow mmap'd positional slice.

    load_from_disk() opens per-device Arrow IPC files via mmap (no pre-load).
    __getitem__ uses standard HF slice API: ds[start:end][field].
    """

    def __init__(self, hf_arrow_dirs: dict, field_names: list,
                 window_size: int, stride: int):
        self.window_size = window_size
        self.first_field = field_names[0]
        self.datasets = {}
        self.windows = []
        for dev_id, path in sorted(hf_arrow_dirs.items()):
            ds = load_from_disk(path)
            n = len(ds)
            if n < window_size:
                continue
            self.datasets[dev_id] = ds
            num_windows = (n - window_size) // stride + 1
            for w in range(num_windows):
                self.windows.append((dev_id, w * stride))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)):
            return [self[i] for i in idx]
        device_id, start = self.windows[idx]
        ds = self.datasets[device_id]
        window = np.array(
            ds[start : start + self.window_size][self.first_field],
            dtype=np.float64)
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
    """Run training benchmarks for one data scale."""
    field_names = paths["field_names"]
    window_size = TRAINING_WINDOW_SIZE
    stride = TRAINING_STRIDE
    batch_size = TRAINING_BATCH_SIZE

    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else None
    device = torch.device("cuda") if gpu_available else torch.device("cpu")
    dev_label = "gpu" if gpu_available else "cpu"

    tsdf = TsFileDataFrame(paths["tsfile_shards"], show_progress=False)
    ts_dataset = TsFileWindowDataset(tsdf, field_names, window_size, stride)
    pq_dataset = ParquetWindowDataset(paths["parquet_shards"], field_names,
                                      window_size, stride)
    ipc_dataset = ArrowIpcWindowDataset(paths["arrow_ipc_shards"], field_names,
                                        window_size, stride)
    hf_pq_dataset = HfParquetWindowDataset(paths["parquet_shards"], field_names,
                                            window_size, stride)
    hf_ar_dataset = HfArrowWindowDataset(paths["hf_arrow_dirs"], field_names,
                                          window_size, stride)

    num_windows = len(ts_dataset)
    print(f"      Windows: {num_windows} (TsFile) / {len(pq_dataset)} (PyArrow Parquet)"
          f" / {len(ipc_dataset)} (PyArrow Arrow)"
          f" / {len(hf_pq_dataset)} (HF Parquet) / {len(hf_ar_dataset)} (HF Arrow)")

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

def run_training_benchmark(
    scales: List[str],
    data_dir: Path,
    iterations: int,
    shard_mode: str = "time",
) -> dict:
    """Generate data (if needed) and run training benchmarks across scales."""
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
        print(f"\n  -- training_benchmark [{scale}] ({total:,} rows, {n_files} {mode_label}) --")
        all_results[scale] = bench_training(scale_paths[scale], iterations)

    return all_results
