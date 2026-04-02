"""
experiments/file_size.py — On-disk storage size comparison across formats.

Experiment design
-----------------
For each scale in SCALE_CONFIGS, measure the total on-disk size of each
storage format after generation:

  - TsFile   (.tsfile)    — IoTDB native columnar format
  - Parquet  (.parquet)   — Apache Parquet with default snappy compression
  - Arrow IPC (.arrow)    — Apache Arrow IPC / Feather v2, uncompressed

Sizes are reported in MiB per format per scale, as well as per-row and
per-cell byte costs to normalize across scales.

Results structure
-----------------
{
  scale_name: {
    "num_rows":    int,   # total rows = num_devices × points_per_device
    "num_cells":   int,   # total cells = num_rows × num_fields
    "tsfile_bytes":    int,
    "parquet_bytes":   int,
    "arrow_ipc_bytes": int,
  }, ...
}
"""

from pathlib import Path
from typing import List

from exp.config import SCALE_CONFIGS
from exp.data.generate import generate_shard_data, generate_device_shard_data


def measure_file_sizes(paths: dict) -> dict:
    """Return on-disk byte totals for each format in *paths*.

    Args:
        paths: PathsDict from generate_shard_data.

    Returns:
        {"tsfile_bytes": int, "parquet_bytes": int, "arrow_ipc_bytes": int,
         "num_rows": int, "num_cells": int}
    """
    cfg = paths["cfg"]
    num_rows  = cfg["num_devices"] * cfg["points_per_device"]
    num_cells = num_rows * cfg["num_fields"]

    def _total(file_list: list) -> int:
        return sum(Path(p).stat().st_size for p in file_list if Path(p).exists())

    return {
        "num_rows":        num_rows,
        "num_cells":       num_cells,
        "tsfile_bytes":    _total(paths["tsfile_shards"]),
        "parquet_bytes":   _total(paths["parquet_shards"]),
        "arrow_ipc_bytes": _total(paths["arrow_ipc_shards"]),
    }


def run_file_size(
    scales: List[str],
    data_dir: Path,
    shard_mode: str = "time",
) -> dict:
    """Collect file-size stats for every requested scale.

    Generates data (if not already cached) then measures disk usage.
    No timing is performed.

    Args:
        scales:     Scale names from SCALE_CONFIGS.
        data_dir:   Root data directory (DATA_DIR from config.py).
        shard_mode: "time" (default) or "device".

    Returns:
        {scale_name: size_dict} as documented in measure_file_sizes.
    """
    results = {}

    print(f"\n  Preparing data (shard_mode={shard_mode}) ...")
    for scale in scales:
        cfg = SCALE_CONFIGS[scale]
        if shard_mode == "device":
            paths = generate_device_shard_data(scale, cfg, data_dir)
        else:
            paths = generate_shard_data(scale, cfg, data_dir)
        results[scale] = measure_file_sizes(paths)

    return results
