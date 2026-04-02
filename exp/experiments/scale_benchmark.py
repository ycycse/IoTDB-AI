"""
experiments/scale_benchmark.py — Orchestrator for multi-file performance vs. data size.

Experiment design
-----------------
Three data scales (small / medium / large) with configurable sharding mode:
  - "time" mode: NUM_SHARDS time-shard files per scale, each containing all devices.
  - "device" mode: num_devices × NUM_SHARDS files, each containing one device's time slice.

Four ML scenarios are run on each scale and the results are keyed by scale name.

Scenarios (one file each under experiments/scenarios/):
  1. random_access  — DataLoader random-point sampling
  2. window_sample  — Contiguous window reads crossing shard boundaries
  3. time_range     — Inference query by timestamp range
  4. multi_fusion   — Time-aligned multi-sensor reads (same-device & cross-device)

Results structure
-----------------
{
  scale_name: {
    "random_access": {see scenarios/random_access.py},
    "window_sample":  {see scenarios/window_sample.py},
    "time_range":     {see scenarios/time_range.py},
    "multi_fusion":   {see scenarios/multi_fusion.py},
  }, ...
}
"""

from pathlib import Path
from typing import List

from exp.config import SCALE_CONFIGS, SCENARIOS
from exp.data.generate import generate_shard_data, generate_device_shard_data, verify_correctness
from exp.experiments.scenarios.random_access import bench_random_access
from exp.experiments.scenarios.window_sample import bench_window_sample
from exp.experiments.scenarios.time_range import bench_time_range
from exp.experiments.scenarios.multi_fusion import bench_multi_fusion


def run_scale_benchmark(
    scales: List[str],
    data_dir: Path,
    iterations: int,
    shard_mode: str = "time",
) -> dict:
    """Generate data (if needed), verify correctness, run all enabled scenarios.

    Args:
        scales:     Scale names from SCALE_CONFIGS, e.g. ["small", "large"].
        data_dir:   Root data directory (DATA_DIR from config.py).
        iterations: Timed iterations per scenario (BENCH_ITERATIONS from config.py).
        shard_mode: "time" for time-sharded files (all devices per file),
                    "device" for device-sharded files (one device per file).

    Returns:
        Nested dict keyed by scale name then scenario name.
    """
    all_results = {}
    scale_paths = {}

    print(f"\n  Preparing data (shard_mode={shard_mode}) ...")
    for scale in scales:
        if shard_mode == "device":
            scale_paths[scale] = generate_device_shard_data(scale, SCALE_CONFIGS[scale], data_dir)
        else:
            scale_paths[scale] = generate_shard_data(scale, SCALE_CONFIGS[scale], data_dir)

    for scale in scales:
        cfg = SCALE_CONFIGS[scale]
        paths = scale_paths[scale]
        total = cfg["num_devices"] * cfg["points_per_device"]
        n_files = len(paths["tsfile_shards"])
        mode_label = "device-shards" if shard_mode == "device" else "shards"
        print(f"\n  ── {scale} ({total:,} rows, {n_files} {mode_label}) ──")

        verify_correctness(paths)

        results = {}
        if SCENARIOS.get("random_access"):
            print("    [1/4] random_access ...")
            results["random_access"] = bench_random_access(paths, iterations)
        if SCENARIOS.get("window_sample"):
            print("    [2/4] window_sample ...")
            results["window_sample"] = bench_window_sample(paths, iterations)
        if SCENARIOS.get("time_range"):
            print("    [3/4] time_range ...")
            results["time_range"] = bench_time_range(paths, iterations)
        if SCENARIOS.get("multi_fusion"):
            print("    [4/4] multi_fusion ...")
            results["multi_fusion"] = bench_multi_fusion(paths, iterations)

        all_results[scale] = results

    return all_results
