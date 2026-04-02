"""
Experiment Configuration — edit this file to tune all benchmark parameters.

All experiments import from here. No magic numbers live elsewhere.
"""

from pathlib import Path

# ── Timestamps & Data Layout ──────────────────────────────────────────────────

BASE_TS = 1_769_443_200_000
"""First timestamp in all synthetic datasets (ms epoch).
Corresponds to 2026-01-28 00:00:00 UTC+8."""

NUM_SHARDS = 5
"""Number of time-shard files per scale in scale_benchmark.
Each shard contains a contiguous time slice of the full dataset, simulating
the common IoT pattern of one file per collection interval."""

SCALE_CONFIGS = {
    #                num_devices  num_fields  points_per_device   → total rows
    "small":  {"num_devices":  5, "num_fields": 3, "points_per_device":  1_000},  #    5K
    "medium": {"num_devices": 10, "num_fields": 5, "points_per_device": 10_000},  #  100K
    "large":  {"num_devices": 50, "num_fields": 5, "points_per_device": 50_000},  # 2.5M
}
"""Data scale configurations for scale_benchmark.

Scales are designed to span three orders of magnitude to reveal
how performance degrades (or not) with data volume."""

FILE_COUNT_LIST = [1] + list(range(10, 101, 10))
"""File counts tested in file_count_scaling experiment.
Each file holds exactly 1 device; total data volume grows proportionally."""

# ── Benchmark Harness ─────────────────────────────────────────────────────────

WARMUP_RUNS = 1
"""Warm-up iterations discarded before measurement.
Eliminates cold-start effects: OS page cache warming, JIT compilation,
Python bytecode caching, and framework-internal lazy initialization."""

BENCH_ITERATIONS = 5
"""Measured iterations per scenario. Mean ± std are reported.
Increase to 10–20 for lower variance at the cost of longer wall time."""

# ── scale_benchmark Scenario Switches ────────────────────────────────────────

SCENARIOS = {
    "random_access": True,
    # DataLoader random-point sampling: 200 independent point lookups per run.
    # Models PyTorch DataLoader with shuffle=True on time-series data.

    "window_sample": True,
    # Contiguous window sampling for sequence models (LSTM / Transformer).
    # Windows cross shard boundaries to stress cross-file seek performance.

    "time_range": True,
    # Inference query: "give me all data in [t_start, t_end]".
    # Tested at 1%, 10%, 50% selectivity to measure predicate-pushdown benefit.

    "multi_fusion": True,
    # Multi-sensor fusion: time-aligned reads across multiple series.
    # Sub-case A: same device, multiple fields (e.g. temp + humidity + pressure).
    # Sub-case B: cross-device, same field  (e.g. temperature from 5 stations).
}

WINDOW_SIZES = [64, 256, 1024]
"""Window sizes (number of data points) tested in window_sample.
A 10%-of-scale window is always appended automatically."""

TIME_RANGE_SELECTIVITIES = {"1%": 0.01, "10%": 0.10, "50%": 0.50}
"""Fraction of points per device returned by each time-range query.
Lower selectivity stresses index skipping; higher stresses throughput."""

# ── training_benchmark Settings ──────────────────────────────────────────────

TRAINING_WINDOW_SIZE = 120
"""Sliding-window size (data points) for the training benchmark.
Each window becomes one sample. Matches baseline_training.py."""

TRAINING_STRIDE = 60
"""Stride for sliding-window extraction.
stride = window_size / 2 gives 50% overlap, a common practice."""

TRAINING_BATCH_SIZE = 32
"""Mini-batch size for the PyTorch DataLoader."""

TRAINING_LEARNING_RATE = 1e-3
"""Adam optimizer learning rate."""

# ── File Paths ────────────────────────────────────────────────────────────────

_EXP_DIR = Path(__file__).parent

DATA_DIR = _EXP_DIR / "results" / "data"
"""Root directory for generated TsFile and Parquet shards.
Large files; gitignored. Regenerated automatically on first run."""

JSON_DIR = _EXP_DIR / "results" / "json"
"""Directory for saved benchmark result JSONs.
Small files (~10–50 KB); should be committed to git for reproducibility."""

FIGURES_DIR = _EXP_DIR / "results" / "figures"
"""Directory for saved figures (PDF + PNG).
Gitignored; regenerate with: python exp/plot_results.py --experiment all"""

# ── Plot Aesthetics ───────────────────────────────────────────────────────────

FIGURE_DPI = 300
"""Figure resolution in dots per inch.
300 for raster PNG; PDF output is always vector (DPI irrelevant)."""

FIGURE_FORMATS = ["pdf", "png"]
"""Formats saved for each figure.
PDF for journal/arXiv submission; PNG for slide decks and README previews."""

# Okabe-Ito colorblind-safe palette (perceptually distinct for 8% of readers)
#
# Three categories:
#   TsFile:     tsfile
#   PyArrow:    pyarrow_parquet, pyarrow_arrow
#   HuggingFace: hf_parquet, hf_arrow
COLORS = {
    "tsfile":          "#0072B2",   # blue       — TsFile
    "pyarrow_parquet": "#009E73",   # green      — PyArrow + Parquet
    "pyarrow_arrow":   "#D55E00",   # vermillion — PyArrow + Arrow IPC
    "hf_parquet":      "#E69F00",   # amber      — HuggingFace + Parquet
    "hf_arrow":        "#CC79A7",   # pink       — HuggingFace + Arrow IPC
}
LABELS = {
    "tsfile":          "TsFileDataset",
    "pyarrow_parquet": "PyArrow Parquet",
    "pyarrow_arrow":   "PyArrow Arrow",
    "hf_parquet":      "HF Parquet",
    "hf_arrow":        "HF Arrow",
}
MARKERS = {
    "tsfile":          "o",
    "pyarrow_parquet": "^",
    "pyarrow_arrow":   "D",
    "hf_parquet":      "s",
    "hf_arrow":        "P",
}

# training_benchmark colors (source × device combinations)
# Only one device is used per run (GPU if available, else CPU).
TRAIN_COLORS = {
    "tsfile_cpu":          "#0072B2",   # blue
    "pyarrow_parquet_cpu": "#009E73",   # green
    "pyarrow_arrow_cpu":   "#D55E00",   # vermillion
    "hf_parquet_cpu":      "#E69F00",   # amber
    "hf_arrow_cpu":        "#CC79A7",   # pink
    "tsfile_gpu":          "#0072B2",   # blue
    "pyarrow_parquet_gpu": "#009E73",   # green
    "pyarrow_arrow_gpu":   "#D55E00",   # vermillion
    "hf_parquet_gpu":      "#E69F00",   # amber
    "hf_arrow_gpu":        "#CC79A7",   # pink
}
TRAIN_LABELS = {
    "tsfile_cpu":          "TsFileDataset (CPU)",
    "pyarrow_parquet_cpu": "PyArrow Parquet (CPU)",
    "pyarrow_arrow_cpu":   "PyArrow Arrow (CPU)",
    "hf_parquet_cpu":      "HF Parquet (CPU)",
    "hf_arrow_cpu":        "HF Arrow (CPU)",
    "tsfile_gpu":          "TsFileDataset (GPU)",
    "pyarrow_parquet_gpu": "PyArrow Parquet (GPU)",
    "pyarrow_arrow_gpu":   "PyArrow Arrow (GPU)",
    "hf_parquet_gpu":      "HF Parquet (GPU)",
    "hf_arrow_gpu":        "HF Arrow (GPU)",
}

# api_overhead experiment layer colors
GC_COLORS = {
    "l0":        "#56B4E9",   # sky blue  — native TsFile SDK
    "l2":        "#0072B2",   # blue      — TsFileDataset wrapper
    "pq":        "#E69F00",   # amber     — Parquet baseline
}
GC_LABELS = {
    "l0":        "TsFile SDK",
    "l2":        "TsFileDataset",
    "pq":        "PyArrow Parquet",
}

FRAMEWORKS = ["tsfile", "pyarrow_parquet", "pyarrow_arrow", "hf_parquet", "hf_arrow"]
