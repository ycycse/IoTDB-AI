"""
plot/figures.py — Publication-quality figures for all three experiments.

Design choices for academic papers:
  - Okabe-Ito colorblind-safe palette (defined in config.py)
  - Error bars (±1σ) on every bar chart
  - 300 DPI PNG + vector PDF saved simultaneously
  - Sans-serif font, 11pt body / 12pt title
  - No top/right spines for a clean IEEE/ACM look
  - tight_layout with correct rect to avoid suptitle clipping
  - Log scale on per-point latency plots with minor grid lines
"""

from pathlib import Path
from typing import Dict

import numpy as np

from exp.config import (
    COLORS, LABELS, MARKERS,
    GC_COLORS, GC_LABELS,
    TRAIN_COLORS, TRAIN_LABELS,
    FRAMEWORKS, FIGURE_DPI, FIGURE_FORMATS,
)


# ── rcParams preamble ─────────────────────────────────────────────────────────

def _apply_rcparams():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family":        "sans-serif",
        "font.size":          11,
        "axes.titlesize":     12,
        "axes.labelsize":     11,
        "xtick.labelsize":    10,
        "ytick.labelsize":    10,
        "legend.fontsize":    9,
        "figure.dpi":         FIGURE_DPI,
        "savefig.dpi":        FIGURE_DPI,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.05,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
    })


def _save_figure(fig, figures_dir: Path, stem: str) -> None:
    """Save a figure in all configured formats."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for fmt in FIGURE_FORMATS:
        out = figures_dir / f"{stem}.{fmt}"
        fig.savefig(out)
        print(f"  Saved → {out}")


def _add_log_minor_grid(ax) -> None:
    """Add minor grid lines to a log-scale axis (improves readability)."""
    import matplotlib.ticker as ticker
    ax.yaxis.set_minor_locator(ticker.LogLocator(subs="auto"))
    ax.grid(True, which="both", axis="y", alpha=0.25)


# ── scale_benchmark figures ───────────────────────────────────────────────────

def plot_scale_benchmark(all_scale_results: dict, figures_dir: Path) -> None:
    """2×2 bar chart: 4 scenarios × scales, bars per framework.

    Error bars show ±1σ across BENCH_ITERATIONS runs.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed — skipping plots.")
        return

    _apply_rcparams()
    scales = list(all_scale_results.keys())
    x = np.arange(len(scales))
    n_fw = len(FRAMEWORKS)
    w = 0.8 / n_fw

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # ── 1. Random access (per-point, log scale) ────────────────────────
    ax = axes[0, 0]
    for i, k in enumerate(FRAMEWORKS):
        vals = []
        errs = []
        for s in scales:
            ra = all_scale_results[s]["random_access"]
            if k not in ra:
                continue
            n = ra["num_queries"]
            vals.append(ra[k].mean / n * 1e6)
            errs.append(ra[k].std  / n * 1e6)
        if not vals:
            continue
        ax.bar(x[:len(vals)] + (i - n_fw / 2 + 0.5) * w, vals, w,
               yerr=errs, capsize=3, error_kw={"elinewidth": 1},
               label=LABELS[k], color=COLORS[k])
    ax.set_ylabel("Per-point latency (µs)")
    ax.set_title("(1) Training Random Sampling")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_yscale("log")
    ax.legend(loc="best", framealpha=0.9, fontsize=8)
    _add_log_minor_grid(ax)

    # ── 2. Window sample (largest window per scale) ────────────────────
    ax = axes[0, 1]
    for i, k in enumerate(FRAMEWORKS):
        vals, errs = [], []
        for s in scales:
            ws = all_scale_results[s]["window_sample"]
            largest = max(ws.keys())
            if k not in ws[largest]:
                continue
            vals.append(ws[largest][k].mean * 1e3)
            errs.append(ws[largest][k].std  * 1e3)
        if not vals:
            continue
        ax.bar(x[:len(vals)] + (i - n_fw / 2 + 0.5) * w, vals, w,
               yerr=errs, capsize=3, error_kw={"elinewidth": 1},
               label=LABELS[k], color=COLORS[k])
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("(2) Training Window Sampling")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_yscale("log")
    ax.legend(loc="best", framealpha=0.9, fontsize=8)
    _add_log_minor_grid(ax)

    # ── 3. Time-range (10%) ────────────────────────────────────────────
    ax = axes[1, 0]
    for i, k in enumerate(FRAMEWORKS):
        vals, errs = [], []
        for s in scales:
            cell = all_scale_results[s]["time_range"]["10%"]
            if k not in cell:
                continue
            vals.append(cell[k].mean * 1e3)
            errs.append(cell[k].std  * 1e3)
        if not vals:
            continue
        ax.bar(x[:len(vals)] + (i - n_fw / 2 + 0.5) * w, vals, w,
               yerr=errs, capsize=3, error_kw={"elinewidth": 1},
               label=LABELS[k], color=COLORS[k])
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("(3) Inference Time-Range (10%)")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_yscale("log")
    ax.legend(loc="best", framealpha=0.9, fontsize=8)
    _add_log_minor_grid(ax)

    # ── 4. Multi-sensor fusion (cross-device, max devices) ─────────────
    ax = axes[1, 1]
    for i, k in enumerate(FRAMEWORKS):
        vals, errs = [], []
        for s in scales:
            mf = all_scale_results[s]["multi_fusion"]
            cross_keys = sorted(ky for ky in mf if ky.startswith("cross_dev"))
            key = cross_keys[-1] if cross_keys else list(mf.keys())[-1]
            if k not in mf[key]:
                continue
            vals.append(mf[key][k].mean * 1e3)
            errs.append(mf[key][k].std  * 1e3)
        if not vals:
            continue
        ax.bar(x[:len(vals)] + (i - n_fw / 2 + 0.5) * w, vals, w,
               yerr=errs, capsize=3, error_kw={"elinewidth": 1},
               label=LABELS[k], color=COLORS[k])
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("(4) Multi-Sensor Fusion (cross-device)")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_yscale("log")
    ax.legend(loc="best", framealpha=0.9, fontsize=8)
    _add_log_minor_grid(ax)

    plt.suptitle(
        "TsFileDataset vs PyArrow Parquet vs PyArrow Arrow vs HF Parquet vs HF Arrow — ML Workloads\n"
        f"(error bars = ±1σ, bars = median over {len(next(iter(all_scale_results.values()))['random_access']['tsfile'].times)} runs)",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _save_figure(fig, figures_dir, "scale_benchmark")
    plt.close()


# ── file_count_scaling figures ────────────────────────────────────────────────

def plot_file_count_scaling(fc_results: dict, figures_dir: Path) -> None:
    """2×2 line plot: 4 scenarios, x-axis = number of files."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed — skipping plots.")
        return

    _apply_rcparams()
    file_counts = sorted(fc_results.keys())

    scenarios = [
        ("(1) Training Random Sampling", "random_access"),
        ("(2) Training Window (10%)",    "window_sample"),
        ("(3) Inference Time-Range (10%)", "time_range"),
        ("(4) Multi-Sensor Fusion",      "multi_fusion"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for ax_idx, (title, key) in enumerate(scenarios):
        ax = axes[ax_idx]
        for k in FRAMEWORKS:
            vals = [fc_results[n][key][k].mean * 1e3
                    for n in file_counts if k in fc_results[n][key]]
            errs = [fc_results[n][key][k].std  * 1e3
                    for n in file_counts if k in fc_results[n][key]]
            fc_filtered = [n for n in file_counts if k in fc_results[n][key]]
            if not vals:
                continue
            ax.plot(fc_filtered, vals,
                    marker=MARKERS[k], label=LABELS[k],
                    color=COLORS[k], linewidth=1.5)
            ax.fill_between(fc_filtered,
                            [v - e for v, e in zip(vals, errs)],
                            [v + e for v, e in zip(vals, errs)],
                            color=COLORS[k], alpha=0.15)
        ax.set_xlabel("Number of Files")
        ax.set_ylabel("Median Latency (ms)")
        ax.set_title(title)
        ax.legend(loc="best", framealpha=0.9, fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        "File-Count Scaling: 1 device/file, total data grows with file count\n"
        "(shaded band = ±1σ)",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _save_figure(fig, figures_dir, "file_count_scaling")
    plt.close()


# ── api_overhead figures ──────────────────────────────────────────────────────

def plot_api_overhead(all_gc_results: dict, figures_dir: Path) -> None:
    """1×3 bar chart: L0/L2/PQ overhead across sub-scenarios."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed — skipping plots.")
        return

    _apply_rcparams()
    scales = list(all_gc_results.keys())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Determine which layer keys are present
    sample_tr = list(all_gc_results.values())[0]["time_range"]["10%"]
    bar_keys = [k for k in ["l0", "l2", "pq"] if k in sample_tr]
    n_bars = len(bar_keys)
    w = 0.8 / n_bars
    x = np.arange(len(scales))

    # ── 1. Time-Range at 10% ────────────────────────────────────────────
    ax = axes[0]
    for i, k in enumerate(bar_keys):
        vals = [all_gc_results[s]["time_range"]["10%"][k].mean * 1e3 for s in scales]
        errs = [all_gc_results[s]["time_range"]["10%"][k].std  * 1e3 for s in scales]
        ax.bar(x + (i - n_bars / 2 + 0.5) * w, vals, w,
               yerr=errs, capsize=3, error_kw={"elinewidth": 1},
               label=GC_LABELS[k], color=GC_COLORS[k])
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("(1) Time-Range Query (10%)")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.legend(fontsize=8, loc="best", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

    # ── 2. Multi-Field (max fields) ─────────────────────────────────────
    ax = axes[1]
    for i, k in enumerate(bar_keys):
        vals, errs = [], []
        for s in scales:
            mf = all_gc_results[s]["multi_field"]
            max_nf = max(mf.keys())
            cell = mf[max_nf]
            vals.append(cell[k].mean * 1e3 if k in cell else 0)
            errs.append(cell[k].std  * 1e3 if k in cell else 0)
        ax.bar(x + (i - n_bars / 2 + 0.5) * w, vals, w,
               yerr=errs, capsize=3, error_kw={"elinewidth": 1},
               label=GC_LABELS[k], color=GC_COLORS[k])
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("(2) Multi-Field Query (10%)")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.legend(fontsize=8, loc="best", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

    # ── 3. Random Access (per-point, log scale) ─────────────────────────
    ax = axes[2]
    ra_keys = [k for k in ["l0", "l2", "pq"]
               if k in list(all_gc_results.values())[0]["random_access"]]
    n_ra = len(ra_keys)
    w_ra = 0.8 / n_ra
    for i, k in enumerate(ra_keys):
        vals = [all_gc_results[s]["random_access"][k].mean
                / all_gc_results[s]["random_access"]["num_queries"] * 1e6
                for s in scales]
        errs = [all_gc_results[s]["random_access"][k].std
                / all_gc_results[s]["random_access"]["num_queries"] * 1e6
                for s in scales]
        ax.bar(x + (i - n_ra / 2 + 0.5) * w_ra, vals, w_ra,
               yerr=errs, capsize=3, error_kw={"elinewidth": 1},
               label=GC_LABELS[k], color=GC_COLORS[k])
    ax.set_ylabel("Per-point latency (µs)")
    ax.set_title("(3) Random Point Access")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_yscale("log")
    ax.legend(fontsize=8, loc="best", framealpha=0.9)
    _add_log_minor_grid(ax)

    plt.suptitle(
        "API Overhead: L0 Native vs L2 TsFileDataset vs Parquet — Single Shard\n"
        "(error bars = ±1σ)",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    _save_figure(fig, figures_dir, "api_overhead")
    plt.close()


# ── training_benchmark figures ───────────────────────────────────────────────

def plot_training_benchmark(all_train_results: dict, figures_dir: Path,
                            filename: str = "training_benchmark") -> None:
    """1×2 grouped bar chart: data loading + training epoch per scale.

    Bars are grouped by data source × device combination.
    Error bars show ±1σ across BENCH_ITERATIONS runs.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed — skipping plots.")
        return

    _apply_rcparams()
    scales = list(all_train_results.keys())

    # Determine bar keys from first scale
    sample = all_train_results[scales[0]]
    bar_keys = sorted(sample["data_loading"].keys())
    n_bars = len(bar_keys)

    x = np.arange(len(scales))
    w = 0.8 / n_bars

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Panel (a): Data Loading ──────────────────────────────────────────
    ax = axes[0]
    for i, key in enumerate(bar_keys):
        vals = [all_train_results[s]["data_loading"][key].mean
                for s in scales]
        errs = [all_train_results[s]["data_loading"][key].std
                for s in scales]
        ax.bar(x + (i - n_bars / 2 + 0.5) * w, vals, w,
               yerr=errs, capsize=3, error_kw={"elinewidth": 1},
               label=TRAIN_LABELS.get(key, key),
               color=TRAIN_COLORS.get(key, f"C{i}"))
    ax.set_ylabel("Time (seconds)")
    ax.set_title("(a) Data Loading")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.legend(loc="best", framealpha=0.9, fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # ── Panel (b): Full Training Epoch ───────────────────────────────────
    ax = axes[1]
    for i, key in enumerate(bar_keys):
        vals = [all_train_results[s]["training_epoch"][key].mean
                for s in scales]
        errs = [all_train_results[s]["training_epoch"][key].std
                for s in scales]
        ax.bar(x + (i - n_bars / 2 + 0.5) * w, vals, w,
               yerr=errs, capsize=3, error_kw={"elinewidth": 1},
               label=TRAIN_LABELS.get(key, key),
               color=TRAIN_COLORS.get(key, f"C{i}"))
    ax.set_ylabel("Time (seconds)")
    ax.set_title("(b) Full Training Epoch")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.legend(loc="best", framealpha=0.9, fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Suptitle with device info
    sample_meta = all_train_results[scales[0]]["metadata"]
    gpu_str = (sample_meta["gpu_name"]
               if sample_meta["gpu_available"] else "CPU only")
    n_iters = len(list(sample["training_epoch"].values())[0].times)
    dev_str = sample_meta.get("device", "gpu" if sample_meta["gpu_available"] else "cpu").upper()

    plt.suptitle(
        f"Training Loop Benchmark: 5 Frameworks × {dev_str}\n"
        f"(error bars = ±1σ over {n_iters} runs, {gpu_str})",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    _save_figure(fig, figures_dir, filename)
    plt.close()


# ── file_size figure ──────────────────────────────────────────────────────────

def plot_file_size(size_results: dict, figures_dir: Path) -> None:
    """Grouped bar chart: on-disk MiB per format × scale."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed — skipping plots.")
        return

    _apply_rcparams()

    scales = sorted(size_results.keys())
    x = np.arange(len(scales))
    formats = [
        ("tsfile_bytes",    "TsFileDataset", COLORS["tsfile"]),
        ("parquet_bytes",   "PyArrow Parquet",   COLORS["pyarrow_parquet"]),
        ("arrow_ipc_bytes", "PyArrow Arrow", COLORS["pyarrow_arrow"]),
    ]
    n_bars = len(formats)
    w = 0.6 / n_bars

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── Panel (a): total MiB ────────────────────────────────────────────
    ax = axes[0]
    for i, (key, label, color) in enumerate(formats):
        vals = [size_results[s][key] / 1024 / 1024 for s in scales]
        ax.bar(x + (i - n_bars / 2 + 0.5) * w, vals, w, label=label, color=color)
    ax.set_ylabel("Total size (MiB)")
    ax.set_title("(a) Total On-Disk Size")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.legend(loc="best", framealpha=0.9, fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # ── Panel (b): bytes per cell (normalized) ─────────────────────────
    ax = axes[1]
    for i, (key, label, color) in enumerate(formats):
        vals = [size_results[s][key] / size_results[s]["num_cells"] for s in scales]
        ax.bar(x + (i - n_bars / 2 + 0.5) * w, vals, w, label=label, color=color)
    ax.set_ylabel("Bytes per cell")
    ax.set_title("(b) Storage Efficiency (bytes / cell)")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.legend(loc="best", framealpha=0.9, fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.suptitle(
        "On-Disk Storage: TsFile vs Parquet vs Arrow IPC\n"
        "(Parquet uses Snappy compression; Arrow IPC is uncompressed)",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    _save_figure(fig, figures_dir, "file_size")
    plt.close()
