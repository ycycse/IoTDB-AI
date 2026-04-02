"""
plot_results.py — Regenerate figures from saved JSON without re-running benchmarks.

Runs in <5 seconds. Useful after tweaking plot aesthetics in plot/figures.py.

Usage
-----
  # Regenerate all figures from the most recent saved results
  python exp/plot_results.py --experiment all

  # Regenerate a specific experiment
  python exp/plot_results.py --experiment scale_benchmark

  # List available saved result files
  python exp/plot_results.py --list

  # Override output directory or format
  python exp/plot_results.py --experiment all --figures-dir /tmp/figs --format pdf
"""

import argparse
import sys
from pathlib import Path

_project_root = Path(__file__).parent.parent
sys.path.insert(0, str(_project_root))

from exp.config import JSON_DIR, FIGURES_DIR, SCALE_CONFIGS
from exp.core.io import load_results, list_result_files
from exp.plot.figures import (
    plot_scale_benchmark,
    plot_file_count_scaling,
    plot_api_overhead,
)


def _find_latest(json_dir: Path, prefix: str) -> Path:
    """Return the most recent JSON file matching *prefix*, or raise."""
    files = [f for f in list_result_files(json_dir) if f.stem.startswith(prefix)]
    if not files:
        raise FileNotFoundError(
            f"No saved results matching '{prefix}' in {json_dir}.\n"
            f"Run the benchmark first: python exp/run.py {prefix} ..."
        )
    return files[0]  # list_result_files returns newest-first


def _plot_scale_benchmark(json_dir: Path, figures_dir: Path) -> None:
    path = _find_latest(json_dir, "scale_benchmark")
    results = load_results(path)
    plot_scale_benchmark(results, figures_dir)


def _plot_file_count_scaling(json_dir: Path, figures_dir: Path) -> None:
    path = _find_latest(json_dir, "file_count_scaling")
    results = load_results(path)
    # fc_scale config is stored in JSON _meta; use any SCALE_CONFIGS entry as fallback
    plot_file_count_scaling(results, figures_dir)


def _plot_api_overhead(json_dir: Path, figures_dir: Path) -> None:
    path = _find_latest(json_dir, "api_overhead")
    results = load_results(path)
    plot_api_overhead(results, figures_dir)


def main():
    parser = argparse.ArgumentParser(
        prog="python exp/plot_results.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--experiment", "-e",
        choices=["scale_benchmark", "file_count_scaling", "api_overhead", "all"],
        default="all",
        help="Which experiment to plot (default: all).",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List available saved result files and exit.",
    )
    parser.add_argument(
        "--results-dir", default=str(JSON_DIR), metavar="PATH",
        help="Directory containing saved JSON result files.",
    )
    parser.add_argument(
        "--figures-dir", default=str(FIGURES_DIR), metavar="PATH",
        help="Directory to write figures into.",
    )
    args = parser.parse_args()

    json_dir    = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)

    if args.list:
        files = list_result_files(json_dir)
        if not files:
            print(f"No result files in {json_dir}")
        else:
            print(f"Saved results in {json_dir} (newest first):")
            for f in files:
                import datetime
                mtime = datetime.datetime.fromtimestamp(f.stat().st_mtime)
                print(f"  {f.name:<55}  {mtime:%Y-%m-%d %H:%M:%S}")
        return

    exp = args.experiment
    if exp in ("scale_benchmark", "all"):
        _plot_scale_benchmark(json_dir, figures_dir)
    if exp in ("file_count_scaling", "all"):
        try:
            _plot_file_count_scaling(json_dir, figures_dir)
        except FileNotFoundError as e:
            print(f"  Skipping file_count_scaling: {e}")
    if exp in ("api_overhead", "all"):
        try:
            _plot_api_overhead(json_dir, figures_dir)
        except FileNotFoundError as e:
            print(f"  Skipping api_overhead: {e}")

    print("Done.")


if __name__ == "__main__":
    main()
