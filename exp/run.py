"""
run.py — Unified CLI entry point for all benchmark experiments.

Usage
-----
  # Run scale_benchmark at multiple scales, then save and plot
  python exp/run.py scale_benchmark --scales small medium large --plot

  # Run scale_benchmark with device-sharded files (one device per file)
  python exp/run.py scale_benchmark --scales small medium --shard-mode device --plot

  # Run file_count_scaling with medium-sized per-device data
  python exp/run.py file_count_scaling --fc-scale medium --plot

  # Run api_overhead on medium and large scales
  python exp/run.py api_overhead --scales medium large --plot

  # Run all three experiments in one command
  python exp/run.py all --scales small --plot

  # Skip re-running the benchmark, load saved JSON and re-plot
  python exp/run.py scale_benchmark --scales small --skip-bench --plot

Parameter overrides
-------------------
  --iterations N     Override BENCH_ITERATIONS from config.py
  --shard-mode M     Sharding strategy for scale_benchmark: 'time' or 'device'
  --data-dir PATH    Override DATA_DIR from config.py
  --results-dir PATH Override JSON_DIR from config.py
  --figures-dir PATH Override FIGURES_DIR from config.py

Output
------
  Results → exp/results/json/<experiment>_<scales>_<timestamp>.json
  Figures → exp/results/figures/<experiment>.{pdf,png}
"""

import argparse
import datetime
import sys
from pathlib import Path

# ── Make the project root importable ──────────────────────────────────────────
_project_root = Path(__file__).parent.parent
sys.path.insert(0, str(_project_root))

from exp.config import (
    SCALE_CONFIGS, FILE_COUNT_LIST,
    DATA_DIR, JSON_DIR, FIGURES_DIR,
    BENCH_ITERATIONS,
)
from exp.core.io import save_results, load_results, list_result_files
from exp.experiments.scale_benchmark import run_scale_benchmark
from exp.experiments.file_count_scaling import run_file_count_scaling
from exp.experiments.api_overhead import run_api_overhead
from exp.experiments.training_benchmark import run_training_benchmark
from exp.experiments.training_time_benchmark import run_training_time_benchmark
from exp.experiments.file_size import run_file_size
from exp.report.tables import (
    print_scale_benchmark,
    print_file_count_scaling,
    print_api_overhead,
    print_training_benchmark,
    print_file_size,
)
from exp.plot.figures import (
    plot_scale_benchmark,
    plot_file_count_scaling,
    plot_api_overhead,
    plot_training_benchmark,
    plot_file_size,
)


# ── Timestamp helper ──────────────────────────────────────────────────────────

def _ts() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Per-experiment runners ────────────────────────────────────────────────────

def _run_scale_benchmark(args) -> None:
    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    iterations  = args.iterations
    shard_mode  = getattr(args, "shard_mode", "time")

    if args.skip_bench:
        files = list_result_files(results_dir)
        matching = [f for f in files if f.stem.startswith(f"scale_benchmark_{shard_mode}")]
        if not matching:
            # Fall back to legacy naming (without shard_mode prefix)
            matching = [f for f in files if f.stem.startswith("scale_benchmark")]
        if not matching:
            print("ERROR: No saved scale_benchmark results found. Remove --skip-bench to run.")
            sys.exit(1)
        path = matching[0]
        all_results = load_results(path)
    else:
        all_results = run_scale_benchmark(args.scales, data_dir, iterations, shard_mode)
        stem = f"scale_benchmark_{shard_mode}_{'_'.join(args.scales)}_{_ts()}"
        save_results(
            all_results, results_dir / f"{stem}.json",
            metadata={"experiment": "scale_benchmark", "scales": args.scales,
                      "iterations": iterations, "shard_mode": shard_mode},
        )

    for scale in args.scales:
        if scale in all_results:
            print_scale_benchmark(scale, SCALE_CONFIGS[scale], all_results[scale])

    if args.plot:
        plot_scale_benchmark(all_results, figures_dir)


def _run_file_count_scaling(args) -> None:
    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    iterations  = args.iterations
    fc_scale    = args.fc_scale
    shard_mode  = getattr(args, "shard_mode", "time")

    if args.skip_bench:
        files = list_result_files(results_dir)
        matching = [f for f in files if f.stem.startswith(f"file_count_scaling_{shard_mode}")]
        if not matching:
            matching = [f for f in files if f.stem.startswith("file_count_scaling")]
        if not matching:
            print("ERROR: No saved file_count_scaling results found. Remove --skip-bench to run.")
            sys.exit(1)
        fc_results = load_results(matching[0])
    else:
        fc_results = run_file_count_scaling(fc_scale, data_dir, iterations, shard_mode=shard_mode)
        stem = f"file_count_scaling_{shard_mode}_{fc_scale}_{_ts()}"
        save_results(
            fc_results, results_dir / f"{stem}.json",
            metadata={"experiment": "file_count_scaling", "fc_scale": fc_scale,
                      "iterations": iterations, "shard_mode": shard_mode},
        )

    print_file_count_scaling(fc_results, SCALE_CONFIGS[fc_scale])

    if args.plot:
        plot_file_count_scaling(fc_results, figures_dir)


def _run_api_overhead(args) -> None:
    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    iterations  = args.iterations
    shard_mode  = getattr(args, "shard_mode", "time")

    if args.skip_bench:
        files = list_result_files(results_dir)
        matching = [f for f in files if f.stem.startswith("api_overhead")]
        if not matching:
            print("ERROR: No saved api_overhead results found. Remove --skip-bench to run.")
            sys.exit(1)
        all_results = load_results(matching[0])
    else:
        all_results = run_api_overhead(args.scales, data_dir, iterations, shard_mode)
        stem = f"api_overhead_{shard_mode}_{'_'.join(args.scales)}_{_ts()}"
        save_results(
            all_results, results_dir / f"{stem}.json",
            metadata={"experiment": "api_overhead", "scales": args.scales,
                      "iterations": iterations, "shard_mode": shard_mode},
        )

    for scale in args.scales:
        if scale in all_results:
            print_api_overhead(scale, SCALE_CONFIGS[scale], all_results[scale])

    if args.plot:
        plot_api_overhead(all_results, figures_dir)


def _run_training_benchmark(args) -> None:
    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    iterations  = args.iterations
    shard_mode  = getattr(args, "shard_mode", "time")

    if args.skip_bench:
        files = list_result_files(results_dir)
        matching = [f for f in files if f.stem.startswith(f"training_benchmark_{shard_mode}")]
        if not matching:
            # Fall back to legacy naming (without shard_mode prefix)
            matching = [f for f in files if f.stem.startswith("training_benchmark")]
        if not matching:
            print("ERROR: No saved training_benchmark results found. "
                  "Remove --skip-bench to run.")
            sys.exit(1)
        all_results = load_results(matching[0])
    else:
        all_results = run_training_benchmark(args.scales, data_dir, iterations,
                                             shard_mode)
        stem = f"training_benchmark_{shard_mode}_{'_'.join(args.scales)}_{_ts()}"
        save_results(
            all_results, results_dir / f"{stem}.json",
            metadata={"experiment": "training_benchmark",
                      "scales": args.scales, "iterations": iterations,
                      "shard_mode": shard_mode},
        )

    for scale in args.scales:
        if scale in all_results:
            print_training_benchmark(scale, SCALE_CONFIGS[scale],
                                     all_results[scale])

    if args.plot:
        plot_training_benchmark(all_results, figures_dir)


def _run_training_time_benchmark(args) -> None:
    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    iterations  = args.iterations
    shard_mode  = getattr(args, "shard_mode", "time")

    if args.skip_bench:
        files = list_result_files(results_dir)
        matching = [f for f in files
                    if f.stem.startswith(f"training_time_benchmark_{shard_mode}")]
        if not matching:
            matching = [f for f in files
                        if f.stem.startswith("training_time_benchmark")]
        if not matching:
            print("ERROR: No saved training_time_benchmark results found. "
                  "Remove --skip-bench to run.")
            sys.exit(1)
        all_results = load_results(matching[0])
    else:
        all_results = run_training_time_benchmark(args.scales, data_dir,
                                                   iterations, shard_mode)
        stem = f"training_time_benchmark_{shard_mode}_{'_'.join(args.scales)}_{_ts()}"
        save_results(
            all_results, results_dir / f"{stem}.json",
            metadata={"experiment": "training_time_benchmark",
                      "scales": args.scales, "iterations": iterations,
                      "shard_mode": shard_mode},
        )

    for scale in args.scales:
        if scale in all_results:
            print_training_benchmark(scale, SCALE_CONFIGS[scale],
                                     all_results[scale])

    if args.plot:
        plot_training_benchmark(all_results, figures_dir,
                                filename="training_time_benchmark")


def _run_file_size(args) -> None:
    data_dir    = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    shard_mode  = getattr(args, "shard_mode", "time")

    if args.skip_bench:
        files = list_result_files(results_dir)
        matching = [f for f in files if f.stem.startswith("file_size")]
        if not matching:
            print("ERROR: No saved file_size results found. Remove --skip-bench to run.")
            sys.exit(1)
        all_results = load_results(matching[0])
    else:
        all_results = run_file_size(args.scales, data_dir, shard_mode)
        stem = f"file_size_{shard_mode}_{'_'.join(args.scales)}_{_ts()}"
        save_results(
            all_results, results_dir / f"{stem}.json",
            metadata={"experiment": "file_size", "scales": args.scales,
                      "shard_mode": shard_mode},
        )

    print_file_size(all_results)

    if args.plot:
        plot_file_size(all_results, figures_dir)


# ── Argument parser ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python exp/run.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="experiment", required=True)

    # Shared arguments
    def add_common(p):
        p.add_argument(
            "--iterations", type=int, default=BENCH_ITERATIONS,
            help=f"Timed iterations per scenario (default: {BENCH_ITERATIONS} from config.py).",
        )
        p.add_argument("--plot", action="store_true",
                       help="Save figures after running.")
        p.add_argument("--skip-bench", action="store_true",
                       help="Load most recent saved JSON; skip re-running the benchmark.")
        p.add_argument("--data-dir",    default=str(DATA_DIR),    metavar="PATH",
                       help="Root directory for generated data files.")
        p.add_argument("--results-dir", default=str(JSON_DIR),    metavar="PATH",
                       help="Directory for saved JSON result files.")
        p.add_argument("--figures-dir", default=str(FIGURES_DIR), metavar="PATH",
                       help="Directory for saved figures (PDF/PNG).")

    # scale_benchmark
    p_scale = subparsers.add_parser(
        "scale_benchmark",
        help="Latency vs. data size (small/medium/large), with configurable sharding mode.",
    )
    p_scale.add_argument(
        "--scales", nargs="+", default=["small"],
        choices=list(SCALE_CONFIGS.keys()),
        help="Data scale(s) to run (default: small).",
    )
    p_scale.add_argument(
        "--shard-mode", default="time",
        choices=["time", "device"],
        help="Sharding strategy: 'time' = all devices per file, split by time "
             "(default); 'device' = one device per file, split by time.",
    )
    add_common(p_scale)

    # file_count_scaling
    p_fc = subparsers.add_parser(
        "file_count_scaling",
        help="Latency vs. number of files (1→100, 1 device/file).",
    )
    p_fc.add_argument(
        "--fc-scale", default="medium",
        choices=list(SCALE_CONFIGS.keys()),
        help="Per-device data size (default: medium).",
    )
    p_fc.add_argument(
        "--shard-mode", default="time",
        choices=["time", "device"],
        help="Sharding strategy: 'time' = one file per device (default); "
             "'device' = each device split into NUM_SHARDS time-shard files.",
    )
    add_common(p_fc)

    # api_overhead
    p_api = subparsers.add_parser(
        "api_overhead",
        help="TsFileDataFrame wrapper cost vs. native L0 API vs. Parquet (single shard).",
    )
    p_api.add_argument(
        "--scales", nargs="+", default=["small"],
        choices=list(SCALE_CONFIGS.keys()),
        help="Scale(s) to use (default: small). Reuses scale_benchmark shards.",
    )
    p_api.add_argument(
        "--shard-mode", default="time",
        choices=["time", "device"],
        help="Sharding strategy: 'time' = all devices per file, split by time "
             "(default); 'device' = one device per file, split by time.",
    )
    add_common(p_api)

    # training_benchmark
    p_train = subparsers.add_parser(
        "training_benchmark",
        help="End-to-end PyTorch training loop: TsFile vs Parquet vs Arrow IPC, CPU vs GPU.",
    )
    p_train.add_argument(
        "--scales", nargs="+", default=["small"],
        choices=list(SCALE_CONFIGS.keys()),
        help="Data scale(s) to run (default: small).",
    )
    p_train.add_argument(
        "--shard-mode", default="time",
        choices=["time", "device"],
        help="Sharding strategy: 'time' = all devices per file, split by time "
             "(default); 'device' = one device per file, split by time.",
    )
    add_common(p_train)

    # training_time_benchmark
    p_train_time = subparsers.add_parser(
        "training_time_benchmark",
        help="End-to-end training loop using time-range queries for all frameworks.",
    )
    p_train_time.add_argument(
        "--scales", nargs="+", default=["small"],
        choices=list(SCALE_CONFIGS.keys()),
        help="Data scale(s) to run (default: small).",
    )
    p_train_time.add_argument(
        "--shard-mode", default="time",
        choices=["time", "device"],
        help="Sharding strategy (default: time).",
    )
    add_common(p_train_time)

    # file_size
    p_size = subparsers.add_parser(
        "file_size",
        help="On-disk storage size comparison: TsFile vs Parquet vs Arrow IPC.",
    )
    p_size.add_argument(
        "--scales", nargs="+", default=list(SCALE_CONFIGS.keys()),
        choices=list(SCALE_CONFIGS.keys()),
        help="Scale(s) to measure (default: all scales).",
    )
    p_size.add_argument(
        "--shard-mode", default="time",
        choices=["time", "device"],
    )
    add_common(p_size)

    # all
    p_all = subparsers.add_parser(
        "all",
        help="Run all three experiments sequentially.",
    )
    p_all.add_argument(
        "--scales", nargs="+", default=["small"],
        choices=list(SCALE_CONFIGS.keys()),
    )
    p_all.add_argument(
        "--fc-scale", default="medium",
        choices=list(SCALE_CONFIGS.keys()),
    )
    p_all.add_argument(
        "--shard-mode", default="time",
        choices=["time", "device"],
        help="Sharding strategy for scale_benchmark (default: time).",
    )
    add_common(p_all)

    return parser


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args = parser.parse_args()

    print("=" * 78)
    print("  TsFileDataFrame Benchmark Suite")
    print(f"  Experiment: {args.experiment}  |  Iterations: {args.iterations}")
    print("=" * 78)

    if args.experiment == "scale_benchmark":
        _run_scale_benchmark(args)
    elif args.experiment == "file_count_scaling":
        _run_file_count_scaling(args)
    elif args.experiment == "api_overhead":
        _run_api_overhead(args)
    elif args.experiment == "training_benchmark":
        _run_training_benchmark(args)
    elif args.experiment == "training_time_benchmark":
        _run_training_time_benchmark(args)
    elif args.experiment == "file_size":
        _run_file_size(args)
    elif args.experiment == "all":
        _run_scale_benchmark(args)
        _run_file_count_scaling(args)
        _run_api_overhead(args)
        _run_training_benchmark(args)
        _run_file_size(args)

    print(f"\n{'=' * 78}")
    print("  Done.")
    print(f"{'=' * 78}")


if __name__ == "__main__":
    main()
