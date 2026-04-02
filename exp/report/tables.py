"""
report/tables.py — Console table formatting for all three experiments.

Functions here only read results dicts; they never run benchmarks or write files.
"""

from exp.config import FRAMEWORKS, LABELS, NUM_SHARDS, TRAIN_LABELS


# ── Formatting helpers ────────────────────────────────────────────────────────

def fmt_time(seconds: float) -> str:
    """Format a duration as a human-readable string with appropriate units."""
    if seconds < 0.001:
        return f"{seconds * 1e6:.0f} µs"
    elif seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    else:
        return f"{seconds:.3f} s"


def _pct_delta(a_mean: float, b_mean: float) -> str:
    """Format how much slower *a* is than *b* as a percentage string."""
    if b_mean <= 0:
        return ""
    ratio = (a_mean - b_mean) / b_mean * 100
    return f"+{ratio:.0f}%" if ratio >= 0 else f"{ratio:.0f}%"


def _header(title: str) -> None:
    print(f"\n{'=' * 78}")
    print(f"  {title}")
    print(f"{'=' * 78}")


def _print_row(data: dict, keys=FRAMEWORKS) -> None:
    """Print mean ± std for each framework key in *data*."""
    parts = []
    for k in keys:
        r = data[k]
        parts.append(f"{r.name:>16}: {fmt_time(r.mean):>10} ± {fmt_time(r.std):>8}")
    print("       " + "  |  ".join(parts))


def _print_row_c(data: dict, keys=("l0", "l2", "pq")) -> None:
    """Print one row for api_overhead, including overhead annotations."""
    present = [k for k in keys if k in data]
    parts = []
    for k in present:
        r = data[k]
        parts.append(f"{r.name:>14}: {fmt_time(r.mean):>10} ± {fmt_time(r.std):>8}")
    print("       " + "  |  ".join(parts))

    if all(k in data for k in ("l0", "l2", "pq")):
        l0   = data["l0"].mean
        l2   = data["l2"].mean
        pq_m = data["pq"].mean
        print(f"       DataFrame wrapper: {_pct_delta(l2, l0)}  |  "
              f"L0/PQ = {l0 / pq_m:.2f}×  |  "
              f"L2/PQ = {l2 / pq_m:.2f}×")


# ── scale_benchmark ───────────────────────────────────────────────────────────

def print_scale_benchmark(scale_name: str, cfg: dict, results: dict) -> None:
    """Print console table for one scale of scale_benchmark."""
    total = cfg["num_devices"] * cfg["points_per_device"]
    _header(
        f"scale_benchmark [{scale_name}]  "
        f"{total:,} rows  ({cfg['num_devices']} dev × {cfg['num_fields']} fields × "
        f"{cfg['points_per_device']:,} pts)  {NUM_SHARDS} shards"
    )

    if "random_access" in results:
        ra = results["random_access"]
        n = ra["num_queries"]
        print(f"\n  1. Training Random Sampling ({n} random points)")
        _print_row(ra)
        per_pt_parts = [f"{LABELS.get(k, k)} {fmt_time(ra[k].mean / n)}"
                        for k in FRAMEWORKS if k in ra]
        print("       Per-point:  " + "  |  ".join(per_pt_parts))

    if "window_sample" in results:
        ws = results["window_sample"]
        print(f"\n  2. Training Window Sampling (cross-shard)")
        for win_size, data in ws.items():
            print(f"     Window = {data['label']}:")
            _print_row(data)

    if "time_range" in results:
        tr = results["time_range"]
        print(f"\n  3. Inference Time-Range Query")
        for sel, data in tr.items():
            print(f"     Selectivity {sel} ({data['num_points']:,} pts):")
            _print_row(data)

    if "multi_fusion" in results:
        mf = results["multi_fusion"]
        print(f"\n  4. Multi-Sensor Fusion")
        for key, data in mf.items():
            print(f"     {data['label']} ({data['num_points']:,} pts × {data['num_series']} series):")
            _print_row(data)


# ── file_count_scaling ────────────────────────────────────────────────────────

def print_file_count_scaling(fc_results: dict, cfg: dict) -> None:
    """Print console table for the file_count_scaling experiment."""
    ppd = cfg["points_per_device"]
    _header(f"file_count_scaling  ({ppd:,} pts/device, 1 file/device)")

    scenarios = [
        ("Random Access", "random_access"),
        ("Window Sample (10%)", "window_sample"),
        ("Time-Range (10%)", "time_range"),
        ("Multi-Sensor Fusion", "multi_fusion"),
    ]
    for title, key in scenarios:
        print(f"\n  {title}:")
        headers = "  ".join(f"{LABELS.get(k, k):>18}" for k in FRAMEWORKS)
        print(f"     {'Files':>6}  {headers}")
        print(f"     {'─' * 6}  " + "  ".join(["─" * 18] * len(FRAMEWORKS)))
        for n in sorted(fc_results.keys()):
            d = fc_results[n][key]
            vals = "  ".join(
                f"{fmt_time(d[k].mean):>18}" if k in d else f"{'N/A':>18}"
                for k in FRAMEWORKS
            )
            print(f"     {n:>6}  {vals}")


# ── api_overhead ──────────────────────────────────────────────────────────────

def print_api_overhead(scale_name: str, cfg: dict, results: dict) -> None:
    """Print console table for one scale of api_overhead."""
    shard_ppd   = results["shard_ppd"]
    shard_total = results["shard_total"]
    tsfile_path = results["tsfile_path"].split("/")[-1]

    _header(
        f"api_overhead [{scale_name}]  —  {tsfile_path}\n"
        f"  {shard_total:,} rows per shard  "
        f"({cfg['num_devices']} dev × {shard_ppd:,} pts/dev  ×  {cfg['num_fields']} fields)"
    )

    # 1. Time-Range
    tr = results["time_range"]
    print(f"\n  1. Time-Range Query  (field=f0, device=dev_0000)")
    for sel, data in tr.items():
        print(f"     Selectivity {sel} ({data['num_points']:,} pts):")
        _print_row_c(data)

    # 2. Multi-Field
    mf = results["multi_field"]
    print(f"\n  2. Multi-Field Query  (device=dev_0000, 10% rows)")
    for n_fields, data in sorted(mf.items()):
        print(f"     {n_fields} fields ({data['num_points']:,} pts × {n_fields} fields):")
        _print_row_c(data)

    # 3. Random Access
    ra = results["random_access"]
    n = ra["num_queries"]
    print(f"\n  3. Random Point Access ({n} points)")
    parts = []
    for k in ("l0", "l2", "pq"):
        r = ra[k]
        parts.append(f"{r.name:>14}: {fmt_time(r.mean):>10} ± {fmt_time(r.std):>8}")
    print("       " + "  |  ".join(parts))
    l0   = ra["l0"].mean
    l2   = ra["l2"].mean
    pq_m = ra["pq"].mean
    print(f"       Per-point:  L0 {fmt_time(l0 / n)}  |  "
          f"L2 {fmt_time(l2 / n)}  |  PQ {fmt_time(pq_m / n)}")
    print(f"       DataFrame wrapper: {_pct_delta(l2, l0)}  |  "
          f"L0/PQ = {l0 / pq_m:.2f}×  |  L2/PQ = {l2 / pq_m:.2f}×")


# ── training_benchmark ───────────────────────────────────────────────────────

def print_training_benchmark(scale_name: str, cfg: dict, results: dict) -> None:
    """Print console table for one scale of training_benchmark."""
    total = cfg["num_devices"] * cfg["points_per_device"]
    meta = results["metadata"]
    _header(
        f"training_benchmark [{scale_name}]  "
        f"{total:,} rows  |  "
        f"window={meta['window_size']}  batch={meta['batch_size']}  |  "
        f"{meta['num_windows']:,} windows"
    )

    gpu_info = (f"  GPU: {meta['gpu_name']}"
                if meta["gpu_available"] else "  GPU: not available")
    print(gpu_info)

    all_keys = sorted(results["data_loading"].keys())

    print(f"\n  1. Data Loading (DataLoader iteration + .to(device))")
    for key in all_keys:
        r = results["data_loading"][key]
        label = TRAIN_LABELS.get(key, key)
        print(f"       {label:>20}: {fmt_time(r.mean):>10} ± {fmt_time(r.std):>8}")

    print(f"\n  2. Full Training Epoch (data load + forward + backward + step)")
    for key in all_keys:
        r = results["training_epoch"][key]
        label = TRAIN_LABELS.get(key, key)
        print(f"       {label:>20}: {fmt_time(r.mean):>10} ± {fmt_time(r.std):>8}")

    # Speedup summaries (single-device: auto-detects GPU or CPU)
    dl = results["data_loading"]
    te = results["training_epoch"]
    dev = meta.get("device", "gpu" if meta["gpu_available"] else "cpu")

    # Cross-source ratios vs PyArrow Parquet
    pq_key = f"pyarrow_parquet_{dev}"
    for src in ("tsfile", "pyarrow_arrow", "hf_parquet", "hf_arrow"):
        src_key = f"{src}_{dev}"
        if src_key in dl and pq_key in dl:
            ratio_dl = (dl[src_key].mean / dl[pq_key].mean
                        if dl[pq_key].mean > 0 else float("inf"))
            ratio_te = (te[src_key].mean / te[pq_key].mean
                        if te[pq_key].mean > 0 else float("inf"))
            label = TRAIN_LABELS.get(src_key, src_key).split(" (")[0]
            print(f"\n  {dev.upper()} Ratios:  {label}/PyArrow-Parquet = "
                  f"{ratio_dl:.2f}x (data loading), {ratio_te:.2f}x (training)")


# ── file_size ─────────────────────────────────────────────────────────────────

def print_file_size(size_results: dict) -> None:
    """Print a compact table comparing on-disk size for each format × scale."""
    _header("file_size  —  On-disk storage per format")

    fmt_mb = lambda b: f"{b / 1024 / 1024:>9.2f} MiB"
    fmt_ratio = lambda a, b: f"{a/b:.2f}x" if b else "N/A"

    header = f"  {'Scale':>8}  {'Rows':>9}  {'TsFile':>11}  {'Parquet':>11}  {'Arrow IPC':>11}  {'TS/PQ':>7}  {'IPC/PQ':>7}  {'bytes/cell TsFile':>17}  {'bytes/cell PQ':>13}  {'bytes/cell IPC':>14}"
    print(header)
    print("  " + "─" * (len(header) - 2))

    for scale, d in sorted(size_results.items()):
        n_rows  = d["num_rows"]
        n_cells = d["num_cells"]
        ts_b  = d["tsfile_bytes"]
        pq_b  = d["parquet_bytes"]
        ipc_b = d["arrow_ipc_bytes"]
        print(
            f"  {scale:>8}  {n_rows:>9,}  "
            f"{fmt_mb(ts_b)}  {fmt_mb(pq_b)}  {fmt_mb(ipc_b)}  "
            f"{fmt_ratio(ts_b, pq_b):>7}  {fmt_ratio(ipc_b, pq_b):>7}  "
            f"{ts_b/n_cells:>17.2f}  {pq_b/n_cells:>13.2f}  {ipc_b/n_cells:>14.2f}"
        )
