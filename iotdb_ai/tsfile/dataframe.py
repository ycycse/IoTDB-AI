"""
TsFileDataFrame - Lazy-loaded unified view over multiple TsFile files.

Provides array-like and DataFrame-like access to time series data
stored in TsFile format. Supports:
1. Pre-training: random index access with array-like slicing
2. Post-training: time-aligned multi-series queries via .loc
"""

import os
from typing import List, Dict, Union, Optional, Tuple
from datetime import datetime
import numpy as np


def _format_timestamp(ts_ms: int) -> str:
    """Convert millisecond timestamp to human-readable string."""
    try:
        return datetime.fromtimestamp(ts_ms / 1000).strftime('%Y-%m-%d %H:%M:%S')
    except (OSError, ValueError):
        return str(ts_ms)


class Timeseries:
    """
    Single time series abstraction.

    Supports row-based slicing (converting to time-range queries internally),
    stats access, and length queries.

    When a series spans multiple files, data is merged transparently.
    """

    def __init__(self, name: str, readers_and_infos: list, merged_timestamps: np.ndarray):
        """
        Args:
            name: Full series path (e.g., "weather.Beijing.humidity")
            readers_and_infos: List of (reader, series_info) tuples for this series
            merged_timestamps: Sorted, deduplicated timestamp array across all files
        """
        self._name = name
        self._readers_and_infos = readers_and_infos
        self._timestamps = merged_timestamps

    @property
    def name(self) -> str:
        return self._name

    @property
    def stats(self) -> dict:
        count = len(self._timestamps)
        if count == 0:
            return {'start_time': None, 'end_time': None, 'count': 0}
        return {
            'start_time': int(self._timestamps[0]),
            'end_time': int(self._timestamps[-1]),
            'count': count,
        }

    def __len__(self) -> int:
        return len(self._timestamps)

    def __getitem__(self, key):
        """
        Row-based access.
        - series[20] -> single float value
        - series[20:100] -> np.ndarray of values
        """
        length = len(self._timestamps)

        if isinstance(key, int):
            if key < 0:
                key = length + key
            if key < 0 or key >= length:
                raise IndexError(f"Index {key} out of range [0, {length})")
            ts = int(self._timestamps[key])
            _, vals = self._query_time_range(ts, ts)
            return float(vals[0]) if len(vals) > 0 else None

        elif isinstance(key, slice):
            start, stop, step = key.indices(length)
            if start >= stop:
                return np.array([], dtype=np.float64)
            start_ts = int(self._timestamps[start])
            end_ts = int(self._timestamps[stop - 1])
            _, vals = self._query_time_range(start_ts, end_ts)
            if step != 1:
                vals = vals[::step]
            return vals

        else:
            raise TypeError(f"Unsupported key type: {type(key)}")

    def _query_time_range(self, start_time: int, end_time: int) -> Tuple[np.ndarray, np.ndarray]:
        """Query all readers for this series in the given time range, merge results."""
        all_ts = []
        all_vals = []
        for reader, info in self._readers_and_infos:
            # Skip reader if its data doesn't overlap
            if info['max_time'] < start_time or info['min_time'] > end_time:
                continue
            ts_arr, val_arr = reader.read_series_by_time_range(
                self._name, start_time, end_time
            )
            if len(ts_arr) > 0:
                all_ts.append(ts_arr)
                all_vals.append(val_arr)

        if not all_ts:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

        if len(all_ts) == 1:
            return all_ts[0], all_vals[0]

        # Merge from multiple readers, sort by timestamp, deduplicate
        merged_ts = np.concatenate(all_ts)
        merged_vals = np.concatenate(all_vals)
        sort_idx = np.argsort(merged_ts, kind='mergesort')
        merged_ts = merged_ts[sort_idx]
        merged_vals = merged_vals[sort_idx]

        # Deduplicate by timestamp (keep first occurrence)
        _, unique_idx = np.unique(merged_ts, return_index=True)
        return merged_ts[unique_idx], merged_vals[unique_idx]

    def __repr__(self):
        stats = self.stats
        if stats['count'] == 0:
            return f"Timeseries('{self._name}', count=0)"
        return (
            f"Timeseries('{self._name}', count={stats['count']}, "
            f"start={_format_timestamp(stats['start_time'])}, "
            f"end={_format_timestamp(stats['end_time'])})"
        )


class _LocIndexer:
    """
    Implements .loc[start_time:end_time, series_list] for time-aligned queries.

    Returns np.ndarray of shape (num_timestamps, num_series).
    Missing values are filled with NaN.
    """

    def __init__(self, dataframe: 'TsFileDataFrame'):
        self._df = dataframe

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(
                "loc requires exactly 2 arguments: "
                "tsdf.loc[start_time:end_time, series_list]"
            )

        time_slice, series_spec = key

        # Parse time range
        if isinstance(time_slice, slice):
            start_time = time_slice.start
            end_time = time_slice.stop
            if start_time is None:
                start_time = np.iinfo(np.int64).min
            if end_time is None:
                end_time = np.iinfo(np.int64).max
        elif isinstance(time_slice, (int, np.integer)):
            start_time = end_time = int(time_slice)
        else:
            raise TypeError(f"Time index must be slice or int, got {type(time_slice)}")

        # Parse series names
        if isinstance(series_spec, (str, int)):
            series_spec = [series_spec]

        series_names = []
        for s in series_spec:
            if isinstance(s, (int, np.integer)):
                idx = int(s)
                if idx < 0 or idx >= len(self._df._series_list):
                    raise IndexError(f"Series index {idx} out of range")
                series_names.append(self._df._series_list[idx])
            elif isinstance(s, str):
                if s not in self._df._series_map:
                    raise KeyError(f"Series not found: {s}")
                series_names.append(s)
            else:
                raise TypeError(f"Series specifier must be int or str, got {type(s)}")

        # Query each series
        all_timestamps = set()
        series_data = {}

        for name in series_names:
            ts_obj = self._df._get_timeseries(name)
            ts_arr, val_arr = ts_obj._query_time_range(start_time, end_time)
            series_data[name] = (ts_arr, val_arr)
            all_timestamps.update(ts_arr.tolist())

        if not all_timestamps:
            return np.array([]).reshape(0, len(series_names))

        sorted_timestamps = np.array(sorted(all_timestamps), dtype=np.int64)
        ts_index = {int(t): i for i, t in enumerate(sorted_timestamps)}

        result = np.full((len(sorted_timestamps), len(series_names)), np.nan)

        for col_idx, name in enumerate(series_names):
            ts_arr, val_arr = series_data[name]
            for t, v in zip(ts_arr, val_arr):
                result[ts_index[int(t)], col_idx] = v

        return result


class TsFileDataFrame:
    """
    Lazy-loaded unified view over multiple TsFile files.

    Each dimension is a time series identified by Table + Tags + Field.
    Supports cross-file merging of same-named series.
    """

    def __init__(self, paths: Union[str, List[str]], show_progress: bool = True):
        if isinstance(paths, str):
            paths = [paths]

        self._paths = []
        for p in paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"TsFile not found: {p}")
            self._paths.append(os.path.abspath(p))

        self._show_progress = show_progress
        self._readers = {}
        self._series_list: List[str] = []
        self._series_map: Dict[str, list] = {}  # series_path -> [(reader, info), ...]
        self._merged_timestamps: Dict[str, np.ndarray] = {}
        self._merged_info: Dict[str, dict] = {}
        self._name_to_index: Dict[str, int] = {}

        self._load_metadata()

    def _load_metadata(self):
        from iotdb_ai.tsfile.reader import TsFileReader

        if len(self._paths) >= 2:
            self._load_metadata_parallel(TsFileReader)
        else:
            self._load_metadata_serial(TsFileReader)

        # Build ordered series list and merged metadata
        seen = set()
        for file_path in self._paths:
            reader = self._readers[file_path]
            for series_path in reader.series_paths:
                if series_path not in seen:
                    seen.add(series_path)
                    self._series_list.append(series_path)
                    self._name_to_index[series_path] = len(self._series_list) - 1
                    self._build_merged_info(series_path)

        if not self._series_list:
            raise ValueError("No valid time series found in the provided TsFile files")

    def _load_metadata_serial(self, ReaderClass):
        for file_path in self._paths:
            reader = ReaderClass(file_path, show_progress=self._show_progress)
            self._register_reader(file_path, reader)

    def _load_metadata_parallel(self, ReaderClass):
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _open_file(file_path):
            return file_path, ReaderClass(file_path, show_progress=False)

        num_workers = min(len(self._paths), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(_open_file, p): p for p in self._paths}
            results = {}
            for future in as_completed(futures):
                file_path, reader = future.result()
                results[file_path] = reader

        # Register in original path order to keep series ordering deterministic
        for file_path in self._paths:
            self._register_reader(file_path, results[file_path])

    def _register_reader(self, file_path: str, reader):
        self._readers[file_path] = reader
        for series_path in reader.series_paths:
            if series_path not in self._series_map:
                self._series_map[series_path] = []
            self._series_map[series_path].append(
                (reader, reader.series_info[series_path])
            )

    def _build_merged_info(self, series_path: str):
        """Merge timestamps and metadata from all readers for a given series."""
        entries = self._series_map[series_path]

        if len(entries) == 1:
            reader, info = entries[0]
            self._merged_timestamps[series_path] = reader._timestamps_cache[series_path]
            self._merged_info[series_path] = {
                'min_time': info['min_time'],
                'max_time': info['max_time'],
                'count': info['length'],
            }
        else:
            all_ts = []
            for reader, info in entries:
                all_ts.append(reader._timestamps_cache[series_path])
            merged = np.unique(np.concatenate(all_ts))
            merged.sort()
            self._merged_timestamps[series_path] = merged
            self._merged_info[series_path] = {
                'min_time': int(merged[0]),
                'max_time': int(merged[-1]),
                'count': len(merged),
            }

    def __len__(self) -> int:
        return len(self._series_list)

    @property
    def timeseries(self) -> List[dict]:
        result = []
        for name in self._series_list:
            info = self._merged_info[name]
            result.append({
                'ts_name': name,
                'start_time': _format_timestamp(info['min_time']),
                'end_time': _format_timestamp(info['max_time']),
                'count': info['count'],
            })
        return result

    def list_timeseries(self, path_prefix: str = "") -> List[str]:
        if not path_prefix:
            return list(self._series_list)
        prefix = path_prefix if path_prefix.endswith('.') else path_prefix + '.'
        return [name for name in self._series_list
                if name.startswith(prefix) or name == path_prefix]

    def _get_timeseries(self, name: str) -> Timeseries:
        """Internal helper to create a Timeseries object."""
        return Timeseries(name, self._series_map[name], self._merged_timestamps[name])

    def __getitem__(self, key):
        """
        Access time series by index, name, or slice.
        - tsdf[0] -> Timeseries
        - tsdf['weather.Beijing.humidity'] -> Timeseries
        - tsdf[1:3] -> formatted string of subset
        """
        if isinstance(key, (int, np.integer)):
            key = int(key)
            if key < 0:
                key = len(self._series_list) + key
            if key < 0 or key >= len(self._series_list):
                raise IndexError(f"Index {key} out of range [0, {len(self._series_list)})")
            name = self._series_list[key]
            return self._get_timeseries(name)

        elif isinstance(key, str):
            if key not in self._series_map:
                raise KeyError(f"Series not found: {key}")
            return self._get_timeseries(key)

        elif isinstance(key, slice):
            indices = range(*key.indices(len(self._series_list)))
            return self._format_table(indices)

        else:
            raise TypeError(f"Unsupported key type: {type(key)}")

    @property
    def loc(self):
        return _LocIndexer(self)

    def _format_table(self, indices=None, max_rows=20) -> str:
        if indices is None:
            indices = range(len(self._series_list))

        indices = list(indices)
        total = len(indices)

        if total > max_rows:
            show_indices = list(indices[:max_rows // 2]) + list(indices[-max_rows // 2:])
            truncated = True
        else:
            show_indices = indices
            truncated = False

        rows = []
        for idx in show_indices:
            name = self._series_list[idx]
            info = self._merged_info[name]
            rows.append({
                'index': idx,
                'ts_name': name,
                'start_time': _format_timestamp(info['min_time']),
                'end_time': _format_timestamp(info['max_time']),
                'count': info['count'],
            })

        if not rows:
            return "Empty TsFileDataFrame"

        headers = ['', 'ts_name', 'start_time', 'end_time', 'count']
        col_widths = [len(h) for h in headers]
        for r in rows:
            col_widths[0] = max(col_widths[0], len(str(r['index'])))
            col_widths[1] = max(col_widths[1], len(r['ts_name']))
            col_widths[2] = max(col_widths[2], len(r['start_time']))
            col_widths[3] = max(col_widths[3], len(r['end_time']))
            col_widths[4] = max(col_widths[4], len(str(r['count'])))

        header_line = "  ".join(h.rjust(w) for h, w in zip(headers, col_widths))
        lines = [header_line]

        half = len(rows) // 2 if truncated else len(rows)
        for i, r in enumerate(rows):
            if truncated and i == half:
                lines.append("...")
            line = "  ".join([
                str(r['index']).rjust(col_widths[0]),
                r['ts_name'].rjust(col_widths[1]),
                r['start_time'].rjust(col_widths[2]),
                r['end_time'].rjust(col_widths[3]),
                str(r['count']).rjust(col_widths[4]),
            ])
            lines.append(line)

        return "\n".join(lines)

    def __repr__(self):
        total = len(self._series_list)
        header = f"TsFileDataFrame({total} time series, {len(self._paths)} files)\n"
        return header + self._format_table()

    def __str__(self):
        return self.__repr__()

    def close(self):
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()

    def __del__(self):
        try:
            self.close()
        except:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
