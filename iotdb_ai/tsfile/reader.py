"""
High-performance TsFile Reader

Optimized for time series data reading using the official tsfile package.
Install: pip install tsfile
"""

import os
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd


class TsFileReader:
    """
    TsFile Reader

    Wrapper around the official tsfile package for reading TsFile data.
    Supports TAG columns: a time series is uniquely identified by
    Table + Tag values + Field column, producing series paths like
    "weather.beijing.humidity".
    """

    def __init__(self, file_path: str, show_progress: bool = True):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"TsFile not found: {file_path}")

        self.file_path = file_path
        self.show_progress = show_progress

        try:
            from tsfile import TsFileReader as OfficialReader
            self._reader = OfficialReader(file_path)
        except ImportError:
            raise ImportError(
                "The 'tsfile' package is required to read TsFile files. "
                "Please install it: pip install tsfile"
            )
        except Exception as e:
            raise ValueError(f"Failed to open TsFile: {e}")

        self.series_paths: List[str] = []
        self.series_info: Dict[str, dict] = {}
        self._timestamps_cache: Dict[str, np.ndarray] = {}
        self._series_data_cache: Dict[str, np.ndarray] = {}

        self._cache_metadata()

    def __del__(self):
        self.close()

    def close(self):
        if hasattr(self, '_reader'):
            try:
                self._reader.close()
            except:
                pass

    def _cache_metadata(self):
        try:
            self._cache_metadata_table_model()
        except Exception as e:
            raise ValueError(
                f"Failed to read TsFile metadata. "
                f"Please ensure the TsFile is valid and readable. Error: {e}"
            )

    def _cache_metadata_table_model(self):
        """
        Cache metadata using table model query.
        Unified logic for tables with or without TAG columns.
        """
        CATEGORY_TAG = 0
        CATEGORY_FIELD = 1

        table_schemas = self._reader.get_all_table_schemas()
        if not table_schemas:
            raise ValueError("No tables found in TsFile")

        self.series_paths = []
        table_names = list(table_schemas.keys())

        for table_name in table_names:
            table_schema = self._reader.get_table_schema(table_name)

            tag_columns = []
            field_columns = []
            for col_schema in table_schema.get_columns():
                col_name = col_schema.get_column_name()
                col_category = col_schema.get_category()
                if col_name.lower() == 'time':
                    continue
                if col_category == CATEGORY_TAG:
                    tag_columns.append(col_name)
                elif col_category == CATEGORY_FIELD:
                    field_columns.append(col_name)

            if not field_columns:
                continue

            # Query TAG columns + first FIELD column to discover groups and timestamps
            query_cols = tag_columns + [field_columns[0]]

            all_dfs = []
            with self._reader.query_table(table_name, query_cols) as result_set:
                batch_size = 65536
                # TODO: This too heavy in init phase, we must need to optmize it
                while True:
                    df = result_set.read_data_frame(max_row_num=batch_size)
                    if df.empty:
                        break
                    all_dfs.append(df)
                    if len(df) < batch_size:
                        break

            if not all_dfs:
                continue

            full_df = pd.concat(all_dfs, ignore_index=True)
            time_col = 'Time' if 'Time' in full_df.columns else 'time'

            if tag_columns:
                grouped = full_df.groupby(tag_columns, sort=False)
            else:
                # No TAG columns: single group containing all rows
                grouped = [((), full_df)]

            for group_key, group_df in grouped:
                if isinstance(group_key, str):
                    tag_values = (group_key,)
                elif not isinstance(group_key, tuple):
                    tag_values = (group_key,)
                else:
                    tag_values = group_key

                timestamps = group_df[time_col].values.astype(np.int64)
                timestamps.sort()

                if len(timestamps) == 0:
                    continue

                # Build tag part of series path
                if tag_columns:
                    tag_part = ".".join(str(v) for v in tag_values)
                else:
                    tag_part = ""

                tag_values_dict = dict(zip(tag_columns, tag_values)) if tag_columns else {}

                for field_col in field_columns:
                    if tag_part:
                        series_path = f"{table_name}.{tag_part}.{field_col}"
                    else:
                        series_path = f"{table_name}.{field_col}"

                    self.series_paths.append(series_path)

                    # Fields in the same tag group share the same timestamp array
                    self._timestamps_cache[series_path] = timestamps

                    self.series_info[series_path] = {
                        'length': len(timestamps),
                        'min_time': int(timestamps[0]),
                        'max_time': int(timestamps[-1]),
                        'table_name': table_name,
                        'column_name': field_col,
                        'tag_columns': tag_columns,
                        'tag_values': tag_values_dict,
                    }

        if not self.series_paths:
            raise ValueError("No valid numeric series found in TsFile")

    def get_all_series(self) -> List[str]:
        return self.series_paths.copy()

    def get_series_length(self, series_path: str) -> int:
        if series_path not in self.series_info:
            raise ValueError(f"Series not found: {series_path}")
        return self.series_info[series_path]['length']

    def read_series(self, series_path: str) -> List[float]:
        if series_path not in self.series_info:
            raise ValueError(f"Series not found: {series_path}")
        if series_path in self._series_data_cache:
            return self._series_data_cache[series_path].tolist()
        length = self.series_info[series_path]['length']
        return self.read_series_range(series_path, 0, length)

    def read_series_range(self, series_path: str, start: int, end: int) -> List[float]:
        """
        Read specified range of time series by row index.

        Args:
            series_path: Time series path
            start: Start index (inclusive)
            end: End index (exclusive)

        Returns:
            List of data points
        """
        if series_path not in self.series_info:
            raise ValueError(f"Series not found: {series_path}")

        if series_path in self._series_data_cache:
            return self._series_data_cache[series_path][start:end].tolist()

        info = self.series_info[series_path]
        timestamps = self._timestamps_cache[series_path]

        start_time = int(timestamps[start])
        end_time = int(timestamps[end - 1])

        tag_values = info['tag_values']
        tag_columns = info['tag_columns']

        # Build query columns: TAG columns (for filtering) + data column
        if tag_columns:
            query_cols = tag_columns + [info['column_name']]
        else:
            query_cols = [info['column_name']]

        with self._reader.query_table(
            info['table_name'], query_cols,
            start_time=start_time, end_time=end_time
        ) as result_set:
            data_list = []
            batch_size = 65536
            while True:
                df = result_set.read_data_frame(max_row_num=batch_size)
                if df.empty:
                    break

                if tag_values:
                    mask = pd.Series(True, index=df.index)
                    for tag_col, tag_val in tag_values.items():
                        mask = mask & (df[tag_col] == tag_val)
                    df = df[mask]

                if not df.empty:
                    data_list.append(df[info['column_name']].astype(float).values)

                if len(df) < batch_size:
                    break

            if data_list:
                return np.concatenate(data_list).tolist()
            return []

    def read_series_by_time_range(
        self, series_path: str, start_time: int, end_time: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read data by time range directly (for loc-style queries).

        Returns:
            Tuple of (timestamps_array, values_array)
        """
        if series_path not in self.series_info:
            raise ValueError(f"Series not found: {series_path}")

        info = self.series_info[series_path]
        tag_values = info['tag_values']
        tag_columns = info['tag_columns']

        if tag_columns:
            query_cols = tag_columns + [info['column_name']]
        else:
            query_cols = [info['column_name']]

        with self._reader.query_table(
            info['table_name'], query_cols,
            start_time=start_time, end_time=end_time
        ) as result_set:
            ts_list = []
            val_list = []
            batch_size = 65536
            while True:
                df = result_set.read_data_frame(max_row_num=batch_size)
                if df.empty:
                    break

                time_col = 'Time' if 'Time' in df.columns else 'time'

                if tag_values:
                    mask = pd.Series(True, index=df.index)
                    for tag_col, tag_val in tag_values.items():
                        mask = mask & (df[tag_col] == tag_val)
                    df = df[mask]

                if not df.empty:
                    ts_list.append(df[time_col].values.astype(np.int64))
                    val_list.append(df[info['column_name']].astype(float).values)

                if len(df) < batch_size:
                    break

            if ts_list:
                return np.concatenate(ts_list), np.concatenate(val_list)
            return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    # only used in TsFileDataset now [2026.2]
    def cache_series_data(self, series_path: str):
        if series_path not in self.series_info:
            raise ValueError(f"Series not found: {series_path}")
        if series_path not in self._series_data_cache:
            data = self.read_series(series_path)
            self._series_data_cache[series_path] = np.array(data, dtype=np.float32)

    def is_series_cached(self, series_path: str) -> bool:
        return series_path in self._series_data_cache
