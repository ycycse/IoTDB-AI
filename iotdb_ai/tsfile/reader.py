"""
High-performance TsFile Reader

Optimized for time series data reading using the official tsfile package.
Install: pip install tsfile
"""

import os
from typing import List, Dict, Optional
import numpy as np


class TsFileReader:
    """
    TsFile Reader
    
    Wrapper around the official tsfile package for reading TsFile data.
    Provides a simplified interface for PyTorch Dataset integration.
    """
    
    def __init__(self, file_path: str, show_progress: bool = True):
        """
        Initialize TsFile reader

        Args:
            file_path: TsFile file path
            show_progress: Whether to show progress bar when loading metadata
        """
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

        # Cache metadata
        self._cache_metadata()
    
    def __del__(self):
        """Destructor to ensure file is closed"""
        self.close()
    
    def close(self):
        """Close the file"""
        if hasattr(self, '_reader'):
            try:
                self._reader.close()
            except:
                pass
    
    def _cache_metadata(self):
        """
        Cache metadata for fast access

        Scans the TsFile to build:
        - series_paths: List of all time series paths
        - series_info: Mapping from path to metadata (length, min_time, max_time, table_name, column_name)
        - _timestamps_cache: Mapping from series_path to timestamp array (for index-to-time conversion)
        """
        self.series_paths = []
        self.series_info = {}
        self._timestamps_cache = {}  # series_path -> np.array of timestamps
        self._series_data_cache = {}  # Optional cache for preloaded data

        try:
            # Try table model first (primary approach)
            self._cache_metadata_table_model()
        except Exception as e:
            print(f"Warning: Failed to read as table model: {e}")
            raise ValueError(
                f"Failed to read TsFile metadata. "
                f"Please ensure the TsFile is valid and readable. Error: {e}"
            )
    
    def _cache_metadata_table_model(self):
        """
        Cache metadata using table model query
        Based on official tsfile API: https://tsfile.apache.org/
        """
        # Column category constants
        CATEGORY_TAG = 0
        CATEGORY_FIELD = 1

        # Get all table schemas
        table_schemas = self._reader.get_all_table_schemas()

        if not table_schemas:
            raise ValueError("No tables found in TsFile")

        self.series_paths = []
        table_names = list(table_schemas.keys())

        # Progress bar setup
        if self.show_progress:
            try:
                from tqdm import tqdm
                table_iter = tqdm(table_names, desc="Loading tables", unit="table")
            except ImportError:
                table_iter = table_names
                print(f"Loading {len(table_names)} tables...")
        else:
            table_iter = table_names

        for table_name in table_iter:
            # Get table schema to extract column information
            table_schema = self._reader.get_table_schema(table_name)

            # Get only FIELD columns (category=1), skip TAG columns (category=0)
            field_columns = []
            column_schemas = table_schema.get_columns()

            for col_schema in column_schemas:
                col_name = col_schema.get_column_name()
                col_category = col_schema.get_category()

                if col_name.lower() != 'time' and col_category == CATEGORY_FIELD:
                    field_columns.append(col_name)

            if not field_columns:
                continue

            # Query the first FIELD column to get timestamps
            with self._reader.query_table(table_name, [field_columns[0]]) as result_set:
                timestamps_list = []
                batch_size = 65536
                rows_read = 0

                # Inner progress bar for large tables
                if self.show_progress:
                    try:
                        from tqdm import tqdm
                        pbar = tqdm(desc=f"  Reading {table_name}", unit=" rows", leave=False)
                    except ImportError:
                        pbar = None
                else:
                    pbar = None

                while True:
                    df = result_set.read_data_frame(max_row_num=batch_size)
                    if df.empty:
                        break
                    time_col = 'Time' if 'Time' in df.columns else 'time'
                    timestamps_list.append(df[time_col].values)
                    rows_read += len(df)

                    if pbar is not None:
                        pbar.update(len(df))

                    # If returned rows < requested, we've reached the end
                    if len(df) < batch_size:
                        break

                if pbar is not None:
                    pbar.close()

                timestamps = np.concatenate(timestamps_list) if timestamps_list else np.array([])

            if len(timestamps) == 0:
                continue

            # Build metadata for each FIELD column
            for col in field_columns:
                series_path = f"{table_name}.{col}"
                self.series_paths.append(series_path)

                # Cache timestamps (shared reference for columns in same table)
                self._timestamps_cache[series_path] = np.array(timestamps, dtype=np.int64)

                # Build series info with metadata only
                self.series_info[series_path] = {
                    'length': len(timestamps),
                    'min_time': int(timestamps[0]),
                    'max_time': int(timestamps[-1]),
                    'table_name': table_name,
                    'column_name': col
                }

        if not self.series_paths:
            raise ValueError("No valid numeric series found in TsFile")
    
    def get_all_series(self) -> List[str]:
        """
        Get all time series paths
        
        Returns:
            List of time series paths
        """
        return self.series_paths.copy()
    
    def get_series_length(self, series_path: str) -> int:
        """
        Get the number of data points in a time series
        
        Args:
            series_path: Time series path
        
        Returns:
            Number of data points
        """
        if series_path not in self.series_info:
            raise ValueError(f"Series not found: {series_path}")
        
        return self.series_info[series_path]['length']
    
    def read_series(self, series_path: str) -> List[float]:
        """
        Read complete time series data

        Args:
            series_path: Time series path

        Returns:
            List of data points
        """
        if series_path not in self.series_info:
            raise ValueError(f"Series not found: {series_path}")

        # Return cached data if available
        if series_path in self._series_data_cache:
            return self._series_data_cache[series_path].tolist()

        # Lazy loading: read full series using read_series_range
        length = self.series_info[series_path]['length']
        return self.read_series_range(series_path, 0, length)
    
    def read_series_range(
        self,
        series_path: str,
        start: int,
        end: int
    ) -> List[float]:
        """
        Read specified range of time series

        Args:
            series_path: Time series path
            start: Start index (inclusive)
            end: End index (exclusive)

        Returns:
            List of data points
        """
        if series_path not in self.series_info:
            raise ValueError(f"Series not found: {series_path}")

        # If data is cached, return from cache
        if series_path in self._series_data_cache:
            return self._series_data_cache[series_path][start:end].tolist()

        # Lazy loading: query data by time range
        info = self.series_info[series_path]
        timestamps = self._timestamps_cache[series_path]

        # Get time range from indices
        start_time = int(timestamps[start])
        end_time = int(timestamps[end - 1])

        # Query data using time range
        with self._reader.query_table(
            info['table_name'],
            [info['column_name']],
            start_time=start_time,
            end_time=end_time
        ) as result_set:
            data_list = []
            batch_size = 65536
            while True:
                df = result_set.read_data_frame(max_row_num=batch_size)
                if df.empty:
                    break
                data_list.append(df[info['column_name']].astype(float).values)
                # If returned rows < requested, we've reached the end
                if len(df) < batch_size:
                    break

            if data_list:
                return np.concatenate(data_list).tolist()
            return []

    def cache_series_data(self, series_path: str):
        """
        Explicitly cache data for a series (for preload mode)

        Args:
            series_path: Time series path to cache

        This method loads the entire series into memory for faster subsequent access.
        Use this when you want to preload specific series for repeated access.
        """
        if series_path not in self.series_info:
            raise ValueError(f"Series not found: {series_path}")

        if series_path not in self._series_data_cache:
            data = self.read_series(series_path)
            self._series_data_cache[series_path] = np.array(data, dtype=np.float32)

    def is_series_cached(self, series_path: str) -> bool:
        """
        Check if a series data is cached in memory

        Args:
            series_path: Time series path

        Returns:
            True if data is cached, False otherwise
        """
        return series_path in self._series_data_cache
    

