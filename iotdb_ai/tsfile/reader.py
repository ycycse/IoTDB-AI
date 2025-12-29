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
    
    def __init__(self, file_path: str):
        """
        Initialize TsFile reader
        
        Args:
            file_path: TsFile file path
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"TsFile not found: {file_path}")
        
        self.file_path = file_path
        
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
        - series_info: Mapping from path to data length and other info
        """
        self.series_paths = []
        self.series_info = {}
        self._series_data_cache = {}
        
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
        # Get all table schemas
        table_schemas = self._reader.get_all_table_schemas()
        
        if not table_schemas:
            raise ValueError("No tables found in TsFile")
        
        self.series_paths = []
        temp_data = {}
        
        for table_name in table_schemas.keys():
            # Get table schema to extract column information
            table_schema = self._reader.get_table_schema(table_name)
            
            # Get all column names from schema
            all_columns = []
            column_schemas = table_schema.get_columns()
            
            for col_schema in column_schemas:
                col_name = col_schema.get_column_name()
                # Skip time column and only include FIELD columns (not TAG)
                if col_name.lower() != 'time':
                    all_columns.append(col_name)
            
            if not all_columns:
                continue
            
            # Query table data with all field columns
            # API: query_table(table_name, column_names)
            with self._reader.query_table(table_name, all_columns) as result_set:
                # Use read_data_frame() for efficient data reading
                # This is the recommended approach from tsfile documentation
                df = result_set.read_data_frame()
                
                # Process each column
                for col in df.columns:
                    if col.lower() == 'time':
                        continue
                    
                    series_path = f"{table_name}.{col}"
                    self.series_paths.append(series_path)
                    
                    # Convert to numpy array and store
                    try:
                        data_array = df[col].astype(float).values
                        temp_data[series_path] = data_array.tolist()
                    except (TypeError, ValueError) as e:
                        # Skip non-numeric columns
                        print(f"Warning: Skipping non-numeric column {col}: {e}")
                        continue
        
        if not self.series_paths:
            raise ValueError("No valid numeric series found in TsFile")
        
        # Build series info
        for path in self.series_paths:
            data_list = temp_data.get(path, [])
            self.series_info[path] = {
                'length': len(data_list),
                'cached': True
            }
            self._series_data_cache[path] = np.array(data_list, dtype=np.float32)
    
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
        
        # Should not reach here if metadata was cached properly
        raise ValueError(f"Data not cached for series: {series_path}")
    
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
        # For performance, read full series then slice
        # In practice, this could be optimized to read only the specified range
        full_data = self.read_series(series_path)
        return full_data[start:end]
    

