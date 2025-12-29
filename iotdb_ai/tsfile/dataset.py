"""
High-performance TsFile Dataset for PyTorch
"""

import os
from typing import List, Tuple, Union, Optional
import numpy as np
import torch
from torch.utils.data import Dataset


class TsFileDataset(Dataset):
    """
    Supports sliding window for time series AI tasks with optimized index structure
    for efficient data access.
    
    Args:
        tsfile_paths: TsFile file path(s), can be a single path or a list of paths
        seq_len: Input sequence length (lookback window)
        pred_len: Prediction sequence length (forecast horizon)
        window_stride: Sliding window stride, default is 1
        preload: Whether to preload all data into memory, default is False
    
    Returns:
        Returns (input_sequence, target_sequence) tuple
        - input_sequence: shape (seq_len,)
        - target_sequence: shape (pred_len,)
    
    Example:
        >>> from iotdb_ai import TsFileDataset
        >>> dataset = TsFileDataset(
        ...     tsfile_paths="data.tsfile",
        ...     seq_len=96,
        ...     pred_len=24,
        ...     window_stride=1
        ... )
        >>> input_seq, target_seq = dataset[0]
    """
    
    def __init__(
        self,
        tsfile_paths: Union[str, List[str]],
        seq_len: int,
        pred_len: int,
        window_stride: int = 1,
        preload: bool = False,
    ):
        super().__init__()
        
        # Parameter validation
        if seq_len <= 0 or pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        if window_stride <= 0:
            raise ValueError("window_stride must be positive")
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.window_stride = window_stride
        self.preload = preload
        
        # Process file paths
        if isinstance(tsfile_paths, str):
            tsfile_paths = [tsfile_paths]
        
        self.tsfile_paths = []
        for path in tsfile_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"TsFile not found: {path}")
            self.tsfile_paths.append(os.path.abspath(path))
        
        # Build index
        self._build_index()
        
        # Optional preloading
        if self.preload:
            self._preload_data()
    
    def _build_index(self):
        """
        Build efficient index structure
        
        Index structure:
        - series_index: List where each element is a dict containing:
          {
              'file_path': str,        # TsFile file path
              'series_path': str,      # Time series path
              'data_length': int,      # Number of data points
              'window_count': int,     # Number of windows for this series
              'window_start': int,     # Window start index (global)
              'window_end': int,       # Window end index (global)
              'data': Optional[np.ndarray]  # Preloaded data (if enabled)
          }
        """
        from iotdb_ai.tsfile.reader import TsFileReader
        
        self.series_index = []
        total_windows = 0
        
        for file_path in self.tsfile_paths:
            # Read file metadata
            reader = TsFileReader(file_path)
            series_list = reader.get_all_series()
            
            for series_path in series_list:
                # Get series length
                data_length = reader.get_series_length(series_path)
                        
                # Calculate available window count
                required_length = self.seq_len + self.pred_len
                if data_length < required_length:
                    continue
                
                window_count = (data_length - required_length) // self.window_stride + 1
                
                if window_count > 0:
                    series_info = {
                        'file_path': file_path,
                        'series_path': series_path,
                        'data_length': data_length,
                        'window_count': window_count,
                        'window_start': total_windows,
                        'window_end': total_windows + window_count,
                        'data': None,
                        'reader': reader  # Keep reader reference
                    }
                    self.series_index.append(series_info)
                    total_windows += window_count
        
        self.total_windows = total_windows
        
        if self.total_windows == 0:
            raise ValueError("No valid time series found in the provided TsFiles")
    
    def _preload_data(self):
        """Preload all data into memory"""
        print(f"Preloading {len(self.series_index)} time series into memory...")
        
        for series_info in self.series_index:
            reader = series_info['reader']
            series_path = series_info['series_path']
            
            # Read complete series
            data = reader.read_series(series_path)
            series_info['data'] = np.array(data, dtype=np.float32)
        
        print(f"Preloading complete. Total windows: {self.total_windows}")
    
    def _locate_series(self, index: int) -> Tuple[dict, int]:
        """
        Locate the specific series and local window index based on global index
        
        Uses binary search to achieve O(log n) lookup complexity
        """
        left, right = 0, len(self.series_index) - 1
        
        while left <= right:
            mid = (left + right) // 2
            series_info = self.series_index[mid]
            
            if index < series_info['window_start']:
                right = mid - 1
            elif index >= series_info['window_end']:
                left = mid + 1
            else:
                # Found the corresponding series
                local_window_idx = index - series_info['window_start']
                return series_info, local_window_idx
        
        raise IndexError(f"Index {index} out of range")
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get data sample at specified index
        
        Args:
            index: Global window index
        
        Returns:
            (input_sequence, target_sequence) tuple
        """
        if index < 0 or index >= self.total_windows:
            raise IndexError(f"Index {index} out of range [0, {self.total_windows})")
        
        # Locate series and local index
        series_info, local_window_idx = self._locate_series(index)
        
        # Calculate data start position
        data_start = local_window_idx * self.window_stride
        data_end = data_start + self.seq_len + self.pred_len
        
        # Get data
        if series_info['data'] is not None:
            # Get from preloaded data
            data_window = series_info['data'][data_start:data_end]
        else:
            # Read from file
            reader = series_info['reader']
            data_window = reader.read_series_range(
                series_info['series_path'],
                start=data_start,
                end=data_end
            )
            data_window = np.array(data_window, dtype=np.float32)
        
        # Split into input and target sequences
        input_seq = torch.from_numpy(data_window[:self.seq_len])
        target_seq = torch.from_numpy(data_window[self.seq_len:])
        
        return input_seq, target_seq
    
    def __len__(self) -> int:
        """Return total number of samples in the dataset"""
        return self.total_windows
    
    def get_series_count(self) -> int:
        """Return the number of time series"""
        return len(self.series_index)
    
    def get_info(self) -> dict:
        """Return detailed information about the dataset"""
        return {
            'total_windows': self.total_windows,
            'series_count': len(self.series_index),
            'seq_len': self.seq_len,
            'pred_len': self.pred_len,
            'window_stride': self.window_stride,
            'preload': self.preload,
            'files': self.tsfile_paths,
        }

