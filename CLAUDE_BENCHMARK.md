# IoTDB-AI 测试数据生成与性能对比指南

## 概述

本文档指导如何：
1. 使用项目脚本生成 TsFile 格式的测试数据
2. 生成等价的 Parquet / Arrow 格式数据
3. 设计和执行 TsFile + IoTDB-AI vs Parquet/Arrow 的读取性能对比

---

## 第一部分：TsFile 测试数据生成

### 依赖

```bash
pip install tsfile>=2.0.0 numpy pandas
```

### 基础测试数据 (`tests/generate_test_data.py`)

生成 3 个 TsFile 文件，用于功能测试：

| 文件 | 表名 | TAG | FIELD | 数据规模 |
|------|------|-----|-------|---------|
| `weather.tsfile` | weather | location (Beijing/Shanghai) | humidity, temperature | Beijing: 288pts@5min + Shanghai: 142pts@10min |
| `sensor.tsfile` | sensor | device_id (s1/s2) | pressure, battery_level | s1: 3600pts@1s + s2: 1800pts@2s |
| `weather_extra.tsfile` | weather | location (Beijing) | humidity, temperature | Beijing: 288pts@5min (次日，用于跨文件合并测试) |

**运行**:
```bash
python tests/generate_test_data.py
# 输出到 tests/data/
```

**关键参数**:
- `BASE_TS = 1769443200000` (2026-01-28 00:00:00 UTC+8)
- 随机种子固定 (`np.random.seed(42/123/999)`)，保证可复现

### 大规模测试数据 (`tests/generate_large_test_data.py`)

生成 5 类大规模数据集，用于压力测试和性能对比：

#### 1. 大规模 IoT 数据集 (`large_iot.tsfile`)

```
表: iot, TAG: device_id, FIELD: (temp, humidity, pressure, voltage, current)
100 设备 × 5 字段 = 500 series, 每 series 10000 点
总行数: 1,000,000 (100 devices × 10K points)
采样间隔: 1 秒/设备
设备间时间偏移: device_idx × 100ms
随机种子: 2026
```

#### 2. 时间分片天气数据 (`weather_shard_00.tsfile` ~ `weather_shard_09.tsfile`)

```
表: weather, TAG: location (Beijing/Shanghai/Guangzhou), FIELD: (humidity, temperature)
10 个分片文件，每个覆盖 1 天
每天每城市 288 点 (5 分钟间隔)
每分片: 3 城市 × 288 = 864 行
合并后: 6 series, 每 series 2880 点
随机种子: 7777
```

#### 3. 多 TAG 设备数据 (`multi_tag.tsfile`)

```
表: equipment, TAG: (region, device_type), FIELD: (reading, status_code)
region: east/west/north (3), device_type: pump/valve (2)
6 TAG 组合 × 2 FIELD = 12 series
每 series 5000 点, 间隔 2 秒
总行数: 30,000
随机种子: 3333
```

#### 4. 无 TAG 数据 (`no_tag.tsfile`)

```
表: metrics, 无 TAG 列, FIELD: (cpu, memory, disk_io)
单组 3 series, 20000 点/series
间隔: 1 秒
随机种子: 4444
```

#### 5. 稀疏/不规则数据 (`sparse.tsfile`)

```
表: events, TAG: source (A/B), FIELD: (value, quality)
source A: 500 点, 随机间隔 1~60 秒
source B: 300 点, 随机间隔 5~120 秒, 起始偏移 30 秒
随机种子: 5555
```

**运行**:
```bash
python tests/generate_large_test_data.py
# 输出到 tests/data/
```

---

## 第二部分：生成等价的 Parquet / Arrow 数据

要做公平的性能对比，需要生成**内容完全等价**的 Parquet 和 Arrow 文件。以下是等价转换方法。

### 核心原则

TsFile 中的数据本质是带 TAG 标签的时序表。转换为 Parquet/Arrow 时有两种策略：

| 策略 | 说明 | 适用 |
|------|------|------|
| **宽表** | 每个 series 一列，共享时间戳行对齐 | 后训练对齐查询对比 |
| **长表** | 保持 (time, tag1, tag2, ..., field1, field2, ...) 格式 | 原始存储对比 |

### 方法一：通过 tsfile SDK 直接转换

```python
"""从 TsFile 读取并写为 Parquet，保持等价数据"""
import pyarrow as pa
import pyarrow.parquet as pq
from tsfile import TsFileReader, to_dataframe

def tsfile_to_parquet_long(tsfile_path, parquet_path, table_name):
    """长表格式：保持原始结构"""
    df = to_dataframe(tsfile_path, table_name=table_name)
    table = pa.Table.from_pandas(df)
    pq.write_table(table, parquet_path)
    return len(df)

def tsfile_to_arrow_long(tsfile_path, arrow_path, table_name):
    """长表格式：写为 Arrow IPC"""
    df = to_dataframe(tsfile_path, table_name=table_name)
    table = pa.Table.from_pandas(df)
    with pa.ipc.new_file(arrow_path, table.schema) as writer:
        writer.write_table(table)
    return len(df)
```

### 方法二：直接生成等价 Parquet（推荐，保证完全一致）

以下脚本复用与 TsFile 生成完全相同的数据生成逻辑，确保数据值一致：

```python
"""generate_parquet_test_data.py - 生成与 TsFile 等价的 Parquet 数据"""

import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

OUTPUT_DIR = "tests/data_parquet"
BASE_TS = 1769443200000  # 与 TsFile 一致

def generate_large_iot_parquet(output_path, num_devices=100, points_per_device=10000):
    """等价于 large_iot.tsfile"""
    np.random.seed(2026)  # 与 TsFile 生成完全相同的种子
    field_names = ['temp', 'humidity', 'pressure', 'voltage', 'current']

    all_rows = []
    for dev_idx in range(num_devices):
        device_id = f"dev_{dev_idx:04d}"
        start = BASE_TS + dev_idx * 100
        times = start + np.arange(points_per_device, dtype=np.int64) * 1000

        df_dev = pd.DataFrame({
            'time': times,
            'device_id': device_id,
            'temp': np.random.uniform(15, 35, points_per_device).round(2),
            'humidity': np.random.uniform(30, 90, points_per_device).round(2),
            'pressure': np.random.uniform(990, 1030, points_per_device).round(2),
            'voltage': np.random.uniform(3.0, 4.2, points_per_device).round(3),
            'current': np.random.uniform(0.1, 2.5, points_per_device).round(3),
        })
        all_rows.append(df_dev)

    df = pd.concat(all_rows, ignore_index=True)

    # --- 长表 Parquet (与 TsFile 结构对应) ---
    table = pa.Table.from_pandas(df)
    pq.write_table(table, output_path)
    print(f"  Created {output_path}: {len(df)} rows")

    # --- 宽表 Parquet (每个 series 一列，用于对齐查询对比) ---
    wide_path = output_path.replace('.parquet', '_wide.parquet')
    pivot_dfs = []
    for field in field_names:
        pivot = df.pivot(index='time', columns='device_id', values=field)
        pivot.columns = [f"{dev}.{field}" for dev in pivot.columns]
        pivot_dfs.append(pivot)
    wide_df = pd.concat(pivot_dfs, axis=1).reset_index()
    pq.write_table(pa.Table.from_pandas(wide_df), wide_path)
    print(f"  Created {wide_path}: {len(wide_df)} rows × {len(wide_df.columns)} cols")


def generate_weather_shards_parquet(output_dir, num_shards=10):
    """等价于 weather_shard_00~09.tsfile"""
    np.random.seed(7777)
    locations = ['Beijing', 'Shanghai', 'Guangzhou']
    points_per_day = 288

    for shard_idx in range(num_shards):
        shard_base = BASE_TS + shard_idx * 24 * 3600 * 1000
        rows = []
        for loc in locations:
            times = shard_base + np.arange(points_per_day, dtype=np.int64) * 300000
            for t in times:
                rows.append({
                    'time': int(t),
                    'location': loc,
                    'humidity': round(np.random.uniform(30, 95), 2),
                    'temperature': round(np.random.uniform(-10, 40), 2),
                })
        df = pd.DataFrame(rows)
        fname = f"weather_shard_{shard_idx:02d}.parquet"
        fpath = os.path.join(output_dir, fname)
        pq.write_table(pa.Table.from_pandas(df), fpath)
        print(f"  Created {fname}: {len(df)} rows")


def generate_no_tag_parquet(output_path, n=20000):
    """等价于 no_tag.tsfile"""
    np.random.seed(4444)
    times = BASE_TS + np.arange(n, dtype=np.int64) * 1000
    df = pd.DataFrame({
        'time': times,
        'cpu': np.random.uniform(0, 100, n).round(2),
        'memory': np.random.uniform(20, 95, n).round(2),
        'disk_io': np.random.uniform(0, 500, n).round(2),
    })
    pq.write_table(pa.Table.from_pandas(df), output_path)
    print(f"  Created {output_path}: {len(df)} rows")


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    generate_large_iot_parquet(os.path.join(OUTPUT_DIR, "large_iot.parquet"))
    generate_weather_shards_parquet(OUTPUT_DIR)
    generate_no_tag_parquet(os.path.join(OUTPUT_DIR, "no_tag.parquet"))
    print("Done!")
```

### Parquet 写入参数建议

对比时需要控制变量，以下是推荐的 Parquet 写入参数：

```python
# 默认 (snappy 压缩)
pq.write_table(table, path)

# 等价于 TsFile 的无压缩行为 (控制变量)
pq.write_table(table, path, compression='none')

# 按设备 ID 分区 (模拟 TsFile 的 TAG 分组)
pq.write_to_dataset(table, root_path, partition_cols=['device_id'])

# 控制 row group 大小 (影响随机读性能)
pq.write_table(table, path, row_group_size=65536)
```

---

## 第三部分：Benchmark 设计

### 对比维度

| 维度 | TsFile + IoTDB-AI | Parquet + PyArrow | Parquet + Pandas |
|------|-------------------|-------------------|------------------|
| 顺序全量读取 | `TsFileReader.read_series()` | `pq.read_table()` | `pd.read_parquet()` |
| 行索引范围读取 | `TsFileReader.read_series_range()` | `pq.read_row_groups()` + slice | `pd.read_parquet()` + iloc |
| 时间范围读取 | `read_series_by_time_range()` | `pq.read_table(filters=...)` | `pd.read_parquet()` + query |
| 随机窗口采样 | `TsFileDataset[idx]` | `FlightDataset_parquet[idx]` | - |
| 多 series 对齐 | `tsdf.loc[t1:t2, series]` | `df.loc[t1:t2, cols]` (宽表) | - |
| 多文件加载 | `TsFileDataFrame(paths)` | `pq.ParquetDataset(paths)` | - |

### Benchmark 脚本模板

```python
"""benchmark_read_performance.py"""

import time
import numpy as np
import pyarrow.parquet as pq
from iotdb_ai import TsFileDataset, TsFileDataFrame
from iotdb_ai.tsfile import TsFileReader


def benchmark(name, func, repeat=5):
    """执行 benchmark 并输出统计"""
    times = []
    for i in range(repeat):
        start = time.perf_counter()
        result = func()
        elapsed = time.perf_counter() - start
        times.append(elapsed)
    times = np.array(times)
    print(f"[{name}] mean={times.mean():.4f}s, std={times.std():.4f}s, "
          f"min={times.min():.4f}s, max={times.max():.4f}s")
    return times


# ==========================================
# Benchmark 1: 顺序全量读取 (单 series)
# ==========================================

def bench_tsfile_full_read():
    reader = TsFileReader("tests/data/large_iot.tsfile", show_progress=False)
    data = reader.read_series("iot.dev_0000.temp")
    reader.close()
    return len(data)

def bench_parquet_full_read():
    table = pq.read_table("tests/data_parquet/large_iot.parquet",
                          filters=[('device_id', '=', 'dev_0000')],
                          columns=['temp'])
    return len(table)

benchmark("TsFile full read (single series)", bench_tsfile_full_read)
benchmark("Parquet full read (single series)", bench_parquet_full_read)


# ==========================================
# Benchmark 2: 随机窗口读取 (模拟训练)
# ==========================================

def bench_tsfile_random_windows(num_windows=1000, window_size=512):
    dataset = TsFileDataset("tests/data/large_iot.tsfile",
                            length=window_size, window_stride=window_size)
    rng = np.random.default_rng(42)
    total = len(dataset)
    for _ in range(num_windows):
        idx = rng.integers(0, total)
        _ = dataset[idx]

def bench_parquet_random_windows(num_windows=1000, window_size=512):
    pf = pq.ParquetFile("tests/data_parquet/large_iot.parquet")
    total_rows = pf.metadata.num_rows
    rng = np.random.default_rng(42)
    for _ in range(num_windows):
        start = rng.integers(0, total_rows - window_size)
        # Parquet 不支持高效的随机行读取，需要读 row group 再切片
        table = pf.read_row_group(0)  # 简化：实际需要定位 row group
        _ = table.slice(start, window_size).to_pandas()

benchmark("TsFile random windows", bench_tsfile_random_windows)
benchmark("Parquet random windows", bench_parquet_random_windows)


# ==========================================
# Benchmark 3: 多文件加载 (元数据扫描)
# ==========================================

def bench_tsfile_multi_load():
    paths = [f"tests/data/weather_shard_{i:02d}.tsfile" for i in range(10)]
    tsdf = TsFileDataFrame(paths, show_progress=False)
    count = len(tsdf)
    tsdf.close()
    return count

def bench_parquet_multi_load():
    paths = [f"tests/data_parquet/weather_shard_{i:02d}.parquet" for i in range(10)]
    dataset = pq.ParquetDataset(paths)
    table = dataset.read()
    return len(table)

benchmark("TsFile multi-file load (10 files)", bench_tsfile_multi_load)
benchmark("Parquet multi-file load (10 files)", bench_parquet_multi_load)


# ==========================================
# Benchmark 4: 时间范围查询
# ==========================================

BASE_TS = 1769443200000

def bench_tsfile_time_range():
    reader = TsFileReader("tests/data/large_iot.tsfile", show_progress=False)
    start_time = BASE_TS + 1000 * 1000  # 1000s 后
    end_time = BASE_TS + 2000 * 1000    # 2000s 后
    ts, vals = reader.read_series_by_time_range("iot.dev_0000.temp", start_time, end_time)
    reader.close()
    return len(ts)

def bench_parquet_time_range():
    table = pq.read_table(
        "tests/data_parquet/large_iot.parquet",
        filters=[
            ('device_id', '=', 'dev_0000'),
            ('time', '>=', BASE_TS + 1000 * 1000),
            ('time', '<=', BASE_TS + 2000 * 1000),
        ],
        columns=['time', 'temp']
    )
    return len(table)

benchmark("TsFile time range query", bench_tsfile_time_range)
benchmark("Parquet time range query", bench_parquet_time_range)


# ==========================================
# Benchmark 5: 对齐多 series 查询
# ==========================================

def bench_tsfile_aligned():
    tsdf = TsFileDataFrame(["tests/data/large_iot.tsfile"], show_progress=False)
    start_time = BASE_TS + 500 * 1000
    end_time = BASE_TS + 1500 * 1000
    data = tsdf.loc[start_time:end_time, [
        "iot.dev_0000.temp",
        "iot.dev_0001.temp",
        "iot.dev_0002.temp",
    ]]
    tsdf.close()
    return data.shape

def bench_parquet_aligned():
    df = pq.read_table(
        "tests/data_parquet/large_iot_wide.parquet",
        filters=[
            ('time', '>=', BASE_TS + 500 * 1000),
            ('time', '<=', BASE_TS + 1500 * 1000),
        ],
        columns=['time', 'dev_0000.temp', 'dev_0001.temp', 'dev_0002.temp']
    ).to_pandas()
    return df.shape

benchmark("TsFile aligned multi-series", bench_tsfile_aligned)
benchmark("Parquet aligned multi-series (wide)", bench_parquet_aligned)
```

### 可扩展的对比维度

#### 单文件性能

```python
# 变量: 数据规模
scales = [1000, 10000, 100000, 1000000]
for n in scales:
    # 分别生成 n 点的 TsFile 和 Parquet
    # 测试全量读取 & 随机窗口
```

#### 多文件性能

```python
# 变量: 文件数量
file_counts = [1, 5, 10, 50, 100]
for n in file_counts:
    # 生成 n 个分片文件 (TsFile + Parquet)
    # 测试: 加载时间, 跨文件查询
```

#### DataLoader 端到端

```python
# 测试完整 PyTorch 训练循环的数据加载吞吐
from torch.utils.data import DataLoader

# TsFile
dataset = TsFileDataset(paths, length=512, window_stride=256)
loader = DataLoader(dataset, batch_size=32, num_workers=4)

# Parquet (使用 data_loader_parquet.py 中的 FlightDataset_parquet)
from tests.data_loader_parquet import FlightDataset_parquet
# ... 对比每 epoch 数据加载时间
```

---

## 第四部分：生成自定义数据的参数速查

### 使用 `tsfile.utils.dataframe_to_tsfile` 写入 TsFile

```python
from tsfile.utils import dataframe_to_tsfile
import pandas as pd

# 基本用法
df = pd.DataFrame({
    'time': [...],              # int64 毫秒时间戳 (必需)
    'tag_col': [...],           # TAG 列 (可选)
    'field_col': [...],         # FIELD 数据列 (float)
})
dataframe_to_tsfile(
    df,
    output_path,
    table_name="my_table",
    tag_column=["tag_col"],     # 不传则无 TAG
)
```

### 常用数据模式

| 模式 | 参数 | 生成代码模板 |
|------|------|-------------|
| 等间隔单设备 | interval_ms, n_points | `times = BASE_TS + np.arange(n) * interval_ms` |
| 等间隔多设备 | n_devices, offset | `times = BASE_TS + dev_idx * offset + np.arange(n) * interval_ms` |
| 不规则间隔 | min_gap, max_gap | `gaps = np.random.randint(min_gap, max_gap, n); times = BASE_TS + np.cumsum(gaps)` |
| 时间分片 | n_shards, day_ms | `shard_base = BASE_TS + shard_idx * 86400000` |
| 多 TAG 组合 | tags_list | `for combo in itertools.product(*tags_list)` |

### 使用 PyArrow 写入 Parquet

```python
import pyarrow as pa
import pyarrow.parquet as pq

# 基本写入
table = pa.Table.from_pandas(df)
pq.write_table(table, "output.parquet")

# 控制参数
pq.write_table(table, "output.parquet",
    compression='none',         # 或 'snappy', 'gzip', 'zstd'
    row_group_size=65536,       # 与 TsFile batch_size 对齐
    use_dictionary=False,       # 关闭字典编码
)

# 分区写入 (模拟 TAG)
pq.write_to_dataset(table, "output_partitioned/",
    partition_cols=['device_id'])

# Arrow IPC (内存映射友好)
with pa.ipc.new_file("output.arrow", table.schema) as writer:
    writer.write_table(table)
```

---

## 第五部分：现有的 Parquet 对照实现

项目中已有一个 Parquet Dataset 基线实现：`tests/data_loader_parquet.py`

```python
class FlightDataset_parquet(Dataset):
    """
    基于 Row Group 的 Parquet Dataset
    - 按 row group 定位，减少不必要的读取
    - 每个 sample 大小为 args.seq_len 行
    """
    def __init__(self, args, Tag=None, transform=None):
        # Tag: 'training' / 'val' / 'test' → 对应不同 parquet 文件
        # 预计算 row_group_offsets 用于快速定位

    def __getitem__(self, idx):
        # 定位包含目标行的 row groups → read_row_groups → slice → to_pandas → tensor
```

使用方法：
```python
from tests.data_loader_parquet import FlightDataset_parquet, Args
args = Args()  # args.seq_len = 1024
dataset = FlightDataset_parquet(args=args, Tag='training')
loader = DataLoader(dataset, batch_size=1024, shuffle=True, num_workers=4)
```

---

## 附录：数据规模速查

| 数据集 | 文件 | Series 数 | 总数据点 | 预估大小 |
|--------|------|----------|---------|---------|
| weather | 1 | 4 | 860 | ~50KB |
| sensor | 1 | 4 | 10,800 | ~200KB |
| weather_extra | 1 | 2 | 576 | ~30KB |
| large_iot | 1 | 500 | 1,000,000 | ~50MB |
| weather_shards | 10 | 6 (合并后) | 28,800 | ~1.5MB |
| multi_tag | 1 | 12 | 30,000 | ~1MB |
| no_tag | 1 | 3 | 60,000 | ~1MB |
| sparse | 1 | 4 | 1,600 | ~100KB |

**生成顺序**: 先运行 `generate_test_data.py`，再运行 `generate_large_test_data.py`。
