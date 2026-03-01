# IoTDB-AI 项目文档

## 项目概述

IoTDB-AI 是一个高性能时序数据机器学习工具包，核心目标是**将 Apache TsFile 格式的时序数据无缝接入 PyTorch / NumPy 等主流 ML 管线**。它提供两个核心抽象：

| 类 | 定位 | 返回类型 | 典型场景 |
|---|------|---------|---------|
| `TsFileDataset` | PyTorch `Dataset` 子类 | `torch.Tensor` | 滑动窗口训练 (DataLoader) |
| `TsFileDataFrame` | DataFrame-like 懒加载视图 | `Timeseries` / `np.ndarray` | 预训练随机采样、后训练对齐分析 |

**底层依赖**: `tsfile>=2.0.0` (Apache TsFile 官方 Python SDK)，项目在 `thirdparty/tsfile/` 中以 git submodule 方式包含了该仓库。

## 安装

```bash
pip install torch>=1.7.0 numpy>=1.19.0 tsfile>=2.0.0
pip install -e .  # 开发模式安装
```

## 目录结构

```
iotdb_ai/
├── __init__.py            # 导出 TsFileDataset, TsFileDataFrame
└── tsfile/
    ├── __init__.py        # 导出 TsFileDataset, TsFileReader, TsFileDataFrame, Timeseries
    ├── dataset.py         # TsFileDataset 实现
    ├── reader.py          # TsFileReader 实现 (底层读取封装)
    └── dataframe.py       # TsFileDataFrame, Timeseries, _LocIndexer 实现
examples/
├── tsfile_basic_usage.py        # TsFileDataset 基础用法
├── tsfile_dataframe_usage.py    # TsFileDataFrame 完整用法示例
├── test_tsfile_reader.py        # TsFileReader 直接使用
└── test_with_real_tsfile.py     # 端到端训练测试
tests/
├── test_tsfiledataset.py        # TsFileDataset 单元测试
├── test_tsfiledataframe.py      # TsFileDataFrame 完整测试套件
├── test_tsfiledataframe_large.py# 大规模压测
├── generate_test_data.py        # 基础测试数据生成
├── generate_large_test_data.py  # 大规模测试数据生成
├── data_loader_parquet.py       # Parquet 基线对照
└── data/                        # 生成的测试 TsFile 文件
```

---

## 核心概念：Series Path

TsFile 中的数据按 **Table Model** 组织。一条时间序列由 `Table + TAG values + FIELD column` 唯一确定，映射为 **series path** 字符串：

```
{table_name}.{tag_value_1}.{tag_value_2}...{field_column_name}
```

示例：
| Table | TAG 列 | TAG 值 | FIELD 列 | Series Path |
|-------|--------|--------|----------|-------------|
| weather | location | Beijing | humidity | `weather.Beijing.humidity` |
| weather | location | Shanghai | temperature | `weather.Shanghai.temperature` |
| sensor | device_id | s1 | pressure | `sensor.s1.pressure` |
| equipment | region, device_type | east, pump | reading | `equipment.east.pump.reading` |
| metrics | *(无 TAG)* | - | cpu | `metrics.cpu` |

同一 TAG 组合下的所有 FIELD 列共享相同的时间戳数组。

---

## TsFileReader (底层读取器)

**文件**: `iotdb_ai/tsfile/reader.py`

对 `tsfile.TsFileReader` 的封装，负责文件打开、元数据发现、数据读取和缓存。

### 构造函数

```python
TsFileReader(file_path: str, show_progress: bool = True)
```

构造时自动完成：
1. 打开 TsFile 文件
2. 调用 `_cache_metadata_table_model()` 发现所有 series

### 元数据发现流程 (`_cache_metadata_table_model`)

```
对每个 table:
  1. 获取 table schema → 分类出 TAG 列和 FIELD 列
  2. 查询 [TAG 列 + 第一个 FIELD 列] → 获取所有数据行
  3. 按 TAG 列 groupby → 每个 group 就是一个 TAG 组合
  4. 对每个 group:
     - 提取并排序时间戳数组 → 缓存到 _timestamps_cache
     - 对每个 FIELD 列创建一个 series_path → 记录到 series_info
```

### series_info 数据结构

```python
series_info[series_path] = {
    'length': int,              # 数据点总数
    'min_time': int,            # 最早时间戳 (ms)
    'max_time': int,            # 最晚时间戳 (ms)
    'table_name': str,          # 表名
    'column_name': str,         # FIELD 列名
    'tag_columns': List[str],   # TAG 列名列表
    'tag_values': Dict[str, Any],  # TAG 值字典
}
```

### 公开方法

| 方法 | 签名 | 说明 |
|------|------|------|
| `get_all_series()` | `-> List[str]` | 返回所有 series path |
| `get_series_length(series_path)` | `-> int` | 返回指定 series 的数据点数 |
| `read_series(series_path)` | `-> List[float]` | 读取整个 series 的值 |
| `read_series_range(series_path, start, end)` | `-> List[float]` | 按行索引范围读取 `[start, end)` |
| `read_series_by_time_range(series_path, start_time, end_time)` | `-> (np.ndarray, np.ndarray)` | 按时间范围读取，返回 `(timestamps, values)` |
| `cache_series_data(series_path)` | `-> None` | 将整个 series 缓存到内存 (`_series_data_cache`) |
| `is_series_cached(series_path)` | `-> bool` | 检查是否已缓存 |
| `close()` | `-> None` | 关闭底层 reader |

### 实现细节

- **批量读取**: 所有查询使用 `max_row_num=65536` 分批读取
- **TAG 过滤**: 通过 pandas boolean masking 实现 TAG 值过滤
- **缓存策略**: `_timestamps_cache` 在构造时填充（同 TAG 组的 FIELD 共享）；`_series_data_cache` 按需通过 `cache_series_data()` 填充

---

## TsFileDataset (PyTorch Dataset)

**文件**: `iotdb_ai/tsfile/dataset.py`

继承 `torch.utils.data.Dataset`，提供滑动窗口式的时序数据采样。

### 构造函数

```python
TsFileDataset(
    tsfile_paths: Union[str, List[str]],  # TsFile 路径
    length: int,                           # 窗口长度 (每个样本的数据点数)
    variables: Optional[List[str]] = None, # 多变量模式：指定 series path 列表
    window_stride: int = 1,                # 滑动步长
    preload: bool = False,                 # 是否预加载到内存
)
```

### 两种工作模式

#### 单变量模式 (`variables=None`，默认)

每个 series 独立索引，返回 `torch.Tensor` of shape `(length,)`。

```python
dataset = TsFileDataset("data.tsfile", length=120)
sample = dataset[0]  # shape: (120,)
```

**索引结构**: `series_index` 列表，每个元素包含：
```python
{
    'file_path': str,
    'series_path': str,
    'data_length': int,
    'window_count': int,           # (data_length - length) // stride + 1
    'window_start': int,           # 全局起始索引
    'window_end': int,             # 全局结束索引
    'reader': TsFileReader,
}
```

**查找算法**: `_locate_series()` 使用二分查找 O(log n) 将全局 index 映射到 `(series_info, local_window_idx)`。

#### 多变量模式 (`variables=[...]`)

指定一组 series path，按最短 series 的长度对齐窗口，返回 `torch.Tensor` of shape `(num_variables, length)`。

```python
dataset = TsFileDataset("data.tsfile", length=120,
    variables=["weather.Beijing.humidity", "weather.Beijing.temperature"])
sample = dataset[0]  # shape: (2, 120)
```

**窗口数**: 基于所有 variables 中最短 series 的长度计算。

### 公开方法

| 方法 | 返回 | 说明 |
|------|------|------|
| `__len__()` | `int` | 总样本数 (`total_windows`) |
| `__getitem__(index)` | `torch.Tensor` | 获取第 index 个窗口 |
| `get_series_count()` | `int` | series 数量 |
| `get_info()` | `dict` | 数据集元信息（含 mode, files, series_count 等） |

### 预加载模式

`preload=True` 时，构造阶段调用 `cache_series_data()` 将所有 series 数据缓存到 `TsFileReader._series_data_cache`，后续读取直接从内存 numpy 数组切片。适合数据量可控的场景。

---

## TsFileDataFrame (DataFrame-like 视图)

**文件**: `iotdb_ai/tsfile/dataframe.py`

跨多个 TsFile 的懒加载统一视图，支持两种典型 ML 场景：
- **预训练**: 随机索引访问 + 行切片
- **后训练**: 时间对齐的多 series 查询

### 构造函数

```python
TsFileDataFrame(
    paths: Union[str, List[str]],  # TsFile 路径
    show_progress: bool = True,
)
```

### 内部数据结构

| 属性 | 类型 | 说明 |
|------|------|------|
| `_paths` | `List[str]` | 绝对路径列表 |
| `_readers` | `Dict[str, TsFileReader]` | 路径 → reader |
| `_series_list` | `List[str]` | 有序的 series path 列表（去重） |
| `_series_map` | `Dict[str, list]` | series_path → `[(reader, info), ...]` |
| `_merged_timestamps` | `Dict[str, np.ndarray]` | 跨文件合并去重的时间戳 |
| `_merged_info` | `Dict[str, dict]` | 合并后的元信息 `{min_time, max_time, count}` |
| `_name_to_index` | `Dict[str, int]` | series_path → 在 `_series_list` 中的位置 |

### 初始化流程

1. **加载元数据**: 单文件串行、多文件并行（`ThreadPoolExecutor`，worker 数 = `min(文件数, CPU核数)`）
2. **注册 reader**: 将每个 reader 的 series 注册到 `_series_map`（同名 series 可来自不同文件）
3. **构建 series_list**: 按文件顺序遍历，去重后保持确定性排序
4. **合并元信息**: 对每个 series 调用 `_build_merged_info()`，合并跨文件的时间戳

### 公开方法

| 方法 | 签名 | 说明 |
|------|------|------|
| `__len__()` | `-> int` | 唯一 series 数量 |
| `__getitem__(key)` | `key: int\|str\|slice` | 索引/名称/切片访问 |
| `list_timeseries(path_prefix="")` | `-> List[str]` | 按前缀过滤 series 名称 |
| `timeseries` (property) | `-> List[dict]` | 所有 series 的元信息列表 |
| `loc` (property) | `-> _LocIndexer` | 时间对齐查询接口 |
| `close()` | `-> None` | 关闭所有 reader |
| `__enter__` / `__exit__` | | 上下文管理器支持 |

### `__getitem__` 行为

```python
tsdf[0]                           # -> Timeseries (按索引)
tsdf[-1]                          # -> Timeseries (负索引)
tsdf["weather.Beijing.humidity"]  # -> Timeseries (按名称)
tsdf[1:3]                         # -> str (格式化表格字符串)
```

### `list_timeseries` 前缀匹配

```python
tsdf.list_timeseries()               # 全部 series
tsdf.list_timeseries("weather")      # 匹配 "weather." 开头的和 "weather" 精确匹配的
tsdf.list_timeseries("sensor.s1")    # 匹配 "sensor.s1." 开头的
```

规则: 如果 prefix 不以 `.` 结尾，自动追加 `.` 再进行 startswith 匹配，同时也匹配完全相等的情况。

---

## Timeseries (单条时间序列)

**文件**: `iotdb_ai/tsfile/dataframe.py`

代表一条时间序列，支持行索引访问。当 series 跨多个文件时，透明合并。

### 构造函数（内部使用）

```python
Timeseries(
    name: str,                          # 完整 series path
    readers_and_infos: list,            # [(reader, series_info), ...]
    merged_timestamps: np.ndarray,      # 排序去重的时间戳
)
```

### 公开接口

| 接口 | 签名 | 说明 |
|------|------|------|
| `name` (property) | `-> str` | series path |
| `stats` (property) | `-> dict` | `{start_time, end_time, count}` |
| `__len__()` | `-> int` | 数据点数 |
| `__getitem__(key)` | `key: int\|slice` | 行索引访问 |

### 行索引行为

```python
ts[20]        # -> float (单值)
ts[20:100]    # -> np.ndarray (值数组)
ts[-1]        # -> float (最后一个值)
ts[-10:]      # -> np.ndarray (最后10个值)
ts[::2]       # -> np.ndarray (步长切片)
```

**实现原理**: 将行索引转换为时间戳范围，调用 `_query_time_range()` 从所有相关 reader 中查询。

### 跨文件合并逻辑 (`_query_time_range`)

```
1. 遍历所有 (reader, info)
2. 跳过时间范围不重叠的 reader
3. 对重叠的 reader 调用 read_series_by_time_range()
4. 如果有多个结果：concatenate → sort by timestamp (mergesort) → deduplicate (keep first)
```

---

## _LocIndexer (时间对齐查询)

**文件**: `iotdb_ai/tsfile/dataframe.py`

实现 `tsdf.loc[start_time:end_time, series_list]` 语法。

### 使用方式

```python
# 单 series 查询
data = tsdf.loc[start:end, "weather.Beijing.humidity"]
# -> np.ndarray shape (num_timestamps, 1)

# 多 series 对齐查询
data = tsdf.loc[start:end, ["weather.Beijing.humidity", "weather.Beijing.temperature"]]
# -> np.ndarray shape (num_timestamps, 2)

# 开放时间边界
data = tsdf.loc[:end, series_list]     # 从最早到 end
data = tsdf.loc[start:, series_list]   # 从 start 到最晚

# 按索引指定 series
data = tsdf.loc[start:end, [0, 1, 2]]
```

### 返回值

`np.ndarray` of shape `(num_timestamps, num_series)`

- **时间戳**: 所有被查询 series 在时间范围内的时间戳的并集（排序去重）
- **对齐**: 缺失位置填充 `NaN`
- **同 TAG 组**: 如果多个 series 来自同一 TAG 组（共享时间戳），则无 NaN
- **不同 TAG 组/不同采样率**: 产生 NaN

### 实现流程

```
1. 解析时间范围 (slice → start_time, end_time)
2. 解析 series 标识 (str/int → series name list)
3. 对每个 series:
   - 创建 Timeseries 对象
   - _query_time_range(start_time, end_time) → (timestamps, values)
4. 收集所有 timestamps 的并集
5. 构建 result matrix: shape (len(union_timestamps), num_series), 初始值 NaN
6. 对每个 series 的 (ts, val) 填入对应位置
```

---

## 完整使用示例

### 1. 预训练：滑动窗口 + DataLoader

```python
from iotdb_ai import TsFileDataset
from torch.utils.data import DataLoader

# 单变量模式
dataset = TsFileDataset("data.tsfile", length=512, window_stride=64)
loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)

for batch in loader:
    # batch shape: (32, 512)
    model(batch)

# 多变量模式
dataset = TsFileDataset("data.tsfile", length=512,
    variables=["table.tag.field1", "table.tag.field2"],
    window_stride=64, preload=True)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

for batch in loader:
    # batch shape: (32, 2, 512)
    model(batch)
```

### 2. 预训练：DataFrame 随机采样

```python
from iotdb_ai import TsFileDataFrame
import numpy as np

tsdf = TsFileDataFrame(["file1.tsfile", "file2.tsfile"])
rng = np.random.default_rng(42)

for _ in range(num_iterations):
    series_idx = rng.integers(0, len(tsdf))
    ts = tsdf[series_idx]
    start = rng.integers(0, len(ts) - window_size)
    window = ts[start:start + window_size]  # np.ndarray
```

### 3. 后训练：时间对齐分析

```python
tsdf = TsFileDataFrame(["data.tsfile"])

# 获取多 series 对齐数据 (自动填充 NaN)
data = tsdf.loc[start_time:end_time, [
    "weather.Beijing.humidity",
    "weather.Beijing.temperature",
    "weather.Shanghai.humidity",
]]
# data shape: (num_timestamps, 3)

# 标准化
mean = np.nanmean(data, axis=0)
std = np.nanstd(data, axis=0) + 1e-5
normalized = (data - mean) / std
```

### 4. 跨文件合并

```python
# 同名 series 跨文件自动合并
tsdf = TsFileDataFrame([
    "weather_day1.tsfile",  # Beijing 288 points
    "weather_day2.tsfile",  # Beijing 288 points (next day)
])
ts = tsdf["weather.Beijing.humidity"]
print(len(ts))  # 576 (合并去重后)
```

---

## 性能设计要点

| 特性 | 实现 |
|------|------|
| 懒加载 | 默认不缓存数据，每次 `__getitem__` 从磁盘读取 |
| 预加载 | `preload=True` 将全部数据缓存为 `np.float32` 数组 |
| 二分查找 | `TsFileDataset._locate_series()` O(log n) 定位 |
| 并行元数据加载 | `TsFileDataFrame` 多文件时 ThreadPoolExecutor 并行 |
| 批量 IO | 所有底层查询以 65536 行为一批读取 |
| 时间戳共享 | 同 TAG 组的 FIELD 共享 `_timestamps_cache` 条目 |
| 跨文件去重 | 合并时 `np.unique` + mergesort 保证正确性 |

## 已知限制

- `TsFileReader` 每次 `read_series_range` / `read_series_by_time_range` 查询会打开一个 `query_table` 上下文，涉及 DataFrame 解析和 TAG 过滤开销
- `_LocIndexer` 的时间对齐是在 Python 层完成（dict 查找 + 逐元素填充），对于极大时间戳集合可能成为瓶颈
- `Timeseries.__getitem__` 行索引访问需要先查已缓存的 timestamps 数组转换为时间范围，再发起查询（非直接行号定位）
- 多变量模式 (`TsFileDataset`) 按最短 series 对齐，长 series 的尾部数据不可达
