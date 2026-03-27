# TsFileDataFrame 使用指南

## 快速上手

TsFileDataFrame 让你像操作数组一样读取 TsFile 时序数据，无需关心底层文件格式和加载细节。

```python
from iotdb_ai import TsFileDataFrame

df = TsFileDataFrame("data/")                # 加载目录下所有 TsFile
print(df)                                     # 浏览所有序列

ts = df["weather.Beijing.humidity"]           # 取一条序列
window = ts[20:100]                           # 按行号切片 -> np.ndarray

data = df.loc[start:end, [                    # 按时间戳对齐多条序列
    "weather.Beijing.humidity",
    "weather.Beijing.temperature",
]]
data.values                                   # -> np.ndarray, shape=(N, 2)
```

## 接口总览

TsFileDataFrame 围绕三个核心类型，对应从加载到读取的完整流程：

- **TsFileDataFrame** — 入口对象。加载一至多个 TsFile，提供统一的浏览和索引接口。初始化时只扫描元数据，不读取实际数值。
- **Timeseries** — 单条时间序列的懒加载句柄。通过 `df[...]` 获取，持有序列元信息但不立即读数据，仅在按行号索引时才触发文件 I/O。
- **AlignedTimeseries** — 多序列时间对齐的查询结果。通过 `df.loc[...]` 获取，一次性将指定时间范围内的多条序列对齐到同一时间轴并读入内存。

### TsFileDataFrame

| 操作 | 语法 | 返回类型 |
|------|------|---------|
| 加载文件/目录 | `TsFileDataFrame(paths)` | `TsFileDataFrame` |
| 序列总数 | `len(df)` | `int` |
| 打印概况 | `print(df)` | 自动截断的表格 |
| 元数据 DataFrame | `df.metadata()` | `pandas.DataFrame` |
| 按前缀筛选序列名 | `df.list_timeseries("weather")` | `List[str]` |
| 获取单条序列 | `df[0]`、`df["weather.Beijing.humidity"]` | `Timeseries` |
| 获取多条序列 | `df[0:3]`、`df[[0, 2, 5]]` | `List[Timeseries]` |
| 按时间戳对齐查询 | `df.loc[start:end, series_list]` | `AlignedTimeseries` |
| 上下文管理器 | `with TsFileDataFrame(...) as df:` | 退出自动释放 |

### Timeseries

| 操作 | 语法 | 返回类型 |
|------|------|---------|
| 序列名 | `ts.name` | `str` |
| 数据点总数 | `len(ts)` | `int` |
| 统计信息 | `ts.stats` | `{'start_time', 'end_time', 'count'}` |
| 时间戳数组 | `ts.timestamps` | `np.ndarray` |
| 单值读取 | `ts[20]` | `float` |
| 范围切片 | `ts[20:100]` | `np.ndarray` |
| 负索引 / 步长 | `ts[-10:]`、`ts[::2]` | `np.ndarray` |

### AlignedTimeseries

| 操作 | 语法 | 返回类型 |
|------|------|---------|
| 时间戳数组 | `data.timestamps` | `np.ndarray` |
| 值矩阵 | `data.values` | `np.ndarray, shape=(N, M)` |
| 序列名列表 | `data.series_names` | `List[str]` |
| 形状 | `data.shape` | `(N, M)` |
| 行数 | `len(data)` | `int` |
| 行 / 元素索引 | `data[0]`、`data[0:10]`、`data[0, 1]` | `np.ndarray` / scalar |
| 格式化输出 | `print(data)`、`data.show(50)` | 直接打印表格 |

## 加载

支持文件路径、文件列表或目录：

```python
from iotdb_ai import TsFileDataFrame

df = TsFileDataFrame(["data/weather.tsfile", "data/sensor.tsfile"])
df = TsFileDataFrame("data/")  # 递归查找目录下所有 .tsfile
```

初始化时只扫描元数据，不读取实际数值。多文件时自动并行加载。

如果多个文件包含同名序列（如不同日期分片的 `weather.Beijing.humidity`），会自动合并为一条连续的时间序列。

支持 `with` 语句自动释放文件句柄：

```python
with TsFileDataFrame("data/") as df:
    pass  # 退出后自动关闭
```

## 浏览

```python
print(df)                                # 整体视图（超长自动截断）
len(df)                                  # 序列总数
df.list_timeseries("weather")            # 按表名前缀筛选
df.list_timeseries("weather.Beijing")    # 按标签前缀筛选
```

`print(df)` 输出以结构化列展示每条序列的表名、标签值、物理量名称和时间范围，例如：

```
TsFileDataFrame(6 time series, 1 files)
   table  location     field        start_time          end_time  count
 weather   Beijing  humidity  2024-01-01 00:00  2024-01-01 23:55    288
 weather   Beijing      temp  2024-01-01 00:00  2024-01-01 23:55    288
 weather  Shanghai  humidity  2024-01-01 00:00  2024-01-01 23:55    288
```

### 元数据查询

`df.metadata()` 以 pandas DataFrame 的形式返回所有序列的元信息，便于过滤和分析：

```python
meta = df.metadata()
# 列：series_path | table | <tag列...> | field | start_time | end_time | count
# start_time / end_time 为毫秒整数，方便数值比较

# 按表名过滤
meta[meta['table'] == 'weather']

# 按标签值过滤
meta[meta['location'] == 'Beijing']

# 按物理量过滤
meta[meta['field'] == 'temperature']

# 按时间范围过滤（start_time / end_time 为毫秒 int）
meta[meta['start_time'] < 1704067200000]

# 复合条件：取所有北京的温度序列并按时间排序
meta[(meta['location'] == 'Beijing') & (meta['field'] == 'temp')].sort_values('start_time')
```

tag 列数量根据数据动态生成，不同 TsFile schema 的列数会有所不同。

## 获取序列

`df[...]` 返回的是 `Timeseries` 懒加载句柄，不触发数据读取：

```python
ts = df["weather.Beijing.humidity"]      # 按名称
ts = df[0]                               # 按索引（支持负索引）

series_list = df[0:3]                    # 切片 -> List[Timeseries]
series_list = df[[0, 2, 5]]             # 列表 -> List[Timeseries]
```

查看序列元信息（从缓存获取，无 I/O）：

```python
ts.name     # -> "weather.Beijing.humidity"
len(ts)     # -> 数据点总数
ts.stats    # -> {'start_time': int, 'end_time': int, 'count': int}
```

## 读取数据

对 `Timeseries` 按行号索引时才触发实际的文件读取：

```python
val = ts[20]         # -> float
window = ts[20:100]  # -> np.ndarray, shape=(80,)
last_ten = ts[-10:]  # -> np.ndarray
sampled = ts[::2]    # -> np.ndarray（步长采样）
```

时间戳已缓存在内存中，可直接通过 `timestamps` 属性按相同行号获取：

```python
ts.timestamps[20:100]  # -> 对应行号的时间戳, np.ndarray
```

## 多序列对齐查询

当需要多条序列在同一时间轴上严格对齐时，使用 `.loc`：

```python
data = df.loc[start_time:end_time, [
    "weather.Beijing.humidity",
    "weather.Beijing.temperature",
    "sensor.s1.pressure",
]]
```

返回的 `AlignedTimeseries` 将所有序列对齐到时间戳并集，缺失位置填充 NaN：

```python
data.timestamps    # np.ndarray，毫秒时间戳
data.values        # np.ndarray, shape=(N, 3)
data.series_names  # ["weather.Beijing.humidity", ...]
data.shape         # (N, 3)
data[0:10]         # 前 10 行, np.ndarray shape=(10, 3)

print(data)        # 截断显示
data.show(50)      # 显示最多 50 行
```

序列指定支持名称和索引混用：

```python
df.loc[start_time:end_time, [0, 1, 4]]
```

## PyTorch 集成

```python
import torch
from torch.utils.data import Dataset, DataLoader

class TsFileWindowDataset(Dataset):
    def __init__(self, tsdf, series_name, window_size, stride=1):
        self.ts = tsdf[series_name]
        self.window_size = window_size
        self.stride = stride
        self.num_windows = max(0, (len(self.ts) - window_size) // stride + 1)

    def __len__(self):
        return self.num_windows

    def __getitem__(self, idx):
        start = idx * self.stride
        window = self.ts[start:start + self.window_size]
        return torch.from_numpy(window.astype(np.float32))

tsdf = TsFileDataFrame(["data/sensor.tsfile"])
dataset = TsFileWindowDataset(tsdf, "sensor.s1.pressure", window_size=128, stride=64)
loader = DataLoader(dataset, batch_size=16, shuffle=True)
```

## Series Path 命名规则

TsFile 中的时间序列由 **表名 + 标签值 + 物理量** 唯一确定，映射为扁平字符串路径，用于索引访问：

```
{table_name}.{tag_value_1}.{tag_value_2}...{field_column_name}
```

示例：
- `weather.Beijing.humidity` — 表: weather, 标签: Beijing, 物理量: humidity
- `sensor.s1.pressure` — 表: sensor, 标签: s1, 物理量: pressure

`print(df)` 和 `df.metadata()` 会将路径拆解为独立的表名、标签列、物理量列展示，便于阅读和过滤。

## 已知限制

**时间戳缓存**：底层 TsFile 仅支持 time range 查询，因此初始化时会为每条序列缓存完整的时间戳数组，用于行号到时间戳的映射。这意味着：
- 初始化时需要一次全量时间戳扫描，数据量大时会有加载延迟
- 时间戳数组常驻内存（实际数值数据不缓存）

如果 TsFile 后续支持基于行号的查询接口，可消除此开销。

## 性能特性

- **并行加载**：多文件时自动使用线程池并行扫描元数据（Worker 数 = min(文件数, CPU 核数)）。需注意文件数不超过系统最大文件句柄数限制。
- **同 TAG 共享缓存**：同一标签组合下的不同物理量共享时间戳缓存，同时访问同设备多个指标速度极快。
- **对齐查询瓶颈**：`.loc` 的时间对齐在 Python 层完成（合并去重 + NaN 填充），对于数千万时间戳的极大规模查询可能成为瓶颈。
