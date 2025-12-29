# IoTDB AI Toolkit

高性能时间序列机器学习工具包，为 IoTDB 和时间序列分析提供强大的 AI/ML 支持。

## 🚀 特性

### TsFileDataset - 高性能 PyTorch 数据集

直接从 TsFile 文件读取数据用于深度学习模型训练，无需运行 IoTDB 服务器。

**核心优势：**
- 🔥 **高性能**：O(log n) 索引查找，使用官方 tsfile 包优化读取
- 💾 **内存高效**：支持懒加载和预加载两种模式
- 🎯 **简洁易用**：最少的参数配置，开箱即用
- 🔧 **独立部署**：不依赖 IoTDB 服务器运行
- 📦 **多文件支持**：自动处理多个 TsFile 文件
- ✨ **官方支持**：使用 Apache TsFile 官方 Python 包，兼容性最佳

## 📦 安装

```bash
# 从源码安装
git clone https://github.com/your-repo/IoTDB-AI.git
cd IoTDB-AI
pip install -e .

# 或者使用 pip（如果已发布）
pip install iotdb-ai
```

**依赖说明：**
- `torch>=1.7.0` - PyTorch 深度学习框架
- `numpy>=1.19.0` - 数值计算库
- `tsfile>=2.0.0` - Apache TsFile 官方 Python 包（自动安装）

## 🎯 快速开始

### 基本使用

```python
from iotdb_ai import TsFileDataset
from torch.utils.data import DataLoader

# 创建数据集
dataset = TsFileDataset(
    tsfile_paths="data/sensor_data.tsfile",  # 单个文件或文件列表
    seq_len=96,      # 输入序列长度（lookback window）
    pred_len=24,     # 预测长度（forecast horizon）
    window_stride=1  # 滑动窗口步长（默认1）
)

# 使用 PyTorch DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4
)

# 训练模型
for input_seq, target_seq in dataloader:
    # input_seq: (batch_size, seq_len)
    # target_seq: (batch_size, pred_len)
    ...
```

### 多文件支持

```python
# 同时处理多个 TsFile 文件
dataset = TsFileDataset(
    tsfile_paths=[
        "data/2024-01.tsfile",
        "data/2024-02.tsfile",
        "data/2024-03.tsfile",
    ],
    seq_len=168,     # 一周数据
    pred_len=24,     # 预测未来一天
)
```

### 预加载模式（小数据集）

```python
# 内存充足时，一次性加载所有数据获得最佳性能
dataset = TsFileDataset(
    tsfile_paths="data/small_dataset.tsfile",
    seq_len=96,
    pred_len=24,
    preload=True  # 启用预加载
)
```

## 📊 性能优化

### 推荐配置

根据数据集大小选择合适的配置：

| 数据集大小 | 推荐配置 | 说明 |
|-----------|---------|------|
| < 1GB | `preload=True` | 全部加载到内存，极速访问 |
| 1-10GB | `num_workers=4-8` | 多进程懒加载，平衡性能和内存 |
| > 10GB | `window_stride=8+` | 增大步长减少样本数 |

### DataLoader 优化

```python
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,           # 多进程并行加载
    pin_memory=True,         # 加速 GPU 传输
    persistent_workers=True  # 保持工作进程
)
```

## 📚 API 文档

### TsFileDataset

```python
TsFileDataset(
    tsfile_paths: Union[str, List[str]],  # TsFile 文件路径
    seq_len: int,                         # 输入序列长度
    pred_len: int,                        # 预测序列长度
    window_stride: int = 1,               # 滑动窗口步长
    preload: bool = False,                # 是否预加载到内存
)
```

**方法：**
- `__len__()`: 返回数据集样本总数
- `__getitem__(index)`: 获取指定索引的样本
- `get_series_count()`: 返回时间序列数量
- `get_info()`: 返回数据集详细信息

**返回值：**
- `(input_seq, target_seq)` 元组
  - `input_seq`: torch.Tensor, shape `(seq_len,)`
  - `target_seq`: torch.Tensor, shape `(pred_len,)`

## 🎓 示例

查看 `examples/` 目录获取更多示例：

- `tsfile_basic_usage.py` - 基本使用方法
- 更多示例即将推出...

## 🏗️ 架构设计

### 核心组件

1. **TsFileDataset** (`iotdb_ai/tsfile/dataset.py`)
   - 主数据集类，实现 PyTorch Dataset 接口
   - 高效的索引结构（二分查找 + 前缀和）
   - 支持懒加载和预加载模式

2. **TsFileReader** (`iotdb_ai/tsfile/reader.py`)
   - 底层 TsFile 读取器
   - 双模式：快速解析 + IoTDB 官方库回退
   - 优化的批量读取

### 性能特性

- **O(log n) 查找**：使用二分查找快速定位时间序列
- **批量读取**：一次读取完整序列，减少 I/O 次数
- **多进程支持**：与 PyTorch DataLoader 无缝集成
- **内存优化**：按需加载，可选预加载

## 🔧 开发

### 安装开发依赖

```bash
pip install -e ".[dev]"
```

### 运行测试

```bash
pytest tests/ -v
```

### 代码格式化

```bash
black iotdb_ai/
flake8 iotdb_ai/
```

## 📝 未来规划

- [ ] 多变量时间序列支持
- [ ] 时间范围过滤
- [ ] 序列名称/模式过滤
- [ ] 数据增强功能
- [ ] 更多预训练模型
- [ ] 分布式训练支持

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 License

Apache License 2.0

## 📮 联系

- 项目主页: https://iotdb.apache.org/
- 问题反馈: [GitHub Issues](https://github.com/apache/iotdb/issues)

---

**注意：** 这是一个早期版本，API 可能会有变化。欢迎反馈和建议！
