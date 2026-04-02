# exp/ — TsFileDataFrame Benchmark Suite

比较 **TsFileDataFrame vs PyArrow Dataset vs HuggingFace Dataset** 在 IoT 时序 ML 工作负载下的查询性能。

---

## 用法速查

```bash
conda activate tsfile
cd /path/to/IoTDB-AI
```

```bash
# 运行全部实验（small 规模，快速验证）
python exp/run.py all --scales small --iterations 3 --plot

# 正式跑（论文数据）
python exp/run.py scale_benchmark  --scales small medium large --plot
python exp/run.py file_count_scaling --fc-scale medium --plot
python exp/run.py api_overhead     --scales medium large --plot

# 调完画图代码后重绘，不重跑基准（< 5 秒）
python exp/plot_results.py --experiment all

# 列出已保存的结果文件
python exp/plot_results.py --list

# 跳过基准，直接从已有 JSON 重绘
python exp/run.py scale_benchmark --scales small --skip-bench --plot
```

**产物：**

| 目录 | 内容 | git |
|------|------|-----|
| `exp/results/json/` | 计时结果 JSON（含 git sha、时间戳） | ✅ 提交 |
| `exp/results/figures/` | PDF + PNG 图表 | ❌ gitignored，随时重生成 |
| `exp/results/data/` | 生成的 TsFile / Parquet 数据 | ❌ gitignored，首次自动生成 |

---

## 调参入口：`exp/config.py`

**所有参数只在这一个文件里改**，其他文件均从此 import。

```
exp/config.py
│
├── 数据规模
│   ├── SCALE_CONFIGS        每个 scale 的设备数、字段数、每设备数据点数
│   ├── NUM_SHARDS           时间分片数（scale_benchmark 专用）
│   └── FILE_COUNT_LIST      文件数列表（file_count_scaling 专用）
│
├── 基准控制
│   ├── WARMUP_RUNS          预热次数（丢弃，消除 cold-start 影响）
│   ├── BENCH_ITERATIONS     正式计时次数（mean ± std 基于此）
│   └── SCENARIOS            开关：哪些 scenario 参与 scale_benchmark
│
├── scenario 参数
│   ├── WINDOW_SIZES         window_sample 测试的窗口大小列表
│   └── TIME_RANGE_SELECTIVITIES  time_range 测试的选择率（1%/10%/50%）
│
├── 路径
│   ├── DATA_DIR / JSON_DIR / FIGURES_DIR   输出目录（均可被 CLI 覆盖）
│
└── 图表样式
    ├── FIGURE_DPI / FIGURE_FORMATS   分辨率 + 格式（pdf/png）
    ├── COLORS / LABELS / MARKERS     三框架颜色（Okabe-Ito 色盲安全）
    └── GC_COLORS / GC_LABELS         api_overhead 四层颜色
```

常用调参示例：

```python
# 增加迭代次数，降低方差
BENCH_ITERATIONS = 10

# 只跑部分 scenario
SCENARIOS = {"random_access": True, "window_sample": False,
             "time_range": True,   "multi_fusion": False}

# 加一个新的数据规模
SCALE_CONFIGS["xlarge"] = {"num_devices": 200, "num_fields": 8, "points_per_device": 200_000}
```

---

## 实验说明

### `scale_benchmark` — 性能随数据量的变化

**研究问题：** 数据量增大时，三个框架的查询延迟如何演变？

数据布局：每个 scale 按时间切分为 `NUM_SHARDS`（默认 5）个文件，模拟 IoT 采集中"每天一个文件"的常见模式。

| Scale  | 设备数 | 字段数 | 每设备数据点 | 总行数 |
|--------|--------|--------|------------|--------|
| small  | 5      | 3      | 1 K        | 5 K    |
| medium | 10     | 5      | 10 K       | 100 K  |
| large  | 50     | 5      | 50 K       | 2.5 M  |

每个 scale 跑四个 scenario（可在 `config.py` 的 `SCENARIOS` 开关控制）：

| # | Scenario | 模拟的 ML 场景 |
|---|----------|--------------|
| 1 | `random_access`  | DataLoader shuffle=True，随机读 200 个独立数据点 |
| 2 | `window_sample`  | LSTM/Transformer 窗口采样，窗口故意跨 shard 边界 |
| 3 | `time_range`     | 推理时查询"最近 N 分钟"，测 1%/10%/50% 选择率 |
| 4 | `multi_fusion`   | 多传感器融合，含同设备多字段 & 跨设备时间对齐两个子案例 |

---

### `file_count_scaling` — 性能随文件数的变化

**研究问题：** 文件数从 1 增至 100，各框架延迟如何增长？

布局：每个文件恰好 1 台设备，每设备数据量固定，总数据量随文件数线性增长。这样孤立出框架的**文件管理开销**，与 scale_benchmark 的数据量因素解耦。

跑同样的四个 scenario，x 轴为文件数（`FILE_COUNT_LIST` 控制，默认 1, 10, 20, …, 100）。

---

### `api_overhead` — TsFileDataFrame 封装层开销

**研究问题：** TsFileDataFrame 相比原生 TsFile API，额外开销是多少？

在**单个 shard 文件**上对比四个访问层：

| 层 | 实现 | 含义 |
|---|------|------|
| L0 no-TAG | 原生 C++ 批读 API，读全部设备 | TsFile I/O 的下界 |
| L0 w/ TAG | 原生 API + PyArrow `pc.equal` 过滤 | 加上 Python 侧 tag 过滤成本 |
| L2 DataFrame | `TsFileDataFrame.loc[...]` | 完整封装层（元数据管理 + 对齐） |
| Parquet | `pq.read_table` with predicate pushdown | 成熟列式格式基准线 |

三个子场景：
- 时间范围查询（10% / 50% / 100% 选择率）
- 多字段查询（2 字段 / 5 字段，10% 行）
- 随机点访问（100 个独立点）

---

## 完整文件结构

```
exp/
│
├── config.py                      ← 唯一调参入口
├── run.py                         ← 统一 CLI
├── plot_results.py                ← 从 JSON 重绘，不重跑基准
│
├── core/
│   ├── types.py                   BenchResult 数据类 + measure() 计时函数
│   └── io.py                      JSON 序列化/反序列化（含 _meta 溯源信息）
│
├── data/
│   └── generate.py                合成数据生成（TsFile + Parquet）+ 正确性验证
│
├── experiments/
│   │
│   ├── scale_benchmark.py         orchestrator：数据准备 → 调 scenarios → 汇总结果
│   │
│   ├── scenarios/                 每个 scenario 一个文件，独立可读可测
│   │   ├── random_access.py       DataLoader 随机点采样
│   │   ├── window_sample.py       跨 shard 窗口采样
│   │   ├── time_range.py          推理时间范围查询
│   │   └── multi_fusion.py        多传感器融合（同设备 + 跨设备）
│   │
│   ├── file_count_scaling.py      文件数缩放实验（orchestrator + bench 一体）
│   └── api_overhead.py            封装层开销实验（orchestrator + bench 一体）
│
├── report/
│   └── tables.py                  控制台表格输出（print_scale_benchmark 等）
│
├── plot/
│   └── figures.py                 matplotlib 图表（300 DPI, PDF+PNG, 误差棒）
│
└── results/
    ├── .gitignore                 gitignore data/ 和 figures/
    ├── json/                      保存的计时结果（建议 git 提交）
    ├── data/                      生成的 TsFile/Parquet 分片（gitignored）
    └── figures/                   图表文件（gitignored）
```

---

## CLI 参数说明

### `run.py`

```
python exp/run.py <experiment> [options]

experiment:
  scale_benchmark      性能 vs 数据量
  file_count_scaling   性能 vs 文件数
  api_overhead         封装层开销
  all                  顺序跑以上三个

通用参数:
  --iterations N       覆盖 config.py 的 BENCH_ITERATIONS（默认 5）
  --plot               运行后保存图表
  --skip-bench         跳过计时，直接加载最新 JSON 重绘（需配合 --plot）
  --data-dir PATH      覆盖 DATA_DIR
  --results-dir PATH   覆盖 JSON_DIR
  --figures-dir PATH   覆盖 FIGURES_DIR

scale_benchmark / api_overhead 专用:
  --scales {small,medium,large} [...]   指定运行哪些 scale（默认 small）

file_count_scaling 专用:
  --fc-scale {small,medium,large}       每设备的数据规模（默认 medium）

all 专用:
  --scales + --fc-scale 同时可用
```

### `plot_results.py`

```
python exp/plot_results.py [options]

  --experiment {scale_benchmark,file_count_scaling,api_overhead,all}
                       指定重绘哪个实验（默认 all）
  --list               列出 results/json/ 下所有已保存文件（按时间倒序）
  --results-dir PATH   JSON 目录（默认 JSON_DIR）
  --figures-dir PATH   图表输出目录（默认 FIGURES_DIR）
```

---

## 结果 JSON 格式

```json
{
  "_meta": {
    "saved_at": "2026-01-28T12:00:00+00:00",
    "git_sha": "abc1234",
    "python": "3.10.x",
    "platform": "Linux-...",
    "experiment": "scale_benchmark",
    "scales": ["small", "medium", "large"],
    "iterations": 5
  },
  "data": {
    "small": {
      "random_access": {
        "tsfile": {"__bench__": true, "name": "TsFileDataFrame", "times": [0.066, 0.065, ...]},
        "arrow":  {"__bench__": true, "name": "PyArrow Dataset",  "times": [0.091, 0.092, ...]},
        "hf":     {"__bench__": true, "name": "HF Dataset",       "times": [0.006, 0.006, ...]},
        "num_queries": 200
      }
    }
  }
}
```

`__bench__: true` 是 `BenchResult` 的序列化标记，`load_results()` 凭此自动还原为对象。每次 `save_results()` 都记录 git sha，确保结果可溯源。
