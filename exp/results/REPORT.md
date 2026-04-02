# TsFileDataFrame Benchmark Report

**日期：** YYYY-MM-DD
**Git SHA：** `xxxxxxx`
**环境：** Python 3.x | PyArrow x.x | PyTorch x.x | GPU: A100 80GB
**迭代次数：** N（warmup=1）
**分片模式：** time / device

---

## 数据规模

| Scale  | 设备数 | 字段数 | 每设备点数 | 总行数  | 文件数 |
|--------|--------|--------|-----------|--------|--------|
| small  | 5      | 3      | 1,000     | 5 K    | 5      |
| medium | 10     | 5      | 10,000    | 100 K  | 5      |
| large  | 50     | 5      | 50,000    | 2.5 M  | 5      |

---

## A. scale_benchmark — 延迟 vs 数据量

> 研究问题：数据量增大时各框架查询延迟如何演变？
>
> 运行命令：`python exp/run.py scale_benchmark --scales small medium large --shard-mode time --plot`

### A1. random_access（200 点随机采样）

| Scale  | TsFile (ms)     | PyArrow Parquet | PyArrow Arrow | HF Parquet | HF Arrow |
|--------|----------------|----------------|--------------|-----------|---------|
| small  | X.XX ± X.XX    |                |              |           |         |
| medium |                |                |              |           |         |
| large  |                |                |              |           |         |

### A2. window_sample（跨 shard 窗口）

| Scale  | Window | TsFile (ms) | PyArrow Parquet | PyArrow Arrow | HF Parquet |
|--------|--------|------------|----------------|--------------|-----------|
| small  | 64     |            |                |              |           |
| small  | 256    |            |                |              |           |
| small  | 1024   |            |                |              |           |
| medium | 64     |            |                |              |           |
| medium | 256    |            |                |              |           |
| medium | 1024   |            |                |              |           |
| large  | 64     |            |                |              |           |
| large  | 256    |            |                |              |           |
| large  | 1024   |            |                |              |           |

### A3. time_range（1% / 10% / 50% 选择率）

| Scale  | Selectivity | TsFile (ms) | PyArrow Parquet | PyArrow Arrow | HF Parquet | HF Arrow |
|--------|------------|------------|----------------|--------------|-----------|---------|
| small  | 1%         |            |                |              |           |         |
| small  | 10%        |            |                |              |           |         |
| small  | 50%        |            |                |              |           |         |
| medium | 1%         |            |                |              |           |         |
| medium | 10%        |            |                |              |           |         |
| medium | 50%        |            |                |              |           |         |
| large  | 1%         |            |                |              |           |         |
| large  | 10%        |            |                |              |           |         |
| large  | 50%        |            |                |              |           |         |

### A4. multi_fusion（多传感器融合）

| Scale  | Sub-case     | TsFile (ms) | PyArrow Parquet | PyArrow Arrow | HF Parquet | HF Arrow |
|--------|-------------|------------|----------------|--------------|-----------|---------|
| small  | same-device  |            |                |              |           |         |
| small  | cross-device |            |                |              |           |         |
| medium | same-device  |            |                |              |           |         |
| medium | cross-device |            |                |              |           |         |
| large  | same-device  |            |                |              |           |         |
| large  | cross-device |            |                |              |           |         |

**Key findings：**
- TsFile 在 random_access 场景相比 PyArrow 的加速比：TODO
- 随数据量增大的延迟增长规律（线性/次线性/超线性）：TODO

---

## B. file_count_scaling — 延迟 vs 文件数

> 研究问题：文件数 1→100 时框架文件管理开销如何增长？
>
> 运行命令：`python exp/run.py file_count_scaling --fc-scale medium --plot`

| 文件数 | TsFile random_access | PyArrow Parquet | PyArrow Arrow | HF Parquet | TsFile time_range | PyArrow time_range |
|-------|---------------------|----------------|--------------|-----------|------------------|--------------------|
| 1     |                     |                |              |           |                  |                    |
| 10    |                     |                |              |           |                  |                    |
| 20    |                     |                |              |           |                  |                    |
| 50    |                     |                |              |           |                  |                    |
| 100   |                     |                |              |           |                  |                    |

**Key findings：**
- 文件数增长时各框架的延迟增长斜率对比：TODO

---

## C. api_overhead — 封装层开销

> 研究问题：TsFileDataFrame 封装层相比原生 L0 API 额外开销几何？
>
> 运行命令：`python exp/run.py api_overhead --scales medium large --plot`

### C1. time_range（10% / 50% / 100% 选择率）

| Scale  | Selectivity | L0 no-TAG (ms) | L0 w/ TAG | L2 DataFrame | Parquet |
|--------|------------|---------------|----------|-------------|--------|
| medium | 10%        |               |          |             |        |
| medium | 50%        |               |          |             |        |
| medium | 100%       |               |          |             |        |
| large  | 10%        |               |          |             |        |
| large  | 50%        |               |          |             |        |
| large  | 100%       |               |          |             |        |

### C2. multi_field（2 字段 / 5 字段，10% 行）

| Scale  | n_fields | L0 no-TAG (ms) | L0 w/ TAG | L2 DataFrame | Parquet |
|--------|---------|---------------|----------|-------------|--------|
| medium | 2       |               |          |             |        |
| medium | 5       |               |          |             |        |
| large  | 2       |               |          |             |        |
| large  | 5       |               |          |             |        |

### C3. random_access（100 个独立点）

| Scale  | L0 w/ TAG (ms) | L2 DataFrame | Parquet |
|--------|---------------|-------------|--------|
| medium |               |             |        |
| large  |               |             |        |

**Key findings：**
- L2 封装层相对 L0 w/ TAG 的开销比：TODO（时间范围查询）
- 元数据管理 + NaN 对齐在总延迟中的占比估计：TODO

---

## D. training_benchmark — 端到端训练 epoch

> 研究问题：TsFile vs Parquet vs Arrow IPC 在 PyTorch 训练中的数据加载吞吐差异？
>
> 配置：window_size=120, stride=60, batch_size=32, lr=1e-3
>
> 运行命令：`python exp/run.py training_benchmark --scales small medium large --plot`

### D1. 数据加载时间（DataLoader 迭代一 epoch，单位 s）

| Scale  | TsFile CPU | PyArrow Parquet CPU | PyArrow Arrow CPU | TsFile GPU | PyArrow Parquet GPU | PyArrow Arrow GPU |
|--------|-----------|--------------------|--------------------|-----------|--------------------|--------------------|
| small  |           |                    |                    |           |                    |                    |
| medium |           |                    |                    |           |                    |                    |
| large  |           |                    |                    |           |                    |                    |

### D2. 完整训练 epoch 时间（数据加载 + forward + backward + step，单位 s）

| Scale  | TsFile CPU | PyArrow Parquet CPU | PyArrow Arrow CPU | TsFile GPU | PyArrow Parquet GPU | PyArrow Arrow GPU |
|--------|-----------|--------------------|--------------------|-----------|--------------------|--------------------|
| small  |           |                    |                    |           |                    |                    |
| medium |           |                    |                    |           |                    |                    |
| large  |           |                    |                    |           |                    |                    |

### D3. 每 scale 的窗口数

| Scale  | num_windows (TsFile) | num_windows (PyArrow Parquet) | num_windows (PyArrow Arrow) |
|--------|---------------------|------------------------------|----------------------------|
| small  |                     |                              |                            |
| medium |                     |                              |                            |
| large  |                     |                              |                            |

**Key findings：**
- I/O 成为训练瓶颈的临界数据规模：TODO
- GPU 利用率是否因数据加载成为瓶颈：TODO

---

## E. file_size — 磁盘存储对比

> 运行命令：`python exp/run.py file_size --scales small medium large --plot`

| Scale  | TsFile (MiB) | Parquet (MiB) | Arrow IPC (MiB) | 总行数  | 总 cells | TsFile B/cell | Parquet B/cell | Arrow B/cell |
|--------|-------------|--------------|----------------|--------|---------|--------------|---------------|-------------|
| small  |             |              |                | 5 K    |         |              |               |             |
| medium |             |              |                | 100 K  |         |              |               |             |
| large  |             |              |                | 2.5 M  |         |              |               |             |

**Key findings：**
- TsFile 压缩率相比 Parquet / Arrow IPC：TODO

---

## 综合结论

| 使用场景 | 推荐格式 | 理由 |
|---------|---------|------|
| 随机点访问（DataLoader shuffle） | | |
| 时间范围查询（推理） | | |
| 多传感器融合 | | |
| 训练吞吐（大规模） | | |
| 磁盘存储 | | |
| 多文件管理（>50 文件） | | |

---

## 已有结果文件（exp/results/json/）

| 文件名 | 实验 | 分片模式 | Scale |
|--------|------|---------|-------|
| `scale_benchmark_time_large_20260330_121418.json`     | A | time   | large |
| `scale_benchmark_device_large_20260330_122719.json`   | A | device | large |
| `scale_benchmark_device_large_20260330_142252.json`   | A | device | large |
| `api_overhead_time_large_20260330_123242.json`        | C | time   | large |
| `api_overhead_device_large_20260330_123255.json`      | C | device | large |
| `api_overhead_device_large_20260330_161016.json`      | C | device | large |
| `file_count_scaling_device_large_20260330_133038.json`| B | device | large |
| `file_size_time_large_20260330_123233.json`           | E | time   | large |
| `file_size_device_large_20260330_123235.json`         | E | device | large |

从已有 JSON 重绘（不重跑基准）：

```bash
python exp/plot_results.py --experiment all
```

---

## 重现命令

```bash
cd /path/to/IoTDB-AI

# 快速验证（small，约 2 分钟）
python exp/run.py all --scales small --iterations 3 --plot

# 论文级（含 training_benchmark，A100 上约 30-60 分钟）
python exp/run.py scale_benchmark    --scales small medium large --shard-mode device --plot
python exp/run.py file_count_scaling --fc-scale medium --plot
python exp/run.py api_overhead       --scales medium large --plot
python exp/run.py training_benchmark --scales small medium large --plot
python exp/run.py file_size          --scales small medium large --plot

# 调完画图代码后重绘（< 5 秒）
python exp/plot_results.py --experiment all
```
