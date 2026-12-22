# Paper-v14 冻结与复现说明

## 1. 冻结对象

本仓库把当前论文使用的历史实验包固定标记为 **paper-v14-frozen**：

| 项目 | 冻结值 |
|---|---|
| 主结果目录 | `journal_results/e5-final-v13-all-results-v1/` |
| 源码基线 commit | `a5e9220` |
| protocol version | `paper-final-v12-b2-medium700-1000ep` |
| profile version | `e5-official-v14-weighted-no-slowdown-d3qn-8x5` |
| training episodes | 1000 |
| training seed | 1 |
| Low | `[42,57,25,34,44,23,39,36]` |
| Medium | `[92,97,108,94,80,71,75,83]` |
| High | `[102,108,147,138,132,118,127,128]` |

历史目录名中的 `v13` 与 profile version 中的 `v14` 是早期版本命名遗留；
本次冻结以后统一以 `paper-v14-frozen` 标识当前论文结果，不再修改该目录内容。

## 2. 已保存内容

压缩归档位于：

```text
journal_results/v14-reproducibility-manifest/
```

### E5 最终结果

`e5-final-v13-all-results-v1` 中保存了：

- 16 个学习型 `actor_eval_best` 模型（含 SA-D3QN 修复前 episode50 副本）；
- 全部 `run_config.json`、`metrics.json`、`eval_history.json`；
- `training_history.npz` 与 `trajectory.npz`；
- MCO-A* 配置、指标、路径和重跑日志；
- 最终表格汇总、全部论文图件与 figure manifest；
- 训练 stdout 日志与 SA 修复报告。

### E1 / E2

`e1-fixed-priga-v13-results-v1` 与
`e2-ca-td3-inspection-orders-v1` 的 actor/config/metric/trajectory、
summary、orders 已随仓库保存。

### E3 A2G Blind 消融

原始目录约 129 MB。压缩归档中保存：

- 3 个 A2G-blind `eval_best` actor；
- 3 组 run config、eval history、training history；
- aware-vs-blind 对比汇总和运行 manifest。

### QoS 扫描

完整原始目录约 6 GB，包含大量中间 actor/critic checkpoint 和 TensorBoard
events，不适合进入 Git。压缩归档中保存：

- `Q={2,4,6,8,10}` × `{low,medium,high}` 共 15 个
  `actor_eval_best`；
- 15 组 run config、eval history、training history；
- `scan_manifest.json`、`scan_summary.csv/json`。

原始大目录仍保留在本机；其路径、保留内容和排除内容均写入
`manifest.json` 的 `excluded_large_raw_directories`。

### 概率加权重算

`probability-weighted-contiguous-outage-replay-v1` 中的 E1/E2/E5/A2G/QoS
重放汇总 PRIGA 审计结果已随仓库保存。

## 3. 校验清单

[manifest.json](/Users/ganruijie.1/grj/Single_UAV_final_mac/journal_results/v14-reproducibility-manifest/manifest.json)
包含：

- 124 个 E5 核心文件的 SHA-256、大小和路径；
- 16 个 E3 compact 资产及 SHA-256；
- 63 个 QoS compact 资产及 SHA-256；
- 13 个跨实验最终汇总文件及 SHA-256；
- `a5e9220` 下 10 个核心源码文件的 Git blob SHA-256；
- 大目录排除说明和复现命令。

重新生成清单：

```bash
python3 build_v14_reproducibility_manifest.py
```

## 4. 复现方式

### 查看冻结源码

```bash
git checkout a5e9220
```

### 重放 v14 actor 到概率加权 World

```bash
python3 run_weighted_contiguous_outage_replay.py \
  --output-root journal_results/v14-reproduced-probability-weighted \
  --mode actor
```

该命令不重训，只确定性加载归档的 eval-best actor。

### 运行测试

```bash
python3 -m pytest -q
```

## 5. v14 与 v15 隔离

下一轮配置放在 side-by-side 模块：

- `simulation_protocol_v15.py`
- `final_launch_profiles_v15.py`
- `V15_NEXT_PROTOCOL_PLAN.md`

v15 不会修改 v14 的全局 `PROTOCOL` 与 profile 常量。以后正式启动 v15 时，
将使用独立输出根目录和重新生成的 order cache，不能覆盖 v14 结果目录。
