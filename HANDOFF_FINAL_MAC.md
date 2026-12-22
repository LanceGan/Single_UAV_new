# Single_UAV_final_mac 开发交接文档

> 交接日期：2026-12-19；最近更新：2026-12-20
> 代码仓：`/Users/ganruijie.1/grj/Single_UAV_final_mac`  
> 当前分支：`feat/final-mac`  
> 远端：`origin feat/final-mac`（`git@github.com:LanceGan/Single_UAV_new.git`）  
> 交接基线提交：`e3c5de2`（`figures: clarify QoS violation legend and peak outage label`）  
> 该提交为交接时本地与远端一致的最后一个功能/结果提交；本交接文档随后单独提交。

## 1. 接手前必须知道的事项

1. **不要在 `/Users/ganruijie.1/grj/Single_UAV_new` 中继续开发。**
   当前论文最终版代码、正式结果和图表均在
   `/Users/ganruijie.1/grj/Single_UAV_final_mac`。
2. **论文仓未经明确授权不得修改。**
   当前论文文件为
   `/Users/ganruijie.1/grj/P3-13ye-gpt/DRM_HO_final13.tex`。
   之前的论文一致性核对均未修改该文件。
3. **不要使用 `git add .`。**
   工作区有大量故意保留在本地的权重、日志、旧实验、诊断覆盖图和缓存。
   只提交明确列入白名单的代码、测试、最终结果和 QA JSON。
4. **不要删除或提交旧的 `b10` 地图改动。**
   当前已跟踪但未提交的两个修改文件属于旧地图集合：
   - `results/radio_maps_v6_b10/RadioMap_A2G.pdf`
   - `results/radio_maps_v6_b10/RadioMap_G2A.pdf`

## 2. 当前冻结实验协议

权威配置来自 `simulation_protocol.py`：

- 协议版本：`paper-final-v12-b2-medium700-1000ep`
- 地图目录：`results/radio_maps_v6_b2_dense`
- 区域：\(2000\times2000~\mathrm{m}\)，网格分辨率 5 m
- 小区/扇区：4 个 GBS，共 12 个扇区
- 巡检点：8 个，起点与终点固定
- 控制时隙：\(\Delta t=0.1~\mathrm{s}\)
- 最大速度：20 m/s
- 最大步数：10000（物理时长上限 1000 s）
- 停车/到达半径：10 m，`arrival_mode=endpoint`
- 带宽：2 MHz
- 上行数据单位：MB
- QoS 约束：最长连续 G2A 中断时间 \(C_{\max}\le 5~\mathrm{s}\)
- G2A 中断阈值：\(P_{\mathrm{out}}\ge0.5\)
- 连续中断的最终 World 口径（2026-12-20 起）：
  - 若 \(P_{\mathrm{out}}\ge0.5\)，当前连续中断增加
    \(P_{\mathrm{out}}\Delta t\)；
  - 否则清零；
  - 记录整段任务中的最大概率加权连续值；
  - 原二值“整时隙计入”结果保留在历史归档目录中，没有覆盖。

三个数据档位：

```text
low    = [42, 57, 25, 34, 44, 23, 39, 36]    # 300 MB
medium = [92, 97, 108, 94, 80, 71, 75, 83]   # 700 MB
high   = [102, 108, 147, 138, 132, 118, 127, 128]  # 1000 MB
```

PRIGA 最终输出顺序在三档下均为：

```text
[1, 8, 6, 5, 3, 2, 7, 4]
```

PRIGA 最终配置：

- 种群规模：50
- 代数：500
- 父代候选数：10
- 父代选择：从完整排序种群按逆秩概率无放回抽取
- 交叉：两点排列交叉
- 变异：区段反转，概率 0.05
- 每代仅保留一个 best-so-far
- 方案二时间项：分段执行时间与上传时延权重均为 1
- 旧上传参考速率 5 MB/s 仅保留用于历史对照，不再参与正式目标
- 无 exact enumeration fallback；距离 TSP 枚举仅用于计算归一化参考值
- PRIGA 的路线级连续中断代理已改为概率加权连续段；每条参考边使用真实
  采样间隔 \(T_{ij}/N_{ij}\)，并在跨越巡检点时保持前缀/后缀连续性。
  当前三档重新求解后顺序仍为 `[1, 8, 6, 5, 3, 2, 7, 4]`，参考路线概率
  加权峰值为约 2.893 s。

## 3. 最终结果和交付目录

### 3.1 正式 E5 六算法总包

`journal_results/e5-final-v13-all-results-v1/`

- `summary.json`
- `final_figure_manifest.json`（当前状态 `PASS`，共 39 张 PDF）
- 最终图：
  - `figures/final_plot_v1/trajectories/`：12 张 E5 G2A/A2G 轨迹图
  - `figures/final_plot_v1/timeseries/`：21 张 E5 时序/相图
  - `figures/final_plot_v1/qos_scan/`：3 张 QoS 扫描图
  - `source_data/final_plot_v1/`
  - `qa/final_plot_v1/`

DRM-HO 三档最终指标：

| 档位 | \(T\) | \(\tau\) | \(T+\tau\) | \(T_{\mathrm{out}}^{\mathrm{peak}}\) | 巡检 | 上传 | QoS |
|---|---:|---:|---:|---:|---:|---:|---|
| Low | 541.3 | 111.8 | 653.1 | 4.4 | 8/8 | 300/300 MB | 通过 |
| Medium | 609.6 | 251.7 | 861.3 | 5.0 | 8/8 | 700/700 MB | 通过 |
| High | 683.1 | 370.6 | 1053.7 | 5.0 | 8/8 | 1000/1000 MB | 通过 |

### 3.2 E1 固定 PRIGA 顺序的轨迹算法对比

`journal_results/e1-fixed-priga-v13-results-v1/`

- `summary.json` / `summary.csv`
- `runs/{ca_td3,mco_astar,capud_ppo,eega_td3,sa_d3qn}/{low,medium,high}/`
- 3 张轨迹图位于 `figures/`

### 3.3 E2 巡检顺序对比

`journal_results/e2-ca-td3-inspection-orders-v1/`

- `summary.json` / `summary.csv`
- 固定 CA-TD3 执行器对比 PRIGA、MCO-A*、EEGA-TD3、SA-D3QN

### 3.4 E3 A2G 消融

`journal_results/e5-v25-drm-a2g-blind-ablation-short-100ep-v1/`

- `aware_vs_blind_comparison.json` / `.csv`
- `figures/e3_a2g_trajectories_v5_panel_{a,b,c}.{pdf,svg,png,tiff}`

A2G-aware 采用最终 v13 DRM-HO；A2G-blind 是 100-episode 短消融结果。

### 3.5 QoS 扫描

汇总：

- `journal_results/e5-v26-drm-qos-scan-v13-1000ep-v1/scan_summary.{csv,json}`
- `scan_manifest.json`

绘图与数据：

- `journal_results/e5-final-v13-all-results-v1/figures/final_plot_v1/qos_scan/e5_qos_scan_task_time.*`
- `.../e5_qos_scan_transmission_delay.*`
- `.../e5_qos_scan_outage_peak.*`
- `.../source_data/final_plot_v1/e5_qos_scan_plot_data.{csv,npz}`

QoS 扫描图当前规范：

- 无图内标题
- 无背景虚线
- 横轴：`Maximum allowable continuous outage time (s)`
- 纵轴：
  - `Mission Completion Time (s)`
  - `Transmission Delay (s)`
  - `Peak continuous G2A outage time (s)`
- 图例档位：Unicode 上标形式 `Iˡᵒʷ / Iᵐᵉᵈⁱᵘᵐ / Iʰⁱᵍʰ`
- 不可行标记图例：`QoS violation`
- 图例必须在坐标区内部右上角，不得越出坐标框

### 3.6 概率加权连续中断的无重训重算

`journal_results/probability-weighted-contiguous-outage-replay-v1/`

- `existing_trace_recompute/`：57 条已有轨迹保持路径不变，仅按概率加权
  连续段公式重算连续中断和 QoS；
- `eval_best_actor_replay/`：54 个保留的 eval-best actor 场景在新 World
  状态下确定性重放，不进行任何训练；
- `summary/combined_summary.json`、`combined_*.csv/json`：E5、E1、E2、
  A2G 消融和 QoS 扫描的新旧对照汇总；
- `summary/priga_recompute.{json,csv}`：PRIGA 新代理的三档结果；
- `summary/priga_verification.json`：全部 40320 个排列的离线穷举审计和
  多随机种子/高代数扫描结果。

两套结果必须区分：旧轨迹直接重算保持路径不变，因此同一路径上的概率加权
峰值必不大于二值峰值；旧 actor 重放时，actor 观测到的连续中断状态已经改变，
所以其动作和轨迹可能与旧轨迹不同，新峰值也可能高于旧二值峰值。

本次没有修改论文，也没有重新训练任何模型。原二值口径代码、actor 与结果均
作为历史对照保留；当前 `World.py` 与 `final_sequences.py` 默认使用概率加权
连续中断。完整回归测试为 577 passed, 14 skipped。

后续冻结 profile 已更新为
`e5-official-v14-weighted-no-slowdown-d3qn-8x5`：

- DRM-HO 取消“上传紧张时把正常 10 m/s 下限放宽到 5 m/s”的动作侧规则，
  但保留 A2G upload-margin 奖励；
- 正式 SA-D3QN 的 33 个唯一动作改为
  `hover (0 m/s) + 8 个绝对航向 × {5,10,15,20} m/s`（航向间隔 45°）；
- 旧 33 动作 `hover + 16 航向 × {10,20} m/s` 仅作为 legacy schema 保留，
  用于历史 checkpoint 回放；新训练产生的 checkpoint 必须按新 schema 重新训练。

PRIGA 已切换为统一的方案二时间尺度：每条参考边使用
`(max(flight_time, upload_delay) + upload_delay) / T_ref`，其中上传时延
由出发点载荷除以起点之后的后 \(N_{ij}\) 个 A2G 采样点平均速率得到；
G2A 项仍是整条路线拼接后的概率加权连续中断峰值除以 5 s。旧版的上传归一化
参考量只作为历史诊断字段保留，不再参与正式目标。三档 `300/700/1000 MB`
官方数据保持不变，离线 40320 排列穷举确认 `[1,8,6,5,3,2,7,4]` 仍是
唯一全局最优解，对应目标值为 `2.031475 / 2.480925 / 3.005064`。
正式配置继续保持 `population=50`、`generations=500`、`seed=1`。

## 4. 最终图稿与代码规范

当前主要绘图脚本：

- `plot_final_v13_trajectories.py`
- `plot_final_v13_timeseries.py`
- `plot_final_v13_qos_scan.py`
- `plot_e3_a2g_ablation_current.py`
- `build_final_v13_figure_manifest.py`
- `manuscript_labels.py`

用户已确定的统一规范：

1. 最终图不显示图内标题。
2. 基线图例名称：
   - MCO-A* → `Algorithm in [32]`
   - EEGA-TD3 → `Algorithm in [33]`
   - CAPUD → `Algorithm in [34]`
   - SA-D3QN → `Algorithm in [35]`
   - `DRM-HO` 与 `Distance-TSP + CA-TD3` 保持原名
3. `rate_vs_delay` 和 `outage_phase` 不显示 Distance-TSP。
4. 图例统一放在坐标区内部右上角，并保持紧凑。
5. 减少图片四周空白，保留四边框，取消背景网格。
6. PDF/SVG/PNG/TIFF 均需高清导出。
7. 每张修改后的图必须运行：
   - 字号审计（最小 5 pt）
   - PDF 碰撞审计
   - panel alignment
   - 更新 `final_figure_manifest.json`

最近完成的提交：

```text
e3c5de2 figures: clarify QoS violation legend and peak outage label
9d4173f figures: keep QoS legends inside plot area
32b361e figures: simplify QoS labels and remove reference lines
5edb4fd figures: annotate QoS sweep and add peak outage plot
b232355 figures: standardize manuscript labels and remove titles
0b8c0cf finalize: archive v13 results and analysis code
```

## 5. 当前最重要的未决问题：MCO-A*

> 2026-12-20 更新：最终 World 已改为概率加权连续段，与 MCO-A* 的
> `paper_average=True` 搜索模型在口径上更接近。以下 5.1–5.5 记录的是
> 改动前的历史审计结论，旧结果仍保留；新的无重训重放见 3.6。

### 5.1 现状

当前 final 适配在 [mco_astar.py](mco_astar.py) 中：

- 使用 `paper_average=True`
- 10 m 八邻域网格
- 0.5 s 中断分桶
- 按边端点平均中断概率累加 `p_avg * edge_time`

但最终 World 回放采用二值规则：

- \(P_{\mathrm{out}}\ge0.5\) 时增加完整 0.1 s

同时，[run_final_mco.py](run_final_mco.py) 的配置名写成了
`final-hard-qos-binary-outage-state`，与实际 `paper_average=True`
不一致。

### 5.2 观察到的结果

E1 Low/Medium 中：

- MCO-A* A* 内部估算的全局峰值约 3.964 s；
- 最终 World 二值回放得到 `max_continuous_outage_s=6.6 s`；
- 因此 Table II 显示 Low/Medium 为 \(6.6~\mathrm{s}\) 且 QoS 违约。
- High 档完成 8/8 巡检，但只上传 966.6/1000 MB，因此表中记为
  `Infeasible`。

### 5.3 已做的纯内存诊断

未修改任何文件。将同一个 PRIGA 顺序下的搜索器切换为
`paper_average=False`（2 m / 0.1 s 二值状态）后，Low 档得到：

```text
T = 422.1 s
tau = 115.6 s
C_max = 4.6 s
mission_complete = True
qos_feasible = True
```

这证明问题主要不是搜索预算或 A* 找不到路径，而是搜索中断模型与最终
World 评测模型不一致。

### 5.4 另一个移植差异

原始 `cao_mcoa.py`：

- 核心只是 `plan_leg(start, target)` 两点间逐段 A*；
- `precompute_all_pairs()` 逐点对调用 `plan_leg()`；
- `plan_closed_route()` 把逐段结果拼接；
- 原版每段会计算真实起点到最近网格节点的一段初始中断。

当前 final 适配：

- 一次任务执行 9 次 A* 搜索（起点到第 1 点、点间 7 段、最后到终点）；
- 会携带上一段结束时的连续中断状态；
- 但未计算真实当前位置到最近网格节点之间的初始中断转移。

### 5.5 下一步需要用户确认

二选一：

1. **统一到最终二值中断定义（推荐用于公平对比）**：
   - final 模式关闭 `paper_average`；
   - 使用 2 m / 0.1 s 精确连续中断状态；
   - 去掉 0.5 s 分桶；
   - 补上当前位置到网格节点的初始中断；
   - 修正 profile/audit 字段；
   - 重跑 MCO-A* E1/E2、Table II 和相关图。
2. **严格保留 Cao 原始 `paper_average`**：
   - 不改搜索代码；
   - 论文必须明确说明 MCO-A* 内部使用概率加权平均中断模型，
     Table II 使用统一二值评测，因此其解析约束与最终评测约束不等价。
   - 不能声称 MCO-A* 的 5 s 内部约束与 Table II 的 5 s 约束完全相同。

## 6. 当前未决问题：Average Uplink Rate 口径

当前表格中的 `Average Uplink rate` 来自：

```python
np.mean(trace["data_rate_mb_s"])
```

即确定性回放中，每个 0.1 s 轨迹样本（包括 `t=0` 的初始 0 值样本，以及
无待传数据的时隙）的算术平均。它不是：

- `uploaded_mb / transmission_delay_s`
- 也不是只统计上传活跃时隙的 `upload_active_mean_rate_mb_s`

代码位置：

- `run_e1_fixed_priga.py::_trajectory_mean_rate`
- `evaluate_policy.py:771,836,904`
- `World.py:822-869`

用户曾询问如果改为 `uploaded_mb / tau_total` 后的值，但**尚未决定是否修改
代码或论文表**。

若决定改为 `M_up / tau`，需要同步更新：

- 三张结果表中的 Average Uplink rate；
- 正文中 Low 档 CA-TD3 与 SA-D3QN“均约 2.703 MB/s”的句子；
- A2G 消融正文的提升百分比；
- 指标定义。

此外，当前 `aware_vs_blind_comparison.json` 中 A2G-blind Medium 为
\(T=527.2\)、\(\tau=258.5\)、\(T+\tau=785.7\)，而论文 A2G 表中仍写
\(902.4\)，该处也需用户确认以哪份结果为准。

## 7. 论文一致性核对状态（只读）

已核对但未修改论文。主要不一致项：

### PRIGA

- 论文仍使用概率加权累计中断暴露、未归一化可加边权和标准 ATSP 描述；
- 最终代码使用三项归一化、权重均 1、路线级最大连续中断
  \(C_{\max}^{\mathrm{ref}}\) 的非可加目标；
- 论文种群规模 25，代码为 50；
- 论文说 top 20% 父代池，代码是从完整排序种群抽取 10 个候选父代；
- 论文多处称 `optimal inspection sequence`，代码是 heuristic
  best-so-far，无 exact fallback；
- 三档最终 PRIGA 顺序相同，不能声称实际顺序随载荷自适应变化。

### CA-TD3

- 最终 DRM-HO profile 为 `drm_ho_no_lookahead_guidance`：
  - `variant=baseline`
  - `state_dim=8`
  - `map_neighborhood_steps=1`
  - 最终 actor 第一层权重为 `(256, 8)`
- 论文仍详细描述 local RM lookahead，并将其加入状态；
- 最终连续中断代码是二值全 0.1 s 累加，论文仍写
  \(P_{\mathrm{out}}\Delta t\)；
- 奖励公式、动作残差 ±30°、10 m/s 速度下限、A2G 上传不足时 5 m/s
  减速以及 10 m 验收半径均未在论文中完整说明；
- 最终 A2G 实际上传使用 Rician/Rayleigh 瞬时衰落和瞬时最优扇区，
  论文正文仍主要按地图平均 SNR 选址。

用户此前要求先暂不处理 CA-TD3 的论文修改，只处理 PRIGA 核对清单。

## 8. 验证命令

完整测试：

```bash
cd /Users/ganruijie.1/grj/Single_UAV_final_mac
python3 -m pytest -q
```

最近结果：`556 passed, 14 skipped`。

重建最终图清单：

```bash
python3 build_final_v13_figure_manifest.py
```

最近结果：`status=PASS`, `figure_count=39`, `e5_qos_scan=3`。

重绘 QoS 图：

```bash
python3 plot_final_v13_qos_scan.py
```

静态/导出审计脚本位于：

```text
/Users/ganruijie.1/.codex/skills/nature-figure/scripts/
```

通常需运行：

```bash
validate_figure.py
audit_pdf_text.py
audit_figure_collisions.py
audit_panel_alignment.py
```

## 9. 接手后的建议顺序

1. 先运行 `git status --short --branch`、`git log -5 --oneline`，确认仍在
   `feat/final-mac` 且仅在白名单范围内修改。
2. 让用户决定 MCO-A* 是统一到二值连续中断并重跑，还是保留原始
   `paper_average` 并在论文中明确披露。
3. 让用户决定 Average Uplink rate 是否改为 `uploaded_mb / tau`。
4. 若需要继续改图，遵守第 4 节规范并重新跑完整 QA。
5. 若需要改论文，先获得明确授权；默认只读。
6. 每次提交前确认不包含模型权重、`stdout.log`、`archive/`、
   `diagnostics/`、`alignment.svg`、`collision-audit.pdf` 或旧实验目录。
