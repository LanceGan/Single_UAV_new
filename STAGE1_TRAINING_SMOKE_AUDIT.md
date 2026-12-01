# 阶段1训练与烟雾测试审计

> 日期：2026-12-01
> 分支：`feat/sumulation_final`
> 审计基线：`c8364c1`
> 范围：训练、评估、checkpoint、动作空间、时间协议、运行预算
> 结论性质：阶段1暂不具备启动条件；阶段0协议落地后才能执行本文件定义的烟雾矩阵

## 1. 结论摘要

当前四个训练入口仍绑定历史 World 协议，不能直接用于论文参数重跑：

- 训练时间步仍为 `0.5 s`、`2000` 槽位；论文目标为 `0.1 s`、`10000` 槽位；
- 最大单步位移仍为 `25 m`；目标为 `2 m`；
- 动作仍为 `[相对目标航向, 位移]`；目标是 `[速度, 绝对航向]`；
- 训练和评估均读取 `Users_6.txt` 与旧 `Radio_datas*.npz`；
- 连续中断仍按二值 `+Δt` 累计，而不是 `P_out[n]·Δt`；
- World 上传仍直接使用地图平均 SNR，没有逐 `0.1 s` 独立瞬时衰落；
- PRIGA/D3QN 仍有旧的精确枚举或适配路径；
- E5 的 MCO-A* 仍是固定顺序适配，不是完整的 `MCO-A* + EEAP-PSO`；
- SAC 的 replay buffer 默认只支持 CPU/CUDA，在 MPS 上会因设备不一致直接报错；
- `Train_SINR.py` 为每个 episode 预分配长度为 `T+1` 的三维轨迹数组；`3000×10000` 时会额外占用约 `0.72 GB` 的 float64 内存，且并行训练会线性放大。

在上述问题修复前开始阶段1，只会得到不可用于论文的“烟雾测试通过”，不能证明正式协议可运行。

## 2. 已执行的只读检查

### 2.1 环境

```text
macOS 15.7.5 arm64
Mac16,8
24 GB RAM
12 CPU cores (8 performance + 4 efficiency)
PyTorch 2.15.0
MPS available
CUDA unavailable
```

### 2.2 现有单元测试

```text
PYTHONPATH=. python3 -m pytest -q \
  tests/test_d3qn_training.py \
  tests/test_ppo.py \
  tests/test_sac.py \
  tests/test_learning_updates.py \
  tests/test_policy_evaluation.py \
  tests/test_dt01_evaluation_protocol.py
```

结果：`50 passed in 5.51s`。

这只证明历史实现自洽。测试中还明确保留了 `0.5 s` 策略重复、6 点载荷和旧地图哈希，不能作为新协议的验收证据。

### 2.3 轻量性能测量

在当前的 `8` 维状态、`2` 维动作、3 层 `256` 宽 MLP、batch `256` 上测得：

| 组件 | CPU | MPS |
|---|---:|---:|
| TD3 单次更新 | ~5.3 ms | ~6.7 ms |
| D3QN 单次更新 | ~4.1 ms | ~5.3 ms |
| SAC 单次更新 | ~5.9 ms | ~7.3 ms |
| PPO `1024×10 epochs` 更新 | 未单列 | ~214 ms |
| TD3 actor 单样本前向 | ~0.031 ms | ~0.208 ms |

当前小网络和 batch `256` 下，MPS 的调度开销大于收益，CPU 反而更快。正式烟雾测试应同时验证 CPU，不应因为“有 MPS”就强制使用 MPS。

旧 World 的成功 MapGuide 轨迹约 `346` 步、`1973 steps/s`；环境本身不是主要瓶颈，训练更新、单样本推理和检查点写入才是主要成本。

## 3. 阶段1烟雾矩阵

所有正式烟雾运行必须写入独立目录，例如：

```text
journal_results/v6-smoke/
```

禁止写入 `v5-*`、旧结果目录或论文仓。每个 run 至少保存：

- `run_config.json`
- `eval_history.json`
- `training_history.npz`
- `models/*eval_best*`
- `smoke_manifest.json`
- stdout/stderr 日志

### 3.1 公共冻结项

| 项目 | 冻结值 |
|---|---:|
| `delta_t_s` | 0.1 |
| `total_steps` | 10000 |
| `mission_horizon_s` | 1000 |
| `speed_max_mps` | 20 |
| `dist_max` | 0.02 World 单位 |
| `gamma` | 0.999 |
| `seed` | 1 |
| `outage_probability_threshold` | 0.5 |
| `outage_max_s` | 5 |
| `qos_enforcement` | continue |
| `bandwidth_mhz` | 20 |
| payload | 8 点、Low/Medium/High 分别总计 450/900/1500 MB |
| 地图 | 5 m、401×401、双线性、显式边界裁剪 |
| 动作 | `[speed_mps, absolute_heading_rad]` 或等价的归一化策略动作 |
| 评估 | 确定性 actor；不得使用 MapGuide 或探索噪声 |
| 选择 | 完整且 QoS 可行优先，再最小化目标；失败/超时不伪装成完成 |

### 3.2 冒烟用例

为减少运行时间，烟雾训练使用 `episodes=1` 和 `total_steps=20`；同时增加一个“不训练、只评估 10000 步接口”的确定性 preflight。

| ID | 入口 | 必须覆盖 |
|---|---|---|
| S0 | World 直接回放 | 8 点状态、动作边界、`0.1 s`、`2 m`、线段-圆盘到达、双线性地图、QoS continue、瞬时 A2G 衰落 |
| S1 | `Train_SINR.py --algorithm td3_bc --sequence_method priga` | CA-TD3 actor/critic、MapGuide 示范、BC、save/load、eval_best |
| S2 | `Train_SINR.py --algorithm td3` | 标准 TD3、无教师、save/load、eval_best |
| S3 | `Train_D3QN.py --sequence_method sa_distance` | SA-D3QN 动作编解码、DQfD、checkpoint、eval_best |
| S4 | `Train_D3QN.py --sequence_method sa_service` | DRL-SA 服务时间顺序、动作编解码、checkpoint、eval_best |
| S5 | `Train_PPO.py` | PPO 单步采样、GAE 更新、actor 保存/加载、eval_best |
| S6 | `Train_SAC.py` | CPU 与 MPS 设备一致性、SAC 更新、actor 保存/加载；若 E5 不采用 SAC，可降为回归测试 |
| S7 | 确定性 PRIGA | 8 点排列合法、无 exact fallback、固定 seed 可复现、manifest 记录种群/代数/随机状态 |
| S8 | Distance/Communication/EEGA/Weighted-TSP | 8 点排列合法、指标口径、顺序 provenance |
| S9 | MCO-A*+EEAP-PSO | 两级顺序层可运行、非固定 PRIGA 顺序、A* 路径和 PSO 顺序保存 |
| S10 | checkpoint 重载 | 同 seed 下动作逐位一致或达到明确数值容差；缺字段/旧状态维度应拒绝 |
| S11 | 失败保留 | timeout、QoS violation、上传不完整、不可行路径均保留原始结果，不替换成目标值 |

### 3.3 每个入口的统一验收

1. `run_config.json` 完整记录全部冻结参数、地图 SHA-256、代码 commit 和配置哈希。
2. 输入动作经过裁剪后仍满足 `0 <= speed <= 20 m/s`，航向归一到 `[-π, π)`。
3. 单步位移不超过 `2 m`；10000 步对应物理上限 `1000 s`。
4. 每个巡检点只在轨迹线段与半径 `5 m` 圆盘相交时判为到达。
5. 上传量不得超过剩余载荷；载荷总量守恒。
6. 连续中断满足：

   ```text
   P_out[n] >= 0.5: C[n+1] = C[n] + P_out[n] * 0.1
   P_out[n] <  0.5: C[n+1] = 0
   C_max = max(C_max, C[n+1])
   ```
7. 首次 QoS 违约只罚一次并继续飞行；最终仍明确标为 QoS 不可行。
8. A2G 状态只使用地图平均 SNR；上传速率使用当前时隙瞬时衰落，二者在轨迹中分别记录。
9. `eval_history.json` 的 best 选择满足“完整且 feasible 优先；不完整轨迹的诊断时间不得作为完成时间”。
10. checkpoint 重载后产生同一确定性动作，且历史状态维度不兼容时拒绝加载。

## 4. 必须先完成的代码修改

### 4.1 配置与场景

- 新建唯一 canonical config，训练、评估、preflight、规划、绘图都从它读取；
- 将 `journal/scenario.py` 的 6 点、`0.5 s`、`50 m/s` 和隐式 `outage_max_s=100` 移除；
- 将 payload 入口切到 8 点向量；
- 地图路径切到正式 G2A/A2G NPZ；
- 所有 run config 记录 `delta_t_s`、`total_steps`、`speed_max_mps`、`dist_max`、`map_sha256`。

### 4.2 `World.py`

- 动作改为论文定义，并更新 `action_to_absolute` / `absolute_to_action`；
- `dist_max=2 m` World 单位 `0.02`；
- 地图查询改为米制、双线性、边界裁剪；
- 连续中断改为概率积分，不再二值加时长；
- A2G 上传增加逐 `0.1 s` 独立 Rician/Rayleigh 采样；
- 到达判定改为线段与 `5 m` 圆盘相交；
- 保持旧状态维度；不得把瞬时衰落加入 actor 观测；
- QoS continue 模式只罚一次，最终可行性单独判定。

### 4.3 训练入口

- `Train_SINR.py`：时间、速度、动作边界、8 点、MapGuide/BC、记录字段；
- `Train_D3QN.py`：离散动作改为速度和绝对航向的组合；`decode` 不得被 World 二次转成相对航向；
- `Train_PPO.py` / `Train_SAC.py`：动作边界、PPO 噪声尺度、8 点、地图、时间协议；
- `ReplayBuffer.py`：增加显式 device，支持 `cpu`/`mps`/`cuda`；当前只识别 CUDA 是 SAC MPS 失败的直接原因；
- `evaluate_policy.py`：新配置加载、行动作、地图哈希、检查点兼容性；
- `mission_preflight.py`、`map_guidance.py`、`astar_teacher.py`：移除 `Users_6`、`0.5 s` 和 `25 m` 假设；
- `training_config.py`：`guide_min_prob=0.5` 作为正式 CA-TD3 配置，而不是默认 `0.2`；
- 所有入口默认值必须是正式值，不能依赖启动器漏传参数。

### 4.4 评估与结果语义

- `task_time_s` 只在完整巡检结束时有意义；
- timeout 单独记录，不与完成目标相加；
- `outage_time_s` 明确命名为 `max_continuous_outage_s`；
- 实时连续中断曲线在恢复时归零，但 `C_max` 保留历史峰值；
- 所有不可行轨迹记录终止原因、已访问点数、上传量、QoS 峰值和资源耗尽点。

## 5. 阶段3完整 E5 预算

正式阶段3包含 8 个完整 pipeline × 3 个负载档：

```text
8 × 3 = 24 个结果格
```

其中至少 7 类依赖学习型轨迹执行器；MCO-A*+EEAP-PSO 为确定性规划。若每个学习型 run 使用论文预算：

```text
3000 episodes × 10000 slots
= 30,000,000 环境槽位
```

按旧 D3QN 在 Mac 上 `5000 × 2000 slots（每 2 槽一次策略决策）` 约 `4.9–6.0 h` 的经验，并考虑新协议 `3000 × 10000` 的训练更新量，单个学习型 run 粗估约 `18–35 h`。21 个学习型 run 的顺序计算量约为 `380–735 GPU/CPU 小时`。

四进程并行不能按 4 倍缩短：CPU 训练、MPS 单样本推理、内存和磁盘检查点会互相竞争。按实际加速 2–3 倍，仍需约 `5–15 天` 连续运行。

因此阶段3不应在协议代码未验收时盲目启动。正确顺序是：

1. 完成阶段0协议落地；
2. 通过本文件 S0–S11；
3. 跑一个代表性的 `CA-TD3, Low, 1 episode × 10000 slots` 计时；
4. 用实测单 episode 时间重算 24 格预算；
5. 先并行启动 E5 的第一波，并保留失败结果。

## 6. 阶段1建议的最小落地顺序

1. `S0` 和 `S7–S9` 先做成无神经网络的确定性测试；
2. `S1` 和 `S3` 各跑 1 episode、20 steps，验证 checkpoint 与 eval_best；
3. `S5` 跑 1 episode、20 steps；`S6` 先验证 CPU，再验证 MPS；
4. 全部通过后跑一次真实 10000-step preflight；
5. 最后才启动阶段3。

阶段1完成的标准不是“命令没报错”，而是上述断言、日志、配置、源头哈希和失败语义全部可审计。

## 7. 2026-12-01 执行结果

阶段0和阶段1已在正式 v6 地图上实际执行通过。

正式地图：

```text
results/radio_maps_v6/RadioMap_G2A.npz
results/radio_maps_v6/RadioMap_A2G.npz
```

阶段0全任务验收：

- `8/8` 巡检点完成；
- 上传 `450 MB`；
- `T=658.3 s`（非最优顺序的直接验收回放）；
- 最大连续中断 `1.3818025144 s`；
- QoS 上限 `5 s`，无违约；
- 八个巡检点的 G2A 中断概率最大 `0.0486`；
- 单步最大位移 `2.0 m`，步长 `0.1 s`。

阶段1冒烟矩阵输出：

```text
journal_results/v6-smoke-final/smoke_manifest.json
```

S0–S9 全部返回 0，包括：

- TD3-BC / CA-TD3；
- 标准 TD3；
- D3QN（distance-only SA 与 service-time SA 入口）；
- PPO；
- SAC CPU 与 SAC MPS；
- 八类顺序求解器；
- 完整 MCO-A* + EEAP-PSO。

短时烟雾运行的 `timeout` 和 `qos_feasible=false` 均原样保留；没有将诊断时长写成完成目标。
