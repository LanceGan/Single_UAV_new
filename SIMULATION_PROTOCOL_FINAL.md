# P3 双 Radio Map 仿真协议总结

> - 更新时间：2026-12-05
> - 状态：最终六方法参数协议已冻结，正式代码入口使用 `simulation_protocol.py`
> - 适用分支：`feat/sumulation_final`
> - 说明：本文汇总当前已经确认的仿真设置和代码实施清单。旧实验结果只作 provenance，不能与新协议结果混表。

## 1. 项目目标

研究对象是蜂窝连接 UAV 巡检系统。UAV 需要依次访问 8 个巡检点并上传逐巡检点数据，同时满足 G2A 下行控制链路的连续中断约束。

核心框架仍为：

- G2A Radio Map：下行控制链路中断概率地图；
- A2G Radio Map：上行数据传输能力地图；
- PRIGA：巡检顺序优化；
- CA-TD3：连续轨迹控制；
- DRM-HO：上述模块组成的完整 pipeline。

旧实验结果来自不同协议，只能作为 provenance，不能与新实验结果混表。

## 2. 场景与几何

| 参数 | 设置 |
|---|---:|
| 区域 | 2000 m × 2000 m |
| GBS 数量 | 4 |
| 每 GBS 扇区数 | 3 |
| 总扇区数 | 12 |
| GBS 坐标 | `(477,456)`、`(1489,489)`、`(463,1378)`、`(1348,1489)` m |
| GBS 天线高度 | 25 m absolute altitude |
| UAV 高度 | 100 m absolute altitude |
| 巡检点数 | 8 |
| Start | `(262,265)` m |
| End | `(1895,1112)` m |
| 巡检点坐标 | `(850,435)`、`(555,1145)`、`(955,1795)`、`(1550,1690)`、`(1230,1320)`、`(1370,665)`、`(100,1900)`、`(1900,100)` m |

UAV 和 GBS 使用固定高度：

```text
z_UAV(x,y) = 100 m
z_GBS = 25 m
```

场景采用平坦地面，建筑直接建立在地面高度0 m：

```text
z_roof = h_building
```

建筑最高40 m，低于UAV固定高度100 m；不生成随机地形，因此不存在地形与UAV的碰撞问题。

## 3. 建筑与地形

| 参数 | 设置 |
|---|---:|
| 建筑布局 | 随机且非重叠 |
| 建筑数量 | 200 |
| 建筑密度 | 50 栋/km² |
| 建筑占地比例 | 0.2 |
| 单栋建筑边长 | 约 63.25 m |
| 建筑高度分布 | Rayleigh，尺度 30 m |
| 建筑高度范围 | 裁剪至 5–40 m |
| 建筑随机种子 | 1 |
| GBS 与建筑 | 不允许 GBS 位于建筑内部 |
| 地形 | 平坦地面，高度0 m；不生成随机起伏 |

## 4. LoS/NLoS 与传播模型

LoS/NLoS 由显式建筑遮挡确定：

- 若 GBS 到 UAV 的三维线段与建筑相交，则为 NLoS；
- 否则为 LoS；
- 不使用统计概率 LoS 模型；
- 不使用标准中的 `Pr(LoS|distance,height)` 随机决定链路状态。

确定 LoS/NLoS 后，再分别采用 RMa-AV 的 LoS/NLoS 路径损耗公式。

因此模型应准确表述为：

> RMa-AV 条件路径损耗公式 + 显式建筑几何遮挡模型。

不能写成完整标准 RMa-AV 概率 LoS 模型。

## 5. 通信参数

| 参数 | 设置 |
|---|---:|
| 上下行载波频率 | 均为 2 GHz |
| 上下行带宽 | 均为 2 MHz |
| GBS 单扇区总功率 | 46 dBm = 39.81 W |
| UAV 发射功率 | 20 dBm = 0.1 W |
| G2A 噪声功率 | −101.99 dBm |
| A2G 噪声功率 | −105.99 dBm |
| G2A SINR 门限 | 0 dB |
| LoS 小尺度衰落 | Rician，K=15 dB |
| NLoS 小尺度衰落 | Rayleigh |
| 平均小尺度衰落功率 | 1 |
| 阴影衰落 | 暂不加入 |
| 扇区间小尺度衰落 | 独立 |

G2A噪声按2 MHz热噪声、UAV接收机NF 9 dB计算；A2G噪声按2 MHz热噪声、GBS接收机NF 5 dB计算。其余11个同频扇区仍作为G2A干扰。

## 6. 天线模型

| 参数 | 设置 |
|---|---:|
| 垂直阵元数 | 8 |
| 水平阵元数 | 1 |
| 阵元间距 | 0.075 m |
| 单阵元最大增益 | 8 dBi |
| 水平/垂直 3 dB 波束宽度 | 65° |
| 最大阵元衰减 | 30 dB |
| 波束下倾角 | 12° |
| UAV 天线增益 | 0 dBi |
| 波束优化 | 不加入 |

## 7. G2A Radio Map

G2A 地图保存位置相关的中断概率：

```text
P_out,m(q) =
    1/N * sum_{ell=1..N} 1[
        S_m^(ell) /
        (sum_{j!=m} S_j^(ell) + N_G2A)
        <= 10^(3/10)
    ]
```

扇区关联恢复旧代码的核心思想：

```text
m*(q) = argmin_m P_out,m(q)
P_out(q) = P_out,m*(q)
```

即固定选择长期统计中断概率最小的扇区，不采用瞬时最优 SINR 扇区。

统计方式：

- 第一组 10000 个 fading 样本用于选择最小 outage 扇区；
- 第二组独立 10000 个样本用于评价选中扇区的最终 outage probability；
- 这样可以保留旧算法思想，同时减弱旧代码在同一批样本中直接取最小值造成的乐观偏差。

G2A 主地图字段：

- `outage_probability`
- `coverage_probability`
- `selected_sector`
- 各扇区平均接收功率
- 各扇区 LoS/NLoS
- pilot/evaluation 两套扇区 outage 统计

瞬时最优 SINR outage 只保留为诊断量，不作为主地图。

## 8. A2G Radio Map

A2G 地图保存平均功率 SNR。

每个扇区：

```text
gamma_bar_m(q) =
    P_u * G_m(q) * beta_m(q) / N_A2G
```

选择：

```text
m*(q) = argmax_m gamma_bar_m(q)
gamma_bar_A2G(q) = max_m gamma_bar_m(q)
```

A2G 地图保存：

- `mean_snr_linear`
- `mean_snr_db`
- 各扇区平均功率 SNR
- `selected_sector`
- 各扇区 LoS/NLoS

A2G 假设：

- 单 UAV；
- 无其他同频上行 UAV 干扰；
- 占用完整 2 MHz 上行带宽。

地图中的平均 SNR 是预构建的空间统计量，不是某一次瞬时衰落 realization。

## 9. Radio Map 网格与查询

| 参数 | 设置 |
|---|---:|
| 地图分辨率 | 5 m |
| 地图尺寸 | 401 × 401 |
| 地图范围 | 0–2000 m |
| G2A 查询 | 对概率做双线性插值 |
| A2G 查询 | 对线性平均功率 SNR 做双线性插值 |
| dB 值插值 | 不直接插值 dB |
| 边界处理 | 显式裁剪并记录 |

插值原则：

- `outage_probability` 在线性概率域插值；
- A2G 先插值线性 SNR，再转 dB 或速率；
- 不对已二值化的中断指示器插值；
- 地图坐标统一使用米。

## 10. 连续中断与 QoS

最长连续中断的正式定义以论文为主。先由中断概率阈值得到二值中断指示：

```text
对于时隙 n：
    z[n] = 1, 如果 P_out[n] >= kappa_out
    z[n] = 0, 否则

当前连续中断计数：
    c[n+1] = c[n] + delta_t, 如果 z[n+1] = 1
    c[n+1] = 0,              如果 z[n+1] = 0

最长连续中断：
    T_out^cont = max_n c[n]

QoS 约束：
    T_out^cont <= T_out_max
```

`P_out` 只用于产生二值中断指示，不能再作为连续时长的增量。
`sum(P_out * delta_t)` 可以作为累计期望中断暴露的辅助诊断，但它不是
论文定义的 `T_out^cont`，也不能用于 QoS 可行性判定。

参数：

| 参数 | 设置 |
|---|---:|
| `kappa_out` | 0.5 |
| `T_out_max` | 5 s |
| QoS 执行模式 | `continue` |
| 违约后是否终止 | 否 |
| 违约后处理 | 给一次大惩罚后继续飞行 |
| 原始违约惩罚 | 1000 |
| reward 全局缩放 | 0.01 |
| 实际 reward 惩罚 | 约 −10 |
| 是否重复惩罚 | 否 |

论文进一步假设，每个时隙内的采样地图值和通信性能保持不变。因此，当前连续中断区间内的积分在单个时隙上退化为面积 `P_out[n] × Δt`。对应离散形式为：

```text
若 P_out[n] >= 0.5:
    C[n+1] = C[n] + 0.1
否则:
    C[n+1] = 0
```

这不是另一套定义，而是论文“时隙内 `P_out` 恒定”假设下的离散化结果。正式实现采用 0.1 s 时隙、时隙起点地图查询和上述矩形积分；不再引入另一套阈值穿越积分方法。

## 11. 时间与运动学

| 参数 | 设置 |
|---|---:|
| 时间步长 | 0.1 s |
| 每 episode 步数 | 10000 |
| 最大任务时间 | 1000 s |
| 最大速度 | 20 m/s |
| 单时隙最大位移 | 2 m |
| World 最大速度 | 0.2 World/s |
| World 最大动作距离 | 0.02 World |
| 巡检验收半径 | 10 m |
| 到达判定 | 端点进入半径 10 m 圆盘（endpoint） |

最终动作空间采用论文定义：

```text
action = [速度, 绝对航向角]
```

正式代码统一使用：

```text
action = [速度, 绝对航向角]
```

连续策略直接输出绝对航向，不再限制相对目标方位。目标相对向量只作为状态
输入并配合 progress reward 负责导航。D3QN 使用离散的
`[速度, 绝对航向角]`，远目标仅屏蔽 hover。

## 12. World 中瞬时 A2G 传输

A2G 地图保存平均 SNR，CA-TD3 状态也只使用平均 SNR。

但实际传输时，World 每个 0.1 s 时隙独立抽取一次瞬时衰落：

```text
mean_snr_m = A2G 地图中的扇区平均功率 SNR
los_m      = A2G 地图中的扇区 LoS 状态

对 12 个扇区独立抽取:
    alpha_m ~ Rician(LoS) 或 Rayleigh(NLoS)

瞬时 SNR:
    inst_snr_m = mean_snr_m * |alpha_m|^2

选择:
    m* = argmax_m inst_snr_m

瞬时速率:
    R = B*log2(1 + inst_snr_m*) / 8 / 1e6  MB/s

一个时隙内上传:
    uploaded = min(remaining_data, R * 0.1)
```

时隙之间独立，时隙内部假定衰落不变。

### 状态字段保持旧实现

不新增 CA-TD3 状态字段。

| 字段 | 用途 |
|---|---|
| `current_a2g_snr` | 地图平均功率 SNR，供状态观测 |
| `data_rate` | 当前时隙瞬时速率，供实际上传 |
| `last_uploaded_data` | 当前时隙上传量 |
| `data_size` | 剩余待上传数据 |
| `trans_delay` | 实际传输时延累计 |

CA-TD3 不知道当前瞬时衰落或瞬时最佳扇区，只观测地图平均 SNR。这是有意的部分可观测设定。

## 13. PRIGA 中使用的 A2G 信息

PRIGA 不抽样瞬时衰落的随机轨迹，只使用平均 SNR 地图。

每个参考航段：

```text
gamma_bar_A2G(q) = max_m gamma_bar_m(q)

R_bar(q) =
    B * log2(1 + gamma_bar_A2G(q)) / (8 * 1e6)
    [MB/s]

C_bar_ij =
    1/T_ij * integral_0^T_ij R_bar(q_ij(t)) dt
```

每个参考航段先在 0.1 s 时隙上得到二值中断序列：

```text
z_ij[n] = 1{P_out(q_ij[n]) >= kappa_out}
```

单条航段的连续中断诊断，取该航段内最长的一段连续中断：

```text
c_ij[n+1] = c_ij[n] + delta_t, 如果 z_ij[n+1] = 1
c_ij[n+1] = 0,                 如果 z_ij[n+1] = 0

t_out_ij^cont = max_n c_ij[n]
```

PRIGA 在评估一个完整候选顺序时，会把相邻航段的二值中断序列首尾
拼接，并跨巡检点保留连续计数器，得到整条参考路线的
`T_out^cont(O) = max_n c[n]`。

P1 为：

```text
T_ref = distance-TSP route length / 20
U_ref = total_level_payload / 10 MB/s
C_ref = 5 s

base(O) =
    (sum_ij d_ij / 20) / T_ref
  + (sum_ij I_i / C_bar_ij) / U_ref

P1: min_O
    base(O) + T_out^cont(O) / C_ref
```

飞行时间、上传时间代理和最长连续中断在进入 P1 前分别按其物理参考
量归一化。三项权重都为 1。

PRIGA 只负责巡检顺序，不在 P1 中施加
`T_out^cont <= 5 s` 的完整任务硬约束。硬 QoS 在 CA-TD3 执行出的
完整轨迹上验证。累计中断暴露只保留为诊断量，不作为 P1 目标。

## 14. Payload 设置

| 档位 | 八个巡检点数据量 MB | 总量 |
|---|---|---:|
| Low | `[60,75,45,55,60,45,55,55]` | 450 MB |
| Medium | `[120,125,130,130,90,90,100,115]` | 900 MB |
| High | `[165,170,210,200,195,180,190,190]` | 1500 MB |

## 15. PRIGA 超参数

| 参数 | 设置 |
|---|---:|
| population | 50 |
| generations | 500 |
| parent ratio | 20% |
| selection | rank-based roulette wheel |
| crossover | two-point permutation |
| mutation | segment reversal |
| mutation probability | 0.05 |
| elitism | best-so-far retention |
| reference UAV speed | 20 m/s |

建议将八点全排列精确枚举（`8! = 40320`）仅用于：

- PRIGA 代理目标最优性验证；
- optimality gap；
- 代理目标与真实任务目标相关性分析。

正式 PRIGA 应为纯 GA，不应在 GA 结果不同于精确枚举时直接返回精确结果。

## 16. CA-TD3 超参数

| 参数 | 设置 |
|---|---:|
| training episodes | 3000 |
| steps per episode | 10000 |
| actor hidden layers | 3 × 256 |
| each critic hidden layers | 3 × 256 |
| actor learning rate | 1e-4 |
| critic learning rate | 1e-3 |
| batch size | 256 |
| replay buffer | 200000 |
| gamma | 0.999 |
| soft-update coefficient | 0.005 |
| actor update | 每 2 次 critic 更新 |
| optimizer | Adam |
| angle exploration noise | 前 60% 从 0.3 降到 0.05 |
| distance exploration noise | 前 60% 从 0.05 降到 0.01 |
| evaluation interval | 25 episodes |
| training seed | 1 |
| model selection | `eval_best` |

`eval_best` 在每个训练 run 的周期确定性评估中选择：先保证任务完整和 QoS 可行，再最小化任务目标；对于不完整轨迹，不把诊断时间当作完成目标。

### CA-TD3 的实际训练方式

CA-TD3 沿用历史代码中的 TD3 训练入口名 `td3_bc`，但
`paper-final-v6-balanced-payloads` 正式协议不启用任何示范或预训练：

- base agent：TD3；
- 执行动作：`[速度, 绝对航向]`；
- DRM-HO 使用 `variant=baseline`、8D 当前状态，不使用局部电磁地图前瞻；
- DRM-HO 使用 `±30°` target-bearing residual 和零航向残差初始化；
- Distance、EEGA 与 CAPUD 使用 `±45°` target-bearing residual 和随机航向残差初始化；
- SA-D3QN 使用 `±45°` 目标方向离散动作掩码；
- 所有学习器统一使用 G2A outage risk `40` 与 contiguous outage `200`；
- 完整任务且 `Cmax <= 5 s` 时获得 `+20` 的可行完成奖励；
- 任务完整但 QoS 不合格时获得 `-20` 的完成惩罚；
- DRM-HO 在距巡检点大于 10 m 时最低巡航速度为 `10 m/s`；
- 其他连续动作基线在距巡检点大于 10 m 时最低巡航速度为 `5 m/s`；
- DRM-HO 额外使用 A2G potential `20` 与 upload rate `10`；
- 地图边界 50 m 内使用软惩罚，越界使用更强二次惩罚和固定事件惩罚。
- teacher：`none`；
- MapGuide、BC、target-bearing pretraining、anchor：全部关闭；
- 目标距离大于 10 m 时，DRM-HO 连续执行器速度下限为 10 m/s，
  其他连续基线为 5 m/s；
- 评价阶段使用确定性 actor，不使用探索噪声；
- 每个 run 保留正 episode 的 `eval_best`。

## 17. 最终端到端基线集合

最终正式 E5 主实验保持6个端到端框架：

1. DRM-HO（PRIGA + CA-TD3）；
2. Distance-TSP + CA-TD3；
3. MCO-A* + EEAP-PSO；
4. EEGA + TD3；
5. CAPUD（G2A-aware TSP + CAPUD-inspired PPO）；
6. SA-D3QN。

其中：

- Communication-oriented TSP 保留为组件实验，不进入正式端到端主表；
- Wu et al. A* + PSO 保留为历史适配结果，不进入正式端到端主表；
- MCO-A*必须完整实现EEAP-PSO订单优化，不能继续使用“固定PRIGA顺序”的历史适配替代完整pipeline；
- Transformer-based方法仅写入Related Work，不作为端到端实验基线。

## 18. 后续代码实施清单

- 正式 Radio Map 已按 5 m、10000 pilot + 10000 independent evaluation、12°下倾角、G2A 0 dB 门限生成；
- 正式查询接口对线性概率/线性平均 SNR 做双线性插值；
- World 的正式模式按 0.1 s 独立抽取 A2G 瞬时衰落并执行 `[速度,绝对航向]` 动作；
- 连续中断按二值中断指示累计：当时隙 `P_out >= 0.5` 时增加一个完整 `Δt`，离开中断区后归零；`Cmax` 取整条轨迹的最长连续中断；
- 到点判定统一为：轨迹终点与巡检点距离不超过 10 m；
- PRIGA 正式入口不使用 exact fallback；
- E5 正式矩阵使用六种完整 pipeline，其中 MCO-A* 必须与 EEAP-PSO 组合。

旧论文表格和旧 V5 数值不能继续使用。正式实验需要在统一新协议下全部重新训练和评价。
