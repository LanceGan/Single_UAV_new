# 学习型算法配置总表审计（v14）

> 审计范围：所有学习型算法的环境、训练流程、奖励函数、探索、评估和通用超参数。
> 按用户要求，不展开各算法本体实现细节，例如 PPO 的 GAE/clip、D3QN 的
> dueling 网络结构、TD3 的 critic 结构等。

## 0. 先区分两套版本

| 项目 | 已完成正式结果 | 当前代码准备下一次训练 |
|---|---|---|
| 目录/版本 | `e5-final-v13-all-results-v1` / v13 | `final_launch_profiles.py` / v14 |
| 训练回合 | 1000 episode | 1000 episode |
| 连续中断 | 统一评估脚本重放时已改为概率加权 | 当前 World 已为概率加权 |
| DRM 上传紧张减速 | 旧权重训练时启用降到 5 m/s | 已关闭，巡航下限保持 10 m/s |
| SA-D3QN 动作 | 旧 33 动作：16 航向 × 2 速度 | 新 33 动作：8 航向 × 4 速度 |
| 能否混用旧 actor | — | **不可混用；旧权重属于 v13 历史 checkpoint** |

当前 profile version：

```text
e5-official-v14-weighted-no-slowdown-d3qn-8x5
```

当前协议 version：

```text
paper-final-v12-b2-medium700-1000ep
```

## 1. 所有学习器共用的场景与任务协议

| 配置 | 当前值 |
|---|---|
| 区域 | \(2000\ \mathrm{m}\times2000\ \mathrm{m}\) |
| 双 RM 网格 | 5 m，401×401 |
| 地图目录 | `results/radio_maps_v6_b2_dense` |
| GBS / 扇区 | 4 / 12 |
| UAV 数量 / 高度 | 1 / 100 m |
| GBS 高度 | 25 m |
| 载频 / 带宽 | 2 GHz / 2 MHz |
| GBS 功率 / UAV 功率 | 46 dBm / 20 dBm |
| G2A / A2G 噪声 | -101.9897 / -105.9897 dBm |
| Rician K | 15 dB |
| 最大速度 | 20 m/s |
| 控制时隙 | \(\Delta t=0.1\) s |
| 单回合最大步数 | 10000 |
| 物理任务上限 | 1000 s |
| 到达半径 | 10 m |
| 到达模式 | `endpoint` |
| G2A 中断阈值 | \(P_{\mathrm{out}}\ge0.5\) |
| QoS 预算 | 5 s |
| QoS 执法 | `continue`：违约记罚分但允许回合继续 |
| 分段上传规则 | 到达下一巡检点前必须清空当前点 pending payload；否则普通学习器提前终止并判未完成 |
| 起点 | `[262, 265]` m |
| 终点 | `[1895, 1112]` m |
| 巡检点 | 8 个 |
| 数据档位 | Low 300 / Medium 700 / High 1000 MB |

### 概率加权连续中断

```text
若 P_out >= 0.5: C[n+1] = C[n] + P_out[n+1] * 0.1 s
否则:             C[n+1] = 0
T_out_peak = max_n C[n]
```

## 2. 当前三档数据向量

```text
Low    = [42, 57, 25, 34, 44, 23, 39, 36]       # 300 MB
Medium = [92, 97, 108, 94, 80, 71, 75, 83]      # 700 MB
High   = [102, 108, 147, 138, 132, 118, 127, 128] # 1000 MB
```

注：新 Medium/High 热点分布目前只是后续候选，尚未写入正式
`simulation_protocol.py`。

## 3. 训练、评估与模型选择流程

| 配置 | 当前值 |
|---|---|
| 训练回合数 | 1000 |
| 随机种子 | 1；每算法/档位目前单 seed |
| 在线评估间隔 | 每 25 episode，以及最终 episode |
| eval_best 评估策略 | 确定性 actor；无探索噪声、无 MapGuide、无教师 |
| eval_best 排序规则 | 任务完成 → 巡点数更多 → 上传量更多 → QoS 可行 → QoS 超限更小 → \(T+\tau\) 更小 |
| 训练前检查 | 先做完整任务确定性 preflight；默认失败即拒绝训练 |
| checkpoint 保存 | 每 50 episode |
| `training_best` | 训练回报最佳，不作为正式论文指标 |
| `eval_best` | 正式论文指标来源 |
| 教师/演示 | 全部关闭：`teacher=none`、`guide_prob=0`、`bc_weight=0`、demo 比例 0 |
| 轨迹预训练 | 全部 0 updates；无目标方位预训练、无 DAGGER、无 MapGuide 导航预训练 |
| rollback | 关闭 |
| curriculum | `none` |
| reward profile | `current` |
| 目标时间权重 | `objective_w1=objective_w2=0.5`，对应 \(T+\tau\) |
| checkpoint 变量 | 完整网络权重与 optimizer；只保留所需 eval-best actor |

## 4. 各学习型算法的非算法固有配置

| 项目 | DRM-HO | EEGA-TD3 | CAPUD-PPO | SA-D3QN | Distance-TSP+CA-TD3* |
|---|---|---|---|---|---|
| profile | `drm_ho_no_lookahead_guidance` | `eega_td3_repair` | `capud_ppo_e5_random_navigation` | `sa_d3qn_repair` | `ca_td3_e5_blind` |
| trainer 标识 | `td3_bc`，实际无 BC | `td3` | `ppo` | `d3qn` | `td3_bc`，实际无 BC |
| A2G RM 可见 | 是 | 否 | 否 | 否 | 否 |
| 状态维度 | 8 | 7 | 7 | 7 | 7 |
| variant | baseline | baseline | baseline | — | baseline |
| map neighborhood | 1，无多步状态前瞻 | 1，无多步状态前瞻 | 1，无多步状态前瞻 | 无 | 1，无多步状态前瞻 |
| 航向参数化 | 目标方位残差 ±30° | 目标方位残差 ±30° | 目标方位残差 ±30° | 离散绝对航向 ±30° mask | 目标方位残差 ±30° |
| 残差初始化 | 零初始化，初始朝目标 | 随机初始化 | 随机初始化 | — | 随机初始化 |
| 远距离速度下限 | 10 m/s | 5 m/s | 5 m/s | 离散最小 5 m/s；hover 仅目标 10 m 内可用 | 5 m/s |
| 上传紧张自动降速 | 关闭 | — | — | — | 关闭 |
| A2G 奖励 | 启用 | 强制为 0 | 强制为 0 | 强制为 0 | 强制为 0 |

`*` Distance-TSP+CA-TD3 仍保留在代码和 `run_final_e5.py` 的 pipeline
定义中，但此前已说明后续不再关注该算法，因此不应再进入最终比较图/表。

### 代码中保留、但当前 v14 正式 E5 未采用的学习 profile

- `CA_TD3_PROFILE`：14D、`variant=AB`、5步地图环状观测、A2G-visible，
  `a2g_potential_weight=10`、`upload_rate_weight=5`；当前 DRM-HO 正式
  profile 并未使用它，而是为 8D baseline、无多步状态前瞻。
- `DRM_HO_A2G_BLIND_ABLATION_PROFILE`：7D、A2G-blind，A2G potential /
  upload margin / upload rate 均为 0，且 `upload_delay_weight=0`；
  用于历史 A2G 消融，不是当前 E5 正式 DRM 配置。
- `CA_TD3_REPAIR_PROFILE`、`EEGA_TD3_PROFILE`、`CAPUD_PPO_PROFILE`、
  `SA_D3QN_PROFILE` 等是修复或通用基线 profile；当前 E5 实际选用上表中的
  `DRM_HO_PROFILE`、`EEGA_TD3_REPAIR_PROFILE`、
  `CAPUD_PPO_E5_PROFILE`、`SA_D3QN_REPAIR_PROFILE` 和
  `CA_TD3_E5_BLIND_PROFILE`。

### 状态内容

DRM-HO 8D：

1. UAV 归一化 \(x\)；
2. UAV 归一化 \(y\)；
3. 当前目标相对 \(x\)；
4. 当前目标相对 \(y\)；
5. 当前 pending data / 当前最大点载荷；
6. 当前概率加权连续中断 / 5 s；
7. 当前 A2G 平均 SNR（归一化）；
8. 当前 G2A 中断概率。

其他学习器为上述状态去掉 A2G SNR 的 7D 状态。

**当前 v14 的所有方法均未使用 24D/8方向×5步状态前瞻。**
当前 A2G/G2A 引导来自状态中的当前点信息和训练奖励塑形。

## 5. 连续学习器训练配置

适用于 DRM-HO / EEGA-TD3 / Distance-TSP+CA-TD3：

| 配置 | 当前值 |
|---|---|
| 网络宽度 | 256 |
| actor LR | \(10^{-4}\) |
| critic LR | \(10^{-3}\) |
| actor 更新频率 | 每 1 次训练调用 |
| critic batch | 256 |
| replay capacity | 200000 |
| 开始训练阈值 | replay 超过 2000 transitions |
| 环境训练频率 | 每 2 个 0.1 s 时隙一次 |
| 折扣因子 \(\gamma\) | 0.999 |
| target soft update | \(\tau=0.005\) |
| 探索方式 | 因 teacher none，采用 actor + 高斯噪声 |
| 航向探索噪声 | 0.30 → 0.05 rad |
| 速度探索噪声 | 1.00 → 0.20 m/s |
| 噪声衰减区间 | 每回合前 60% episode |
| 接近目标噪声上限 | 航向 0.05 rad / 速度 0.20 m/s |
| eval 时噪声 | 0 |

## 6. SA-D3QN 通用训练配置

| 配置 | v14 |
|---|---|
| 动作数 | 33 |
| 动作集合 | `hover(0) + 8绝对航向 × {5,10,15,20} m/s` |
| 航向间隔 | 45° |
| 远距离动作 mask | 目标 10 m 外，仅允许与目标方位相差 ≤30° 的非 hover 动作 |
| 目标内侧 mask | 10 m 内解除 mask，允许任意动作及 hover |
| n-step | 10 |
| action repeat | 1 |
| epsilon | 1.0 → 0.05 |
| epsilon 衰减 | 300000 个环境 step 线性衰减 |
| learner LR | \(10^{-4}\) |
| batch | 256 |
| replay capacity | 200000 |
| 开始训练阈值 | 2000 transitions |
| 训练频率 | 每 2 个环境 step 学习一次 |
| target update interval | 1000 次学习更新 |
| gradient clip | 10.0 |
| 折扣因子 | 0.999 |
| teacher / 预训练 | none / 0 |
| eval | epsilon=0 的确定性 argmax，保留 ±30° mask |

## 7. CAPUD-PPO 的非固有配置

按您的要求不展开 PPO/GAE/clip/entropy 和 CAPUD 自身算法参数。外部实验配置：

- G2A-only 7D 状态；
- A2G-blind；
- target-bearing residual ±30°；
- 随机初始化航向残差；
- 远距离速度下限 5 m/s；
- teacher none，无预训练；
- 1000 episode，evaluation interval 25；
- 确定性 eval，无探索噪声和运行期引导接管；
- 共享奖励中 `upload_delay_weight=10`，三项 A2G 权重均为 0。

**需要特别注意：** CAPUD 在共享 World 奖励之外还会额外叠加 CAPUD
通信分区奖励，且该项直接加入环境 step reward，不经过共享 `0.01` 缩放：

- G2A SINR poor/fair/good 奖励：`-0.02 / 0 / +0.02`；
- 归一化 progress 奖励系数：`0.02`；
- `outage_penalty=-0.05 P_out`。

是否保留这项额外奖励会影响与其他方法奖励尺度的可比性，正式重训前应单独确认。

## 8. 通用奖励配置

所有奖励先按“等效秒数”相加，再统一乘：

\[
\rho=0.01.
\]

### 8.1 World 基础奖励

| 项 | 公式/数值 | 生效条件 |
|---|---:|---|
| 任务时间 | \(-\Delta t\) | 每步 |
| 传输时延 | \(-\Delta t\) | 每步 pending payload>0 |
| progress | \(4\cdot \Delta d_{\mathrm{endpoint}}/20\) | `signed_endpoint_distance_v1` |
| progress speed weight | 0 | 关闭 |
| 边界软惩罚 | 50 m 内二次衰减，最大 2 s | 靠近边界 |
| 出界事件 | 至少 −2 s，另乘 `BOUNDARY_SCALE=100` | 出界 |
| 坐标裁剪 | 出界后裁剪到区域边界 | 保护措施 |
| 普通到达奖励 | +50 | 到达目标且上传完成 |
| 上传完成基础奖励 | 每 leg 合计 +10 | 仅 A2G-aware 的 DRM-HO |
| 基础完成奖励 | +200 | 最终完成 |
| 可行完成奖励 | +2000 | 完成且 \(C_{\max}\le5\) |
| 完成但 QoS 违约 | −2000 | 完成且 \(C_{\max}>5\) |
| 首次 QoS 违约 | −1000 | 首次越过预算 |
| 到达时上传未完成 | −1000 并提前结束 | 普通学习器 |
| 超时 | −1000 | 1000 s 未完成 |

### 8.2 训练奖励塑形

下表为进入 \(0.01\) 缩放前的权重：

| 权重 | DRM-HO | EEGA-TD3 | CAPUD-PPO | SA-D3QN | Distance+CA-TD3 |
|---|---:|---:|---:|---:|---:|
| `progress_weight` | 4 | 4 | 4 | 4 | 4 |
| `progress_speed_weight` | 0 | 0 | 0 | 0 | 0 |
| `outage_risk_weight` | 40 | 40 | 40 | 40 | 40 |
| `contiguous_outage_weight` | 200 | 200 | 200 | 200 | 200 |
| `upload_delay_weight` | 10 | 10 | 10 | 10 | 10 |
| `upload_rate_weight` | 10 | 0 | 0 | 0 | 0 |
| `a2g_potential_weight` | 20 | 0 | 0 | 0 | 0 |
| `a2g_upload_margin_weight` | 100 | 0 | 0 | 0 | 0 |
| `a2g_upload_safety_margin_s` | 2 | 2 | 2 | 2 | 2 |
| `upload_rate_reference_mb_s` | 10 | 10 | 10 | 10 | 10 |

具体公式：

1. G2A 点风险：
   \[
   -w_{\rm out}P_{\rm out}\Delta t,
   \quad w_{\rm out}=40.
   \]
2. 连续中断二次项（仅 \(P_{\rm out}\ge0.5\)）：
   \[
   -200\left(\frac{C_{\rm current}}5\right)^2\Delta t.
   \]
3. 上传时延塑形：
   \[
   -10\Delta t\quad\text{仅 pending data 存在时}.
   \]
4. A2G 上传速率奖励（仅 DRM-HO）：
   \[
   10\min\left(\frac{R}{10},1\right)\Delta t.
   \]
5. A2G potential（仅 DRM-HO、上传阶段）：
   \[
   20\frac{R_t-R_{t-1}}{10}.
   \]
6. A2G 上传安全裕量（仅 DRM-HO、上传阶段）：
   \[
   -100[\max(0,2-m)]^2\Delta t,
   \]
   其中
   \[
   m=t_{\rm arrive}-t_{\rm upload}.
   \]
   该机制只给奖励/惩罚，不再自动降速。

### 8.3 G2A/A2G 入口一致性

- 所有学习器仍有 `outage_risk_weight=40`、`contiguous_outage_weight=200`、
  `upload_delay_weight=10`；
- A2G-blind 方法即使 CLI 传入非零 A2G 权重，World 仍强制相关项为 0；
- 只有 DRM-HO 启用 A2G potential、upload margin 和上传速率奖励。

## 9. 容易遗漏、但影响结果的配置

1. **训练与评估使用同一地图、同一点位和同一载荷，没有独立测试场景。**
2. **当前每个算法/档位仅一个 seed。**
3. **`eval_best` 在同一训练场景上选择**，属于场景内选模。
4. **训练奖励塑造不参与最终指标**；终评只计算 \(T+\tau\)、上传、QoS。
5. **A2G 每 0.1 s 独立采样 Rician 小尺度衰落**，并使用瞬时最佳扇区；
   PRIGA 使用平均 SNR RM，不含小尺度随机性。
6. **边界预算是软惩罚 + 坐标裁剪**，不是硬终止。
7. **训练起点数据、终点数据为 0**；每个普通点的数据在到达后加载，并于前往
   下一点的途中上传。
8. **review checkpoint 每 50 episode**；正式只用 `actor_eval_best`。
9. **当前 v14 没有 state lookahead**；“前瞻”仅存在于奖励塑形和论文模型层。
10. **CAPUD 额外辅助奖励未统一缩放**，会改变其有效奖励尺度。

## 10. 审计发现的不一致/风险

1. 当前已完成的 1000-episode 正式 actor 是 v13，不能直接作为当前 v14
   checkpoint 使用。
2. `E5_FINAL_SIX_ASSIGNMENT.md`、`DRL_TRAINING_PROTOCOL_V12.md` 等旧文档
   仍写 3000 episodes / 旧动作/旧速度，需以后续 v14 profile 为准。
3. `run_final_e5.py` 顶层 manifest 的 profile 列表遗漏
   `DRM_HO_PROFILE` 和 `CAPUD_PPO_E5_PROFILE`；逐 job 元数据正确。
4. `run_final_mac_queue.py` 仍指向旧 `e5-official-v12-common-guidance`
   目录，只负责 Mac 上的部分任务。
5. `run_config_matches_profile()` 没有校验 D3QN action schema；旧、新动作数
   都是 33，可能导致错误复用判断。
6. PRIGA 已正式改为方案二，`final_sequences.py` 源码指纹改变；任何现存
   `orders.json` 都会因 fingerprint 不匹配而被视为 stale，后续正式启动前
   必须重新生成并冻结 order cache。
7. PRIGA 三档官方数据顺序仍均为 `[1,8,6,5,3,2,7,4]`，因此本次目标函数
   修改不需要改变已完成的官方顺序；但论文公式尚未同步。

## 11. PRIGA 方案二正式状态

当前正式目标：

\[
\psi_{ij}=
\frac{\max(T_{ij},\hat\tau_{ij})+\hat\tau_{ij}}
{T_{\mathrm{ref}}},
\]

\[
F(\mathcal O)
=\sum_{e\in\mathcal P(\mathcal O)}\psi_e
+\frac{C_{\max}^{\mathrm{pw,ref}}(\mathcal O)}5.
\]

官方三档目标值：

| 档位 | 顺序 | 总目标 |
|---|---|---:|
| Low | `[1,8,6,5,3,2,7,4]` | 2.031475 |
| Medium | `[1,8,6,5,3,2,7,4]` | 2.480925 |
| High | `[1,8,6,5,3,2,7,4]` | 3.005064 |
