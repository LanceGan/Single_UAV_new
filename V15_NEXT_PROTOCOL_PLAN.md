# v15 后续训练配置（side-by-side）

## 1. 版本隔离原则

- **v14 = 当前论文冻结版本**：继续由
  `simulation_protocol.PROTOCOL` 和
  `final_launch_profiles.py` 原始常量定义；
- **v15 = 下一轮候选版本**：
  `simulation_protocol_v15.PROTOCOL_V15` 与
  `final_launch_profiles_v15.py`。
- v15 不会覆盖 v14 的 1000 episode、seed=1、旧 Medium/High 分布和旧
  DRM profile，因此现有 v14 结果仍可复现。
- runner 已通过 `SIMULATION_PROTOCOL_VERSION=v15` 接入 v15 protocol 与
  v15 profiles；absolute-heading 首轮尝试因确定性评估持续超时、始终
  `0/8` 巡检点而中止，失败现场保留。当前 v4 已恢复 v14 相对航向、
  seed=1、DRM-HO 10 m/s 远距离速度下限，并统一 CAPUD 与 EEGA/SA 的共享奖励
  配置；CAPUD 已完成统一奖励后的三档 100-episode 复跑，结果见
  `V15_FORMAL_EXPERIMENT_READINESS.md`。

## 2. v15 数据分布

```text
Low (300 MB) =
[42, 57, 25, 34, 44, 23, 39, 36]

Medium (700 MB) =
[73, 60, 136, 125, 55, 104, 63, 84]

High (1000 MB) =
[102, 104, 154, 135, 129, 130, 118, 128]
```

Low 保持 v14 不变；Medium 是代表性 Medium 交换点 1、2 后得到的分布；
High 是代表性 High 交换点 6、7 后得到的分布。

在当前正式方案二 PRIGA 目标下，seed=1：

| 档位 | 顺序 | 目标值 |
|---|---|---:|
| Low | `[1,8,6,5,3,2,7,4]` | 2.031475 |
| Medium | `[1,8,6,5,4,7,2,3]` | 2.548186 |
| High | `[1,8,6,5,4,7,2,3]` | 3.009326 |

## 3. v15 训练预算

- `episodes = 3000`
- `seed = 1`
- 其它协议字段保持 v14 相同。

## 4. v15 DRM-HO 已配置的 non-lookahead 改动

- heading representation：恢复 v14 的 `target_bearing_residual`，目标方位
  残差范围 \(\pm30^\circ\)
- remote speed floor：`10 m/s`
- upload-tightening slowdown：关闭，`a2g_upload_slowdown_speed_mps=0`

### A2G 塑形权重调整（仅 v15 DRM-HO）

| 参数 | 冻结 v14 | v15 候选 | 原因 |
|---|---:|---:|---|
| `a2g_potential_weight` | 20 | 5 | 降低追随局部SNR梯度的绕飞压力 |
| `a2g_upload_margin_weight` | 100 | 20 | v14下1 s缺口单步惩罚为-0.1，是时间惩罚100倍；降至20后仍显著但不过度主导 |
| `a2g_upload_safety_margin_s` | 2 | 2 | 保持2 s安全裕量语义 |
| `upload_rate_weight` | 10 | 5 | 保留高A2G速率偏好，减少与upload-delay重复激励 |
| `upload_rate_reference_mb_s` | 10 | 10 | 保持速率归一化尺度一致 |
| `upload_delay_weight` | 10 | 10 | 所有学习器共有的上传时延塑形，为公平比较保持不变 |

其他 A2G-blind benchmark 的三项 A2G 权重仍全部为0。

## 5. 航向参数化澄清

v14 中连续学习器使用目标方位残差 ±30°，SA-D3QN 使用目标方位 ±30°
动作 mask。v15 曾尝试改为完整航向动作空间，但 absolute-heading actor 在
当前初始化与探索配置下无法进入首个巡检点验收圆盘：确定性评估从第 25
轮起始终为 `0/8` 巡检点、`0 MB` 上传并最终超时。v15 v4 因此恢复 v14
航向参数化：

- DRM-HO、EEGA-TD3、CAPUD-PPO、CA-TD3：恢复
  `target_bearing_residual` 与 ±30° residual cone；
- 连续算法仍返回 World 需要的绝对 `[speed, heading]` 动作，只是网络内部
  以目标方位为基准预测残差；
- SA-D3QN：保留 v15 的 8 航向 × 4 档速度动作 schema，但恢复 v14 的
  ±30° 目标方位 mask。

### v15 统一探索配置

| 学习器 | v15 探索配置 |
|---|---|
| DRM-HO / EEGA-TD3 / CA-TD3 | `scheduled_adaptive`；航向噪声 0.35 rad → 0.15 rad，速度噪声 1.5 → 0.75 m/s，65% episode 后到下限；每 50 episode 检测停滞，连续 3 次则乘 1.5，最高 2 倍 |
| CAPUD-PPO | 策略内 `policy_std`；初始 `log_std=[-1.2, 0.15]`，下限 `[-1.5, -0.4]`，`entropy_coef=0.02`；基础航向标准差约 3.5°，good-zone 约 8.0° |
| SA-D3QN | episode 线性 \(\epsilon:1\to0.15\)，前 65% episode 完成衰减，之后保持 0.15 |

## 6. 正式电磁地图前瞻：已按论文公式合入 v15

v15 新增独立 `variant="paper_lookahead"`，不改变 v14 的 `AB` 行为：

- 状态维度由 8 增至 **12**；
- \(J=8\) 个世界坐标候选方向，间隔45°；
- 每方向在 \(v_{\max}\Delta t=2\ \mathrm{m}\) 间隔处采样
  \(L=5\) 个点，最大前瞻距离10 m；
- 只有5个采样点全部位于运行区域内时该方向才参与；
- G2A方向为5点中断概率之和最小方向；
- A2G方向为5点平均可用上行速率最大方向；
- 状态加入两个2D单位方向向量：
  \(\mathbf e_{\mathrm{G2A}}\), \(\mathbf e_{\mathrm{A2G}}\)；
- 无待传数据时A2G方向置零；
- 方向仅作为状态信息，不限制连续动作空间。

为避免训练时逐点慢查询，`FinalRadioMaps` 已增加向量化 G2A/A2G batch
查询：G2A批量双线性插值，A2G对12扇区分别双线性插值后取最大速率。

## 7. v15 CAPUD-PPO 训练修复

v14 的 legacy 行为保持为 Trainer 默认值；以下修复仅在
`CAPUD_PPO_V15_PROFILE` 中启用：

| 参数 | v14 legacy | v15 修复 | 目的 |
|---|---:|---:|---|
| `capud_exploration_mode` | `legacy_post_sample` | `policy_std` | 自适应探索进入 PPO 高斯分布，执行动作与 log-prob 使用同一分布 |
| `capud_policy_std_gain` | 1 | 2 | 在策略分布内按 G2A SINR 分区调节探索强度 |
| `ppo_entropy_coef` | 0.01 | 0.02 | 防止后期策略分布塌缩 |
| `initial_log_std` | `(-1.4,-1.5)` | `(-1.2,0.15)` | 将基础速度/航向探索提高到约 3.0 m/s / 3.5° |
| `log_std_min` | `(-5,-5)` | `(-1.5,-0.4)` | 防止训练后期探索接近零 |
| `capud_auxiliary_reward_scale` | 1 | 0.01 | 与 World 的 `REWARD_SCALE` 统一 |
| `capud_zone_reward_magnitude` | 0.02 | 2.0 | 缩放后有效值仍为 ±0.02 |
| `capud_progress_reward_weight` | 0.02 | 0 | 删除与共享 progress 奖励重复的直飞激励 |
| `capud_outage_penalty_weight` | 0.05 | 5.0 | 缩放后有效值仍为 `-0.05 P_out` |
| `contiguous_outage_penalty_cap` | 无上限 | 无上限 | 与 EEGA/SA/DRM-HO 共用同一连续中断惩罚 |
| `infeasible_penalty` | 1000 | 1000 | 与 EEGA/SA/DRM-HO 共用同一终止惩罚 |
| `unvisited_point_penalty` | 0 | 0 | 不设置 CAPUD 专有未巡检惩罚 |

当前修复不向 CAPUD 单独增加方向性 G2A 状态，以免改变 A2G-blind 基线之间
的状态公平性；CAPUD 与 EEGA/SA 的共享奖励参数保持完全一致，保留的
auxiliary 项仅属于 CAPUD 原方法中的 G2A 通信分区奖励与中断奖励。

v15 SA-D3QN 已强制匹配
`hover + 8 航向 × {5,10,15,20} m/s` 新动作 schema，并恢复 v14 的
30° 目标方位 mask。

## 8. v15 正式实验入口

```bash
SIMULATION_PROTOCOL_VERSION=v15 python run_final_e5.py \
  --output_root journal_results/e5-official-v15-relative-heading-seed1-speedfloor10-unified-reward-v1 \
  --parallel 3 --plan_only
```

`run_final_e5.py` 在 v15 下自动：

- 选择 `simulation_protocol_v15` 参数和 seed=1 / 3000 episodes；
- 选择 `final_launch_profiles_v15.py`；
- 从官方 E5 矩阵移除 Distance-TSP+CA-TD3，共生成 5 个框架 × 3 档 = 15 个任务；
- 在子进程环境中继承 `SIMULATION_PROTOCOL_VERSION=v15`。

三机分工、各自输出根目录和 Windows/macOS 启动命令统一以
`V15_FORMAL_EXPERIMENT_READINESS.md` 的 “Three-machine assignment” 为准：
Mac 只运行 DRM-HO，Win1 运行 CAPUD-PPO 与 SA-D3QN，Win2 运行 EEGA-TD3
与 MCO-A*+EEAP-PSO。

## 9. 推送前检查

- v14 模型、run_config、metrics、eval/training history、trajectory 与日志
  将纳入版本归档；
- v14 source commit 固定为 `a5e9220`；
- 大型原始训练中间目录（尤其 QoS 扫描 6 GB 目录）不直接进入 Git，
  但 `eval_best` 模型、配置、历史和最终汇总会进入 compact archive；
- 生成 SHA-256 manifest 后随代码一起推送；
- 在正式启动 v15 前，必须重新生成 order cache 并记录实际运行 commit。
