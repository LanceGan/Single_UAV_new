# P3 v13 正式训练实验计划

## 1. 实验范围

本轮正式实验只包含五个学习型端到端框架：

- DRM-HO
- Distance-TSP + CA-TD3
- EEGA + TD3
- CAPUD-inspired PPO
- SA-D3QN

每个框架运行 Low、Medium、High 三档，共 15 个正式任务。

**MCO-A* + EEAP-PSO 不进入本轮正式训练。** MCO-A* 已恢复为严格原始版本；若其严格搜索无法找到 QoS 可行路径，应如实报告失败。

## 2. 冻结协议与 profile

- 协议版本：`paper-final-v12-b2-medium700-1000ep`
- Launch profile：`e5-official-v13-a2g-upload-feasibility`
- 数据时长：`delta_t = 0.1 s`
- 最长时间：`10000` steps，即 `1000 s`
- 最大速度：`20 m/s`
- 带宽：`2 MHz`
- 验收半径：`10 m`
- 到达方式：`endpoint`
- 地图：`results/radio_maps_v6_b2_dense`
- 地图查询：双线性插值
- G2A 中断阈值：`P_out >= 0.5`
- QoS：`C_max <= 5 s`
- 随机种子：`1`
- 正式训练轮数：`1000 episodes`
- 正式评估间隔：`25 episodes`
- 不启用预训练、MapGuide teacher 或 anchor

## 3. 本轮新增机制

仅 DRM-HO 启用：

- `a2g_upload_margin_weight = 100`
- `a2g_upload_safety_margin_s = 2`
- `a2g_upload_slowdown_speed_mps = 5`
- 正常阶段最低速度：`10 m/s`
- 上传紧张阶段最低速度：`5 m/s`

其他四种学习型基线：

- A2G-blind；
- `a2g_upload_margin_weight = 0`；
- `a2g_upload_slowdown_speed_mps = 0`；
- 最低速度保持 `5 m/s`；
- 航向限制统一为 `±30°`。

## 4. 三机分工

### Mac 本机

负责 DRM-HO：

| 算法 | Low | Medium | High |
|---|---:|---:|---:|
| DRM-HO | 任务 | 任务 | 任务 |

并发度：`3`。使用 CPU，避免 MPS 与另外两台机器的数值执行差异。

### Win1（GPU 6 GB）

负责 CAPUD 与 SA-D3QN：

| 算法 | Low | Medium | High |
|---|---:|---:|---:|
| CAPUD-inspired PPO | 任务 | 任务 | 任务 |
| SA-D3QN | 任务 | 任务 | 任务 |

并发度：`6`。使用 CUDA。

### Win2（无 GPU）

负责 Distance-TSP 与 EEGA：

| 算法 | Low | Medium | High |
|---|---:|---:|---:|
| Distance-TSP + CA-TD3 | 任务 | 任务 | 任务 |
| EEGA + TD3 | 任务 | 任务 | 任务 |

并发度：`6`。

### 预计耗时

按 100-episode 门禁单任务耗时线性估算：

- Mac / DRM-HO：约 6–7 小时；
- Win1 / CAPUD + SA-D3QN：约 2–3 小时；
- Win2 / Distance-TSP + EEGA：约 7–8 小时。

三机总 wall time 预计约 8 小时，瓶颈在 Win2。

## 5. 代码同步前置条件

启动前必须把当前 v13 代码和本计划提交并推送到 `origin/feat/final-mac`。

Win1、Win2 在各自分支执行：

```bash
git fetch origin
git merge origin/feat/final-mac
```

确认：

```bash
python -c "import final_launch_profiles as p; print(p.PROFILE_VERSION)"
```

输出必须是：

```text
e5-official-v13-a2g-upload-feasibility
```

三台机器必须使用同一 commit，禁止在实验过程中修改以下文件：

- `simulation_protocol.py`
- `final_launch_profiles.py`
- `training_reward.py`
- `td3_actor.py`
- `Train_SINR.py`
- `Train_CAPUD.py`
- `Train_D3QN.py`
- `World.py`
- `evaluate_policy.py`
- 两张 RadioMap 及对应配置

## 6. 启动命令

所有机器统一使用输出目录：

```text
journal_results/e5-official-v13-a2g-upload-feasibility-v1
```

### Mac

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v13-a2g-upload-feasibility-v1 \
  --levels low medium high \
  --pipeline drm_ho \
  --parallel 3 \
  --device cpu
```

### Win1

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v13-a2g-upload-feasibility-v1 \
  --levels low medium high \
  --pipeline capud_g2a_tsp_ppo \
  --pipeline sa_d3qn \
  --parallel 6 \
  --device cuda
```

如果六个 CUDA 进程同时启动导致 6 GB 显存不足，不要改算法参数；先向 Mac 报告 OOM，并把 `--parallel` 降到 `3`，保持 CAPUD 和 SA-D3QN 使用相同的 GPU 设备口径。

### Win2

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v13-a2g-upload-feasibility-v1 \
  --levels low medium high \
  --pipeline distance_tsp_ca_td3 \
  --pipeline eega_td3 \
  --parallel 6 \
  --device cpu
```

## 7. 环境变量

CPU 机器建议：

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
```

Windows PowerShell 对应：

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"
$env:PYTHONUNBUFFERED="1"
```

## 8. 正式监控点

每台机器在以下节点保存一次状态快照：

- episode 250
- episode 500
- episode 750
- episode 1000

每个快照至少记录：

| 指标 | 说明 |
|---|---|
| `last_evaluated_episode` | 最后评估轮次 |
| `eval_best_episode` | 当前最佳 checkpoint |
| `visited_inspection_points` | 最佳巡检点数 |
| `uploaded_mb` | 最佳上传量 |
| `T` | 飞行时间 |
| `tau` | 传输时延 |
| `T + tau` | 联合目标 |
| `C_max` | 最长连续中断 |
| `qos_feasible` | QoS 是否满足 |
| `boundary_violations` | 边界碰撞次数 |

特别关注 DRM-HO High：

- 100-episode 短测得 `C_max = 8.4 s`；
- 正式训练中必须观察 `C_max` 是否降到 5 s 以下；
- 若长时间高于 5 s，不得改写约束或删除违约结果。

## 9. 停止规则

正常情况下运行满 1000 episodes，不因暂时的性能平台期提前停止。

只有下列情况可以停止并向 Mac 报告：

1. 进程崩溃或 OOM；
2. run_config 与 v13 profile 不一致；
3. 三档在至少 300 episodes 后仍全部为 0/8；
4. 数据文件持续损坏或地图哈希不一致；
5. 用户明确要求停止。

基线完成不了全部巡检点或 QoS 不可行，本身不是停止条件；这是允许出现并需要如实报告的实验结果。

## 10. 结果交付

每个任务必须推送：

- `run_config.json`
- `eval_history.json`
- `training_history.npz`
- `UAV_TD3_improved.npz`
- `models/*eval_best*`
- `stdout.log`
- 最终 `metrics.json` 和 `trajectory.npz`

每台机器完成后推送自己的分支：

- Win1：`feat/win1`
- Win2：`feat/win2`
- Mac：`feat/final-mac`

不要只推送图片；必须保留 actor、配置和训练历史。

## 11. 正式验收口径

最终结果至少报告：

- 8/8 巡检；
- `1000/1000 MB` 上传；
- `T`、`tau`、`T + tau`；
- `C_max <= 5 s`；
- 平均上行速率；
- 边界碰撞；
- 巡检顺序；
- 是否为完整且 QoS 可行的轨迹。

不完整轨迹必须明确标记为 infeasible，不能与完整轨迹放在同一数值比较中。

## 12. 短测参考

100-episode 门禁结果位于：

```text
journal_results/e5-v13-a2g-upload-feasibility-gate-100ep-v1/gate_summary.csv
```

该结果只用于启动门禁，不得替代 1000-episode 正式结果。
