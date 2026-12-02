# E5 最终三机实验分配

本文件冻结 `e5-official-v1` 的正式 E5 执行协议。正式 E5 是八条
**自包含 pipeline**，不再从旧 E1/E3 目录借用 actor。所有学习任务必须
由 `final_launch_profiles.py` 生成命令，并由同一 profile 校验完成状态。

Windows 机器拉取 `feat/final-mac` 时必须保留本地未提交改动，禁止
`reset --hard`、`checkout --` 或批量覆盖。

## 0. 正式训练决定与门禁结果

100-episode navigation gate 已完成：

| Pipeline | Gate 结果 | 正式训练决定 |
|---|---|---|
| DRM-HO | pass | 进入 3000 episodes |
| EEGA | pass | 进入 3000 episodes |
| Distance-TSP | regressed | 按用户决定直接进入 3000 episodes，观察长训练恢复 |
| SA-D3QN | regressed | 按用户决定直接进入 3000 episodes，观察长训练恢复 |

Communication-TSP、CAPUD 和两个确定性基线此前已具备运行条件。正式训练
期间保留每 25 episodes 的评估、全部在线 checkpoint 和 best-effort
`eval_best`；若基线最终仍不可行，必须保留失败状态。

### 奖励口径

正式三机 E5 统一使用 `current` reward profile。`progress4` 和
`strong_progress` 仅用于单变量诊断，不得进入正式 E5 主表，也不得只在
SA-D3QN 中单独启用。当前 `Train_D3QN.py` 不增加 reward profile 开关，
保持默认的正式奖励逻辑；若以后需要 D3QN 奖励消融，由 Mac 侧统一实现并
增加测试，不能由 Win2 单独实现。

Windows 交接文件名：

- Win1 与 Mac 使用现有 `win-mac.md`；
- Win2 的本地同步文档改名为 `win2-mac.md`，避免合入时发生同路径冲突。

## 1. 冻结的 E5 pipeline

| Pipeline | 巡检顺序 | 执行方法 |
|---|---|---|
| DRM-HO | PRIGA | CA-TD3 |
| Distance-TSP | Distance-TSP | CA-TD3 |
| Communication-TSP | Communication-oriented TSP | CA-TD3 |
| MCO-A* | MCO/EEAP-PSO 自身顺序 | MCO-A* + EEAP-PSO |
| EEGA | EEGA | TD3 |
| CAPUD | PRIGA | CAPUD-inspired PPO |
| SA-D3QN | distance-only SA | D3QN |
| Wu et al. | Wu A*+PSO 自身顺序 | Wu A* + PSO |

共 24 个实例：21 个学习实例和 3 个确定性实例。

## 2. 冻结的学习 profile

| Profile | 输入 | 关键设置 |
|---|---|---|
| `ca_td3` | 双地图 8D | 30° target-bearing residual，4000 updates，anchor 5，MapGuide/BC |
| `eega_td3` | G2A-only 7D | 30° residual，4000 updates，anchor 5，无 MapGuide 示范 |
| `capud_ppo` | G2A-only 7D | 20° residual，4000 updates，anchor 1，CAPUD 通信分区奖励 |
| `sa_d3qn` | G2A-only 7D、33 动作 | 8000 updates，anchor 10，outage weight 2，ε 从 1 衰减至 0.05 |

所有 profile 统一使用：

```text
acceptance_radius_m = 10
arrival_mode = endpoint
episodes = 3000
eval_interval = 25
```

`target_bearing_residual` 只改变 actor 内部参数化；传给 `World` 的动作
仍然是绝对 `[speed, heading]`。

## 3. 输出根和顺序冻结

正式输出根统一为：

```text
journal_results/e5-official-v2
```

在任何机器启动前，先在 Mac 生成并冻结完整顺序：

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v2 \
  --levels low medium high \
  --plan_only
```

该命令生成：

```text
journal_results/e5-official-v2/orders.json
journal_results/e5-official-v2/matrix_manifest.json
```

`orders.json` 的 source fingerprint 包含 `run_final_e5.py`、
`final_launch_profiles.py`、顺序求解器、仿真协议和两张 radio map。
任何相关源码发生变化后都必须重新冻结，不能边运行边重算顺序。

## 4. 三机分配

不得把一个 pipeline 的 Low/Medium/High 拆到不同机器。

| 机器 | 并发上限 | 负责 |
|---|---:|---|
| Win1 | 3 个 CUDA 进程 | DRM-HO、CAPUD，共 6 个实例 |
| Win2 | 3 个 CPU worker | Distance-TSP、SA-D3QN、MCO-A*，共 9 个实例 |
| Mac | 9 个单线程进程 | Communication-TSP、EEGA、Wu，共 9 个实例 |

三台机器合计 24 个实例：21 个学习实例和 3 个确定性 MCO 实例。Wu 的
3 个确定性实例由 Mac 队列执行。

### Win1

先把 Mac 冻结的 `orders.json` 放到对应输出根，再执行：

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v2/win1 \
  --pipeline drm_ho \
  --pipeline capud_priga_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cuda
```

6 GB 显存下最多 3 个 CUDA worker。CUDA OOM 时先降至 2，不得修改
episode、horizon、网络宽度、seed 或 evaluation interval。

### Win2

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v2/win2 \
  --pipeline distance_tsp_ca_td3 \
  --pipeline sa_d3qn \
  --pipeline mco_astar_eeap_pso \
  --levels low medium high \
  --parallel 3 \
  --device cpu
```

### Mac

Mac 队列负责三条 pipeline：

```bash
python3 run_final_mac_queue.py --plan_only
python3 run_final_mac_queue.py --workers 9
```

队列包含：

```text
E5 communication_tsp_ca_td3 low/medium/high
E5 eega_td3                  low/medium/high
E5 wu_astar_pso              low/medium/high
```

Wu 的巡检顺序由 Wu A*-PSO 自己搜索，不得用 PRIGA 顺序代替。

## 5. 完成和同步

学习任务完成不要求最终结果一定 QoS 可行。`eval_best` 采用 best-effort：

1. 完整任务优先；
2. 巡检点更多；
3. 上传量更大；
4. QoS 可行优先；
5. QoS 不可行时超限更小；
6. 最后比较 `T + tau`。

旧配置、预训练 checkpoint 或 diagnostic checkpoint 不能冒充正式结果。
任务最终不可行时保留真实状态，不能填目标值。

每台机器完成后按以下顺序同步：

1. 用 `build_final_sync_bundle.py` 导出 `eval_best` actor；
2. 同时同步 `run_config.json`、`eval_history.json`、
   `training_history.npz`、日志和 SHA-256 manifest；
3. Mac 校验 commit、`e5-official-v1` profile、地图 SHA、episode 数和
   checkpoint 文件；
4. 用统一命令重评；
5. 只有重评结果进入最终 JSON/CSV 和论文。

## 6. 启动前检查

必须全部通过后才能进入正式实验：

```bash
python3 -m pytest -q \
  tests/test_final_launch_profiles.py \
  tests/test_final_e5_matrix.py \
  tests/test_run_final_mac_queue.py \
  tests/test_run_final_components.py \
  tests/test_build_final_sync_bundle.py

python3 run_final_e5.py \
  --output_root journal_results/e5-official-v2 \
  --levels low medium high \
  --plan_only
```

检查各机器 manifest 中 pipeline、顺序、profile、输出路径和
`--a2g_blind` 均正确。100-episode gate 已完成；Distance-TSP 和
SA-D3QN 的 regressed 状态按用户决定接受，不阻塞本次 3000-episode
正式训练，但必须在 250/500/1000 episode 等里程碑重点复核。
