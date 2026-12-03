# E5 最终三机实验分配

本文件冻结 `e5-official-v4-dense` 的正式 E5 执行协议。正式 E5 是八条
**自包含 pipeline**，不再从旧 E1/E3 目录借用 actor。所有学习任务必须
由 `final_launch_profiles.py` 生成命令，并由同一 profile 校验完成状态。

> **训练策略暂缓启动：** 当前已切换到 dense B10 地图
> (`paper-final-v3-b10-dense`)，但六种 DRL 的预训练、教师和奖励策略仍在
> 审核调整。下文的旧 profile 参数只记录此前 B20/B10 运行，不得在策略修订
> 完成前直接启动新实验。

Windows 机器拉取 `feat/final-mac` 时必须保留本地未提交改动，禁止
`reset --hard`、`checkout --` 或批量覆盖。

## 0. 纯算法稳定性修复与门禁结果

四个失败实验已完成纯算法稳定性修复，没有加入推理期 MapGuide 接管、
路径替换或“共同安全恢复层”。修复只作用于 actor 参数化、动作掩码、
监督初始化、优化器和训练稳定性。

所有学习器的验收半径统一使用协议米制 `acceptance_radius_m=10`。训练、
内部评估和独立复评不得再做 `/100` 归一化换算。

`repair-gates-v4` 是历史 B20 门禁，不能作为 B10 正式结果。切换为
10 MHz 后必须重新运行导航门禁。历史 B20 结果如下：

| Pipeline | 在线 eval-best | 巡检/上传 | QoS | `T` | `tau` | 最长连续中断 |
|---|---:|---|---|---:|---:|---:|
| Communication-TSP + CA-TD3 | ep25 | 8/8、450 MB | 可行 | 467.5 s | 25.8 s | 1.236 s |
| Distance-TSP + CA-TD3 | ep100 | 8/8、450 MB | 可行 | 446.9 s | 25.9 s | 2.562 s |
| EEGA + TD3 | ep45 | 8/8、450 MB | 可行 | 457.7 s | 25.9 s | 2.111 s |
| SA-D3QN | ep100 | 8/8、450 MB | 可行 | 358.0 s | 26.1 s | 4.878 s |

四条 gate 的部署评估均为确定性 actor，不运行 MapGuide，也不加探索噪声。
预训练 `episode=0` 只作为 provenance 和初始化，不参与 `eval_best` 排名。
上表是稳定性门禁结果，不等同于 Low/Medium/High 的 3000-episode 正式结果；
B10 正式训练必须写入全新的
`journal_results/e5-official-v5-dense` 输出根。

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
| CAPUD | Distance-TSP | CAPUD-inspired PPO |
| SA-D3QN | distance-only SA | D3QN |
| Wu et al. | Wu A*+PSO 自身顺序 | Wu A* + PSO |

共 24 个实例：21 个学习实例和 3 个确定性实例。

## 2. 冻结的学习 profile

| Profile | 输入 | 关键设置 |
|---|---|---|
| `ca_td3` | 双地图 8D | 30° target-bearing residual，4000 updates，anchor 5，MapGuide/BC |
| `ca_td3_repair` | 双地图 8D | 180° residual，8000 updates，anchor 10，远距离 5 m/s 下限，actor LR `1e-5`，每 2 次 critic update 更新 actor，best-state 回滚 |
| `eega_td3_repair` | G2A-only 7D | 与 `ca_td3_repair` 相同的稳定性修复；无在线 MapGuide/BC |
| `capud_ppo` | G2A-only 7D | 20° residual，4000 updates，anchor 1，CAPUD 通信分区奖励 |
| `sa_d3qn_repair` | G2A-only 7D、33 动作 | 8000 updates，anchor 20，LR `2e-5`；远距离禁 hover，只允许目标方位 ±30° 动作；best-state 回滚 |

所有 profile 统一使用：

```text
acceptance_radius_m = 10
arrival_mode = endpoint
episodes = 3000
eval_interval = 25
```

`target_bearing_residual` 只改变 actor 内部参数化；传给 `World` 的动作
仍然是绝对 `[speed, heading]`。

`safe_navigation_pretraining` 只在训练开始时采集一次完整 G2A-aware、
A2G-blind 轨迹用于 actor 监督初始化。评估和部署只调用学习到的 actor，
不存在运行期教师规划或规则路径接管。

## 3. 输出根和顺序冻结

正式输出根统一为：

```text
journal_results/e5-official-v5-dense
```

在任何机器启动前，先在 Mac 生成并冻结完整顺序：

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v5-dense \
  --levels low medium high \
  --plan_only
```

该命令生成：

```text
journal_results/e5-official-v5-dense/orders.json
journal_results/e5-official-v5-dense/matrix_manifest.json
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
  --output_root journal_results/e5-official-v5-dense/win1 \
  --pipeline drm_ho \
  --pipeline capud_distance_tsp_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cuda
```

6 GB 显存下最多 3 个 CUDA worker。CUDA OOM 时先降至 2，不得修改
episode、horizon、网络宽度、seed 或 evaluation interval。

### Win2

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v5-dense/win2 \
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
正式 `eval_best` 必须来自 `episode > 0` 的在线训练 checkpoint；预训练
`episode=0` 仅可记录为初始化参考。同步工具和完成校验会拒绝 ep0 best。
任务最终不可行时保留真实状态，不能填目标值。

每台机器完成后按以下顺序同步：

1. 用 `build_final_sync_bundle.py` 导出 `eval_best` actor；
2. 同时同步 `run_config.json`、`eval_history.json`、
   `training_history.npz`、日志和 SHA-256 manifest；
3. Mac 校验 commit、`e5-official-v4-dense` profile、地图 SHA、episode 数和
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
  --output_root journal_results/e5-official-v5-dense \
  --levels low medium high \
  --plan_only
```

检查各机器 manifest 中 pipeline、顺序、profile、输出路径和
`--a2g_blind` 均正确。B10 的 100-episode gate 需要重新运行；不得把历史
B20 `repair-gates-v4` 结果当作 B10 结果。正式训练必须使用全新输出根，
并在 250/500/1000 episode 等里程碑复核巡检完成率、上传量和
longest contiguous outage。
