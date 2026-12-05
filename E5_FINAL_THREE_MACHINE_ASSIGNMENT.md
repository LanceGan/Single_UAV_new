# E5 最终三机实验分配

> **已被 `E5_FINAL_SIX_ASSIGNMENT.md` 取代。** 本文件保留为八方法历史
> 方案；正式主表已经冻结为六个方法，当前 Profile 为
> `e5-official-v11-drm-guided-no-lookahead`。

本文件冻结 `e5-official-v6-map-aware` 的正式 E5 执行协议。正式 E5 是八条
**自包含 pipeline**，不再从旧 E1/E3 目录借用 actor。所有学习任务必须
由 `final_launch_profiles.py` 生成命令，并由同一 profile 校验完成状态。

当前协议使用 dense B10 地图 (`paper-final-v3-b10-dense`)。只有 DRM-HO
使用双地图局部前瞻；不设置组件消融；六种 DRL 都记录 G2A/A2G 地图行为指标。

**v6 DRM-HO 运行门禁已通过。** 新的 24D 双地图前瞻和取消预训练已跑满
Low/Medium/High 三档 100 episodes，三档都能完成 8/8 巡检和完整上传并
保存在线 checkpoint。Low 的 `eval_best` QoS 可行；Medium/High 仍为
QoS 不可行，作为真实结果保留，不阻塞正式训练。

Windows 机器拉取 `feat/final-mac` 时必须保留本地未提交改动，禁止
`reset --hard`、`checkout --` 或批量覆盖。

## 0. 纯算法稳定性修复与门禁结果

四个失败实验已完成纯算法稳定性修复，没有加入推理期 MapGuide 接管、
路径替换或“共同安全恢复层”。修复只作用于 actor 参数化、动作掩码、
监督初始化、优化器和训练稳定性。

所有学习器的验收半径统一使用协议米制 `acceptance_radius_m=10`。训练、
内部评估和独立复评不得再做 `/100` 归一化换算。

每次评估额外记录：平均 G2A 中断概率、高中断区时间比例、高中断区飞行
距离、上传活跃时长、上传阶段 A2G 速率均值/中位数/10–90 分位、高上行
速率时间比例，以及上传阶段平均 A2G SNR 和 G2A 中断概率。

`repair-gates-v4` 是历史 B20 门禁，不能作为 B10 正式结果。历史 B20
结果如下：

| Pipeline | 在线 eval-best | 巡检/上传 | QoS | `T` | `tau` | 最长连续中断 |
|---|---:|---|---|---:|---:|---:|
| Communication-TSP + CA-TD3 | ep25 | 8/8、450 MB | 可行 | 467.5 s | 25.8 s | 1.236 s |
| Distance-TSP + CA-TD3 | ep100 | 8/8、450 MB | 可行 | 446.9 s | 25.9 s | 2.562 s |
| EEGA + TD3 | ep45 | 8/8、450 MB | 可行 | 457.7 s | 25.9 s | 2.111 s |
| SA-D3QN | ep100 | 8/8、450 MB | 可行 | 358.0 s | 26.1 s | 4.878 s |

四条 gate 的部署评估均为确定性 actor，不运行 MapGuide，也不加探索噪声。
预训练 `episode=0` 只作为 provenance 和初始化，不参与 `eval_best` 排名。
上表仅是历史稳定性门禁，不等同于 Low/Medium/High 的正式结果。

### B10 六方法三维短跑门禁（v5 历史）

下表是 `e5-official-v5-dense` 的历史门禁，仅用于说明当时六种方法都具备
短跑执行能力；不能作为 v6 DRM-HO 结果：

```text
journal_results/e5-official-v5-dense/short-run-gate-summary.json
journal_results/e5-official-v5-dense/short-run-gate-summary.csv
```

- 18/18 个任务正常退出并完成 100 episodes；
- 18/18 个输出通过 protocol/profile 检查，并存在在线 `eval_best`
  checkpoint；
- 六种方法每一种至少在一个数据档完成 8/8 巡检和完整 payload 上传；
- QoS 不可行和后期策略退化均保留为真实观察，不允许用教师修复；
- 当时审计结果曾为 `formal_training_ready=true`。

v6 将 DRM-HO 改为 24D 双地图 10 m 前瞻，并取消预训练和 anchor，因此它的
三档 100-episode 门禁必须用
`journal_results/e5-official-v6-map-aware/drm-lookahead-gates-v1/` 重新
判定。其他五种基线仍保持原观测结构，仍需如实保留 QoS 失败。
正式 E5 必须写入全新的机器输出根。

v6 DRM-HO 门禁结果：

| Level | Best ep. | 巡检/上传 | QoS | `T+tau` | `Cmax` |
|---|---:|---|---|---:|---:|
| Low | 100 | 8/8、450 MB | yes | 941.6 s | 3.957 s |
| Medium | 5 | 8/8、900 MB | no | 466.2 s | 21.328 s |
| High | 75 | 8/8、1500 MB | no | 1093.1 s | 9.816 s |

三档最后一次在线评估仍都完成 8/8，运行门禁均为 `pass`。Medium/High 的
QoS 失败说明 100-episode 短跑还不能证明最终收敛；正式训练仍必须保留
失败，并以最终统一复评结果为准。

### 奖励口径

正式三机 E5 统一使用 v6 dense-map training reward：

- signed progress weight `4.0`；
- dense G2A outage-risk weight `20.0`；
- upload waiting penalty `10.0`；
- A2G-aware methods use upload-rate shaping weight `5.0`, reference
  `10 MB/s`；
- A2G-blind methods receive no A2G rate reward；
- evaluation remains the original `T + tau` with the 5 s contiguous-outage
  constraint.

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
| CAPUD | G2A-aware TSP | CAPUD-inspired PPO |
| SA-D3QN | distance-only SA | D3QN |
| Wu et al. | Wu A*+PSO 自身顺序 | Wu A* + PSO |

共 24 个实例：21 个学习实例和 3 个确定性实例。

Wu 基线固定使用 `constraint_mode=p3_budget`、worst-case RSRP 门限
`-100 dBm`、`association=dual_quality` 和原论文能量目标。`-100 dBm`
是 dense B10 地图的连通性适配；最终可行性仍按 2 m 执行轨迹上的
`C_max <= 5 s` 检查。该适配写在
`WU_ASTAR_PSO_BASELINE.md` 和每个 `run_config.json` 中。

## 2. 冻结的学习 profile

| Profile | 输入 | 关键设置 |
|---|---|---|
| `ca_td3` | 双地图 24D | 只有 DRM-HO 使用；8 个目标方向各看 5 步（10 m），同时读取 A2G 平均 SNR 与 G2A 中断概率；无预训练、无 anchor、无教师；远距离最低速度 5 m/s |
| `ca_td3_repair` | 双地图 8D | 无预训练、无 anchor、无 MapGuide/BC；30° residual，远距离 5 m/s 下限，actor LR `1e-4` |
| `eega_td3_repair` | G2A-only 7D | 无预训练、无 anchor、无 MapGuide/BC；30° residual |
| `capud_ppo` | G2A-only 7D | 无预训练/anchor；20° residual，CAPUD 通信分区奖励；G2A-aware TSP 顺序 |
| `sa_d3qn_repair` | G2A-only 7D、33 动作 | 无预训练/anchor；LR `1e-4`；目标方位 ±30° 动作 mask；best-state 回滚 |

所有学习型方法均从随机初始化开始，不使用目标方向监督、
G2A-safe teacher、navigation anchor 或 MapGuide/BC 演示。

所有 profile 统一使用：

```text
acceptance_radius_m = 10
arrival_mode = endpoint
episodes = 3000
eval_interval = 25
```

`target_bearing_residual` 只改变 actor 内部参数化；传给 `World` 的动作
仍然是绝对 `[speed, heading]`。

主实验不启用 `safe_navigation_pretraining`。评估和部署只调用学习到的
actor，不存在运行期教师规划或规则路径接管。

## 3. 输出根和顺序冻结

正式输出根统一为：

```text
journal_results/e5-official-v6-map-aware
```

Mac 已生成并冻结完整顺序。复核命令：

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v6-map-aware \
  --levels low medium high \
  --plan_only
```

该命令生成：

```text
journal_results/e5-official-v6-map-aware/orders.json
journal_results/e5-official-v6-map-aware/matrix_manifest.json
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

先把仓库内冻结的 `orders.json` 复制到 Win1 输出根：

```bash
python -c "from pathlib import Path; import shutil; p=Path('journal_results/e5-official-v6-map-aware/win1'); p.mkdir(parents=True, exist_ok=True); shutil.copy2('journal_results/e5-official-v6-map-aware/orders.json', p/'orders.json')"
```

然后执行：

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v6-map-aware/win1 \
  --pipeline drm_ho \
  --pipeline capud_g2a_tsp_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cuda
```

6 GB 显存下最多 3 个 CUDA worker。CUDA OOM 时先降至 2，不得修改
episode、horizon、网络宽度、seed 或 evaluation interval。

### Win2

```bash
python -c "from pathlib import Path; import shutil; p=Path('journal_results/e5-official-v6-map-aware/win2'); p.mkdir(parents=True, exist_ok=True); shutil.copy2('journal_results/e5-official-v6-map-aware/orders.json', p/'orders.json')"
```

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v6-map-aware/win2 \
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
3. Mac 校验 commit、`e5-official-v6-map-aware` profile、地图 SHA、episode 数和
   checkpoint 文件；
4. 用统一命令重评；
5. 只有重评结果进入最终 JSON/CSV 和论文。

## 6. 启动前检查

必须全部通过后才能进入正式实验：

```bash
python3 -m pytest -q

python3 run_final_e5.py \
  --output_root journal_results/e5-official-v6-map-aware \
  --levels low medium high \
  --plan_only

python3 run_e5_navigation_gate.py \
  --pipeline drm_ho \
  --level low --level medium --level high \
  --gate-root journal_results/e5-official-v6-map-aware/drm-lookahead-gates-v1 \
  --plan_only
```

检查各机器 manifest 中 pipeline、顺序、profile、输出路径和
`--a2g_blind` 均正确。全量测试必须通过；DRM-HO 的 v6 三维 100-episode
门禁必须成功跑满并检查 `eval_best`、checkpoint 和地图观测配置。不得把历史
B20、`e5-official-v5-dense` 或 v6 短跑 checkpoint 当作正式结果。正式训练
必须在 100/250/500/1000 episodes 等里程碑复核巡检完成率、上传量和
longest contiguous outage。
