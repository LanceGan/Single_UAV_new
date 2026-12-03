# Windows ↔ Mac 正式 E5 交接

分支：`feat/final-mac`

协议：`paper-final-v1`

启动 profile：`e5-official-v2-repair`

权威任务分配：`E5_FINAL_THREE_MACHINE_ASSIGNMENT.md`

## 1. 当前原则

正式 E5 是八条自包含 pipeline，不再让 E5 复用旧 E1/E3 actor。

| 机器 | 负责 pipeline | 并发 |
|---|---|---:|
| Win1 | DRM-HO、CAPUD | 3 个 CUDA worker |
| Win2 | Distance-TSP、SA-D3QN、MCO-A* | 3 个 CPU worker |
| Mac | Communication-TSP、EEGA、Wu | 9 个单线程 worker |

所有学习命令由 `final_launch_profiles.py` 生成并校验。不得手工修改 episode、
horizon、seed、地图、动作输出或 evaluation interval。

## 1.1 纯算法稳定性修复

本轮修复不加入推理期 MapGuide 接管、规则路径替换或共同安全恢复层。
分别采用以下学习器修复：

- CA-TD3：180° target-bearing residual、8000 次离线导航初始化、
  anchor 10、远距离 5 m/s 速度下限、actor LR `1e-5`、低频 actor
  update，以及评估退化时回滚到在线 best policy；
- EEGA + TD3：G2A-only 7D，使用与 CA-TD3 相同的稳定性参数；
- SA-D3QN：8000 次 G2A 风险监督初始化、anchor 20、LR `2e-5`、
  远距离禁 hover、只允许目标方位 ±30° 动作，以及 best-state 回滚。

训练、内部评估和独立复评的验收半径都直接使用 `10 m`，不能再除以 100。

离线初始化只生成 actor 初始权重。正式评估和部署调用确定性 actor，
不运行 MapGuide。预训练 ep0 只写入 provenance，不能成为 `eval_best`。

`repair-gates-v4` 的四条 100-episode low-load gate 已全部通过：

| Pipeline | 在线 best | 巡检/上传 | QoS | `T+tau` | 最长连续中断 |
|---|---:|---|---|---:|---:|
| Communication + CA-TD3 | ep25 | 8/8、450 MB | 可行 | 493.3 s | 1.236 s |
| Distance + CA-TD3 | ep100 | 8/8、450 MB | 可行 | 472.8 s | 2.562 s |
| EEGA + TD3 | ep45 | 8/8、450 MB | 可行 | 483.6 s | 2.111 s |
| SA-D3QN | ep100 | 8/8、450 MB | 可行 | 384.1 s | 4.878 s |

这些是稳定性门禁，不是最终三档 3000-episode 结果。

## 2. 启动前同步

Mac 先冻结完整顺序：

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v3-repair-formal \
  --levels low medium high \
  --plan_only
```

Windows 每台机器都必须使用与 Mac 完全相同的
`journal_results/e5-official-v3-repair-formal/orders.json`。各机器把它放到自己的
`run_final_e5.py --output_root` 根目录下。

Windows checkout 必须保持 LF 行尾。建议仓库本地配置：

```bat
git config core.autocrlf input
```

否则 `order_source_fingerprint()` 会因 CRLF 与 Mac 不一致而拒绝执行。

## 3. Win1

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v3-repair-formal/win1 \
  --pipeline drm_ho \
  --pipeline capud_priga_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cuda
```

6 GB 显存最多运行 3 个训练进程。CUDA OOM 时只降低并发，不降低训练协议。

## 4. Win2

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v3-repair-formal/win2 \
  --pipeline distance_tsp_ca_td3 \
  --pipeline sa_d3qn \
  --pipeline mco_astar_eeap_pso \
  --levels low medium high \
  --parallel 3 \
  --device cpu
```

## 5. 结果完成与同步

学习任务跑满 3000 episodes、每 25 episodes 评估一次，并产生 best-effort
`eval_best`。结果可以不完整或 QoS 不可行，但必须保留真实状态，不能把失败结果
改写成目标值。

每个 run 同步：

```text
run_config.json
eval_history.json
training_history.npz
stdout/log
eval_best actor
training/final checkpoints
```

用 `build_final_sync_bundle.py` 生成 actor bundle 和 SHA-256 manifest。Mac 按
bundle 中的 `e5-official-v2-repair` profile、地图哈希、顺序、episode 数和 checkpoint
哈希核验后，再做统一 CPU 复评。

输出根统一为：

```text
journal_results/e5-official-v3-repair-formal/
```

`repair-gates-v2*` 属于失败的旧门禁，`repair-gates-v3` 未包含 D3QN
半径口径修正；`e5-official-v1`、旧的
`v5-*`、`formal-v*`、`final-v6` 和 `v6-e5` 只能作为历史 provenance，
不得默认混入本轮正式 E5 表格或图。
