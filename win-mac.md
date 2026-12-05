# Windows ↔ Mac 正式 E5 交接

> **Historical launch instructions.** Use
> `E5_FORMAL_TRAINING_PLAN_V12.md`,
> `E5_FINAL_SIX_ASSIGNMENT.md`, and
> `DRL_TRAINING_PROTOCOL_V12.md` for the active common-guidance protocol.

分支：`feat/final-mac`

协议：`paper-final-v3-b10-dense`

启动 profile：`e5-official-v6-map-aware`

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

## 1.1 已冻结的训练协议

六种方法均从随机初始化开始，不使用数据驱动的导航预训练、navigation
anchor、G2A-safe teacher 或 MapGuide/BC。只有 DRM-HO 使用 24D 双地图
局部前瞻：8 个目标方向各查询 5 个控制步之后的位置，即 10 m，同时读取
G2A 中断概率与 A2G 平均 SNR。其余方法保持 7D/8D 当前位置观测，radio map
只通过训练奖励进入基线。

训练、内部评估和独立复评的验收半径都直接使用 `10 m`，不能再除以 100。

正式评估和部署调用确定性、无教师 actor。只有正 episode 的在线评估可以
成为 `eval_best`。训练奖励、地图行为指标和 checkpoint 选择规则见
`DRL_TRAINING_PROTOCOL_V6.md`。

`repair-gates-v4` 是历史 20 MHz 门禁，不能用于本轮。新的
`e5-official-v6-map-aware` DRM-HO 三维 100-episode 门禁已经通过，结果见：

```text
journal_results/e5-official-v6-map-aware/drm-lookahead-gates-v1/gate_summary.json
journal_results/e5-official-v6-map-aware/drm-lookahead-gates-v1/gate_summary.csv
```

短跑中的 QoS 失败和后期退化均保留，不属于执行故障，也不能在正式训练中
通过教师或规则修复。

## 2. 启动前同步

Mac 已冻结完整顺序。Windows 拉取后先用以下命令复核：

```bash
python3 run_final_e5.py \
  --output_root journal_results/e5-official-v6-map-aware \
  --levels low medium high \
  --plan_only
```

Windows 每台机器都必须使用与 Mac 完全相同的
`journal_results/e5-official-v6-map-aware/orders.json`。各机器把它放到自己的
`run_final_e5.py --output_root` 根目录下。

Windows checkout 必须保持 LF 行尾。建议仓库本地配置：

```bat
git config core.autocrlf input
```

否则 `order_source_fingerprint()` 会因 CRLF 与 Mac 不一致而拒绝执行。

## 3. Win1

先复制冻结顺序：

```bash
python -c "from pathlib import Path; import shutil; p=Path('journal_results/e5-official-v6-map-aware/win1'); p.mkdir(parents=True, exist_ok=True); shutil.copy2('journal_results/e5-official-v6-map-aware/orders.json', p/'orders.json')"
```

然后启动 6 个学习任务：

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v6-map-aware/win1 \
  --pipeline drm_ho \
  --pipeline capud_g2a_tsp_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cuda
```

6 GB 显存最多运行 3 个训练进程。CUDA OOM 时只降低并发，不降低训练协议。

## 4. Win2

Win2 的独立交接文件是 `win2-mac.md`。先复制冻结顺序：

```bash
python -c "from pathlib import Path; import shutil; p=Path('journal_results/e5-official-v6-map-aware/win2'); p.mkdir(parents=True, exist_ok=True); shutil.copy2('journal_results/e5-official-v6-map-aware/orders.json', p/'orders.json')"
```

然后启动 9 个任务：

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
bundle 中的 `e5-official-v6-map-aware` profile、地图哈希、顺序、episode 数和
checkpoint 哈希核验后，再做统一 CPU 复评。

输出根统一为：

```text
journal_results/e5-official-v6-map-aware/
```

`repair-gates-v2*` 属于失败的旧门禁，`repair-gates-v3` 未包含 D3QN
半径口径修正；`e5-official-v1`、旧的
`v5-*`、`formal-v*`、`final-v6` 和 `v6-e5` 只能作为历史 provenance，
不得默认混入本轮正式 E5 表格或图。
