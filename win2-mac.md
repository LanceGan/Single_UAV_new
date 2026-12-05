# Win2 正式 E5 启动与同步

> **Historical launch instructions.** Use
> `E5_FORMAL_TRAINING_PLAN_V11.md`,
> `E5_FINAL_SIX_ASSIGNMENT.md`, and
> `DRL_TRAINING_PROTOCOL_V11.md` for the active DRM-HO guidance protocol.

分支：`feat/final-mac`

协议：`paper-final-v3-b10-dense`

启动 profile：`e5-official-v6-map-aware`

权威任务分配：`E5_FINAL_THREE_MACHINE_ASSIGNMENT.md`

训练协议与短跑审计：`DRL_TRAINING_PROTOCOL_V6.md`

## 启动条件

新的 `e5-official-v6-map-aware` DRM-HO 三维 100-episode 门禁已经通过。
DRM-HO 使用 24D 双地图 10 m 前瞻；Win2 负责的基线保持 7D/8D 当前位置
观测，radio map 仅通过奖励进入训练。可以等待 Mac 推送通过门禁的 commit 后
按任务表启动正式训练。

Win2 负责三条自包含 pipeline，共 9 个实例：

- Distance-TSP + CA-TD3：Low/Medium/High；
- SA-D3QN：Low/Medium/High；
- MCO-A* + EEAP-PSO：Low/Medium/High。

CPU 并发上限为 3。不得把一个 pipeline 的三档拆到不同机器，也不得手工
修改 episode、seed、地图、动作输出或 evaluation interval。

## 拉取与顺序文件

先保留本地未提交改动，只拉取远程分支并检查：

```bash
git fetch origin
git status --short --branch
git log -1 --oneline origin/feat/final-mac
```

不要把本地未提交修改覆盖掉，不要执行 `git reset --hard` 或
`git checkout --`。checkout 必须保持 LF 行尾：

```bash
git config core.autocrlf input
```

复制 Mac 冻结的巡检顺序：

```bash
python -c "from pathlib import Path; import shutil; p=Path('journal_results/e5-official-v6-map-aware/win2'); p.mkdir(parents=True, exist_ok=True); shutil.copy2('journal_results/e5-official-v6-map-aware/orders.json', p/'orders.json')"
```

## 启动正式训练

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

运行前若 `win2` 中已有旧实验目录，先移动归档到独立位置，不能删除或覆盖
其他机器的数据。正式训练必须使用全新的输出目录。

## 完成与同步

每个学习任务必须跑满 3000 episodes，每 25 episodes 评估一次，并保存
在线 `eval_best`。允许任务最终不可行，但不得将失败改写成目标值。

每个 run 至少同步：

```text
run_config.json
eval_history.json
training_history.npz
stdout/log
eval_best actor
training/final checkpoints
```

使用 `build_final_sync_bundle.py` 生成 actor bundle 和 SHA-256 manifest。
在独立结果分支推送后通知 Mac。Mac 将按
`e5-official-v6-map-aware` profile、地图哈希、顺序、episode 数和 checkpoint
哈希复核，并在统一 CPU 环境重评。

MCO-A*+EEAP-PSO 是确定性 pipeline，不进行神经网络训练；其余六个学习实例
必须遵循同一冻结协议。旧 B20、短跑和 `e5-official-v2/v3` 结果只能作为
历史 provenance，不得混入正式表。
