# E5 最终三机实验分配

本文件冻结 `paper-final-v1` 的最终 E5 执行责任。旧计划中的
`Weighted-TSP + TD3` 和 `DRL-SA` 已从最终 E5 删除。

三台机器必须使用同一个集成提交。Windows 机器拉取 `feat/final-mac` 时，
必须保留本地未提交改动，禁止 `reset --hard`、`checkout --` 或批量覆盖。

## 1. 最终八条 E5 pipeline

| Pipeline | 最终组成 | 实验来源 |
|---|---|---|
| DRM-HO | PRIGA + CA-TD3 | 复用 E1 CA-TD3 |
| Distance-TSP | Distance-TSP + CA-TD3 | 复用 E3 A2G-visible |
| Communication-TSP | Communication-oriented TSP + CA-TD3 | Mac 新训练 |
| MCO-A* | MCO-A* + EEAP-PSO | 三次 v6 结果已验证，可复用 |
| EEGA | EEGA + TD3 | Mac 新训练 |
| CAPUD | PRIGA + CAPUD-inspired PPO (P3 adapted) | 复用 E1 CAPUD |
| SA-D3QN | distance-only SA + D3QN | Win2 新训练 |
| Wu et al. | Wu et al. A* + PSO (P3 adapted) | Mac 确定性运行 |

共 24 个 E5 实例。其中 9 个是新学习 actor，9 个复用 E1/E3 actor，
6 个是确定性运行。

## 2. 硬件容量和所有权

不得把一个方法的 Low/Medium/High 三档拆到不同机器。

| 机器 | 并发上限 | 本轮负责 |
|---|---:|---|
| Win1 | 3 个 CUDA 进程（6 GB 显存硬上限） | E1 CA-TD3 ×3；E1 CAPUD ×3 |
| Win2 | 3 个 CPU worker | E5 SA-D3QN ×3；E3 A2G-visible CA-TD3 ×3 |
| Mac | 9 个单线程进程 | Communication-TSP ×3；EEGA ×3；Wu ×3 |

Mac 是 12 逻辑 CPU、24 GB 内存。9 个 worker 各限制为一个 BLAS 线程，
保留约 3 个逻辑 CPU 给系统、日志、科学计算核验和最终复评。

## 3. 启动顺序

### Win1

第一项 CA-TD3 是 E5 `DRM-HO` 的依赖；CAPUD 是 E5 `CAPUD` 的依赖。
两类都在 Win1 上，禁止拆到其他机器。

一次提交 6 个待跑任务，但只开 3 个 CUDA worker。线程池会在任一任务
完成后自动补位，因此前三个通常是 CA-TD3 L/M/H，后续按槽位补 CAPUD。

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python run_final_components.py \
  --machine win1 \
  --device cuda \
  --groups E1 \
  --workers 3 \
  --job E1/ca_td3/low \
  --job E1/ca_td3/medium \
  --job E1/ca_td3/high \
  --job E1/capud_ppo/low \
  --job E1/capud_ppo/medium \
  --job E1/capud_ppo/high
```

如果 CUDA OOM，先把 worker 降到 2；不得减少 episode、horizon、网络宽度、
seed 或 evaluation interval。

### Win2

第一波必须跑完 SA-D3QN 三档；每完成一项，立即补一个 E3
A2G-visible 任务。没有跨 runner 的统一补位器时，使用 `--job` 单项启动，
但任一时刻最多 3 个 Python worker。

第一波：

```bat
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1

python run_final_e5.py ^
  --output_root journal_results/final-v6/win2/E5 ^
  --pipeline sa_d3qn ^
  --levels low medium high ^
  --parallel 3 ^
  --device cpu
```

任一 SA-D3QN 完成后补 E3 visible 对应档位：

```bat
python run_final_components.py ^
  --machine win2 ^
  --device cpu ^
  --groups E3 ^
  --workers 1 ^
  --job E3/distance_tsp_visible/low
```

依次替换为 `medium`、`high`。E3 的盲测三档本次不影响 E5，等 E5
依赖齐全后再补，不能占用 E3 visible 的槽位。

### Mac

Mac 的九项统一由一个队列启动：

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python run_final_mac_queue.py --plan_only
python run_final_mac_queue.py --workers 9
```

队列包含：

```text
E5 communication_tsp_ca_td3 low/medium/high
E5 eega_td3                  low/medium/high
E5 wu_astar_pso              low/medium/high
```

Wu 的巡检顺序由 Wu A*-PSO 自己搜索，E5 runner 不再冒充 PRIGA 顺序。
Wu 即使某档因 QoS 不可行，只要协议、轨迹、日志和完整指标文件齐全，
仍视为“实验完成、结果不可行”，不能删掉或改写成目标值。

## 4. 依赖和最终合流

```text
Win1 E1 CA-TD3          -> DRM-HO
Win1 E1 CAPUD           -> CAPUD
Win2 E3 A2G-visible     -> Distance-TSP
Win2 E5 SA-D3QN         -> SA-D3QN
Mac Communication-TSP   -> Communication-TSP
Mac EEGA                -> EEGA
Mac Wu A*-PSO           -> Wu et al.
已有 MCO-A* + EEAP-PSO  -> MCO-A*
```

Win1/Win2 完成后，必须用 `build_final_sync_bundle.py` 导出 actor，
并把 bundle、run_config、eval_history、training_history 一起推送。
Mac 按 bundle 的 SHA-256 核验后恢复 actor，再用
`run_final_e5.py --include-shared --component-root ...` 校验五条复用/新训练
学习 pipeline 和两条确定性 pipeline。

最终 E5 的跨机器指标统一在 Mac CPU 上复评；Win1/Win2 的本地 device
指标只作为诊断，不直接混入论文表格。

## 5. 完成闸门

一个 E5 实例只有同时满足以下条件才算完成：

- `protocol_mode=final`，地图 SHA-256 等于冻结 v6 哈希；
- `dt=0.1 s`、10000 slots、`vmax=20 m/s`、`Cmax=5 s`、seed 1、γ=0.999；
- 新学习 actor 训练 3000 episodes，且选中的是 `eval_best`；
- evaluation 使用固定 seed、无探索、无 MapGuide 的新 World；
- 8/8 巡检点、完整 payload 上传、`T`、`tau`、`T+tau`、
  连续中断峰值和约束状态都有记录；
- 不可行结果保持不可行，不填目标值；
- provenance 明确区分新训练、复用和确定性运行。

## 6. 补位规则

- Win1：任一槽位释放后立即启动下一个尚未开始的 E1 CA/CAPUD 档位。
- Win2：任一 SA 槽位释放后立即启动对应 E3 visible 档位，保持不超过 3。
- Mac：六条学习任务和三条 Wu 任务一次排满；若内存异常，先降 Wu 并发，
  不降学习任务的协议参数。
- 不重复启动已有完整结果的 run。
- 只在任务完成、出现有效新数据、失败或需要人工决策时通知。
