# Win2 → Mac 同步备忘

> 维护：Win2 侧（有进度/结果时更新）
> 分支：`feat/final-mac`@`0b1c7d1`（三机同 commit）
> 协议：`paper-final-v12-b2-medium700-1000ep`（`e5-official-v12-common-guidance`）
> 权威分工：`E5_FINAL_SIX_ASSIGNMENT.md` / `E5_FORMAL_TRAINING_PLAN_V12.md`

## 1. Win2 责任（六方法主表）

| 组 | 算法 | 档位 | 类型 |
|---|---|---|---|
| E5 | Distance-TSP + CA-TD3 | low/medium/high | 学习（profile `ca_td3_e5_blind`）|
| E5 | SA-D3QN | low/medium/high | 学习（profile `sa_d3qn_repair`）|

共 **6 学习实例**，**6 路全并行 CPU**（本机 28 线程/32GB）。

## 2. 启动信息

- 输出根：`journal_results/e5-official-v12-common-guidance/win2`
- profile：`e5-official-v12-common-guidance`
- 启动器：
  ```
  run_final_e5.py --output_root journal_results/e5-official-v12-common-guidance/win2 \
    --pipeline distance_tsp_ca_td3 --pipeline sa_d3qn \
    --levels low medium high --parallel 6 --device cpu
  ```
- 启动前检查：63 tests passed + plan_only 6 job 正确。
- 关键协议：预算 1000 episodes；2MHz 地图；Medium 700MB；奖励 `outage_risk=40, contiguous_outage=200`；连续动作 ≥10 m/s 巡航。

## 3. 已知问题（仍待 Mac 修复）

`acquire_output_lock` 在 Windows 上对残留锁 `os.kill(pid,0)` 抛 `OSError [WinError 87]` 而非 `ProcessLookupError`，重启前需手动删 `.queue.lock`。

## 4. 进度时间线

### 2026-12-06 启动（v12-common-guidance）

- 6 路全并行启动，7 进程（1 启动器 + 6 训练），两 pipeline 目录全建，内存 ~2.7GB/32GB。
- 无失败。
