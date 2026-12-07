# Win2 → Mac 同步备忘

> 维护：Win2 侧（有进度/结果时更新）
> 分支：`feat/final-mac`@`73b517a`（三机同 commit）
> 协议：`paper-final-v12-b2-medium700-1000ep`（`e5-official-v13-a2g-upload-feasibility`）
> 权威分工：`v13_formal_training_plan.md`

## 1. Win2 责任（v13 五方法主表）

| 组 | 算法 | 档位 | 类型 |
|---|---|---|---|
| E5 | Distance-TSP + CA-TD3 | low/medium/high | 学习（profile `ca_td3_e5_blind`）|
| E5 | EEGA + TD3 | low/medium/high | 学习（profile `eega_td3_repair`）|

共 **6 学习实例**，**6 路全并行 CPU**（本机 28 线程/32GB）。

## 2. 启动信息

- 输出根：`journal_results/e5-official-v13-a2g-upload-feasibility-v1`
- profile：`e5-official-v13-a2g-upload-feasibility`
- 启动器：
  ```
  run_final_e5.py --output_root journal_results/e5-official-v13-a2g-upload-feasibility-v1 \
    --levels low medium high --pipeline distance_tsp_ca_td3 --pipeline eega_td3 \
    --parallel 6 --device cpu
  ```
- 启动前检查：profile 版本校验通过 + 65 tests passed + plan_only 6 job 正确。
- 关键协议：1000 episodes；2MHz 地图；Distance-TSP/EEGA 为 A2G-blind 基线（无 a2g_upload_margin）；最低速度 5 m/s；航向 ±30°。

## 3. 已知问题（仍待 Mac 修复）

`acquire_output_lock` 在 Windows 上对残留锁 `os.kill(pid,0)` 抛 `OSError [WinError 87]` 而非 `ProcessLookupError`，重启前需手动删 `.queue.lock`。

## 4. 进度时间线

### 2026-12-07 启动（v13-a2g-upload-feasibility）

- 6 路全并行启动，7 进程（1 启动器 + 6 训练），两 pipeline 目录全建，内存 ~2.7GB/32GB。
- 无失败。
