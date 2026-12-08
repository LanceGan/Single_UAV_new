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

### 2026-12-08（v13 全部完成 + 最终结果推送）

6 个 run 全部跑满 1000 轮（rc=0）。最终 eval_best：

| run | ep | 访问/上传 | Cmax | T+τ | 结果 |
|---|---|---|---|---|---|
| Distance-TSP low | 350 | 8/8, 300MB | 17.1s | 925.2 | ❌ 违约 |
| Distance-TSP medium | 450 | 8/8, 700MB | 20.2s | 1080.3 | ❌ 违约 |
| Distance-TSP high | 75 | 8/8, 1000MB | 29.5s | 953.9 | ❌ 违约 |
| EEGA low | 525 | 8/8, 300MB | **4.0s** | 984.9 | ✅ 成功 |
| EEGA medium | 150 | 8/8, 700MB | 22.5s | 1081.9 | ❌ 违约 |
| EEGA high | 25 | 8/8, 1000MB | 44.2s | 1235.7 | ❌ 违约 |

- **EEGA+TD3 low 是 v5→v13 以来第一个学出 QoS 可行解（Cmax 4.0s）的结果**，但 T+τ 984.9s 较高（为压中断走了保守绕行）。
- 产物打包到 `sync_bundles/e5-official-v13-a2g-upload-feasibility-v1/win2-final/`（31 文件 5MB，含 eval_best actor、run_config、eval_history、training_history、MANIFEST）。
