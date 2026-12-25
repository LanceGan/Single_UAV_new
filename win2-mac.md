# Win2 → Mac 同步备忘

> 维护：Win2 侧
> 分支：`codex/lookahead-ablation`@`2134e7b0`
> 协议：`paper-final-v13-relative-high-exploration-3000ep-seed1`（`SIMULATION_PROTOCOL_VERSION=v15`）
> 权威分工：`V15_FORMAL_PHASE1_LAUNCH.md`

## 1. Win2 任务

| 组 | 内容 | 状态 |
|---|---|---|
| E1 ablation | DRM-HO Lookahead-Off，low/medium/high × 3000ep | ✅ 全部完成 |
| EEGA-TD3 | v15 phase-one，low/medium/high × 3000ep | medium ✅ 完成；low/high 运行中 |
| MCO-A*+EEAP-PSO | 确定性，low/medium/high | ✅ 完成 |

## 2. E1（DRM-HO Lookahead-Off）最终结果 —— 三档全可行

| 档位 | ep | 访问/上传 | T | τ | T+τ | T_out 峰值 | QoS |
|---|---|---|---|---|---|---|---|
| low | 1700 | 8/8, 300/300MB | 514.7s | 108.9s | 623.6s | 3.19s | ✅ 可行 |
| medium | 500 | 8/8, 700/700MB | 577.4s | 261.0s | 838.4s | 4.31s | ✅ 可行 |
| high | 600 | 8/8, 1000/1000MB | 624.4s | 369.9s | 994.3s | 3.93s | ✅ 可行 |

关键：DRM-HO 关前瞻三档全部 8/8 + 满上传 + QoS 可行（medium 首次可行）。

## 3. EEGA-TD3（默认前瞻）结果

| 档位 | 状态 | 说明 |
|---|---|---|
| medium | ✅ 3000ep 完成 | ❌ 1/8，Cmax 20.4s（导航失败）|
| low | 🔄 运行中 ~ep2375 | 8/8，Cmax 曾到 4.50s 成功 |
| high | 🔄 运行中 ~ep2575 | 8/8 与 1/8 间震荡 |

## 4. MCO-A*+EEAP-PSO（确定性）

| 档位 | rc | 访问/上传 | Cmax |
|---|---|---|---|
| low | 0 | 8/8, 300/300MB | 5.31s（超 0.31s）|
| medium | 1 | 8/8, 624/700MB | 5.61s |
| high | 1 | 8/8, 816/1000MB | 5.61s |

## 5. 已推送产物

`sync_bundles/v15-phase-one-win2/`（47 文件 9.3MB，含 MANIFEST SHA-256）：
- E1_drm_ho_lookahead_off/{low,medium,high}/（eval_best actor + run_config + eval_history + training_history）
- EEGA-TD3/{low,medium,high}/（medium 完整，low/high 部分）
- MCO-A-star/{low,medium,high}/
- orders.json + MANIFEST.json

## 6. 结论摘要

- DRM-HO 关前瞻（E1）三档全 QoS 可行，是当前唯一全可行的方法；正确对比需等 E3（DRM-HO 开前瞻）。
- EEGA-TD3 medium（默认前瞻）1/8 失败；low 曾成功。
- MCO-A* 三档 Cmax 卡在 5.3–5.6s（差零点几秒），dense B10 + 5s 约束对确定性搜索也偏紧。
