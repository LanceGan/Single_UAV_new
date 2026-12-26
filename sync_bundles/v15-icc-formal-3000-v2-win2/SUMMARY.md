# v15-icc 基线三算法 × 三档 结果汇总（win2）

> 分支：`codex/reward-curve-icc-v1` @ `f3879094`
> 协议：`v15-icc-positive-progress-kinematics-v1`（`icc_positive_net_progress_m_v1`）
> 统一配置：episodes=3000, seed=1, eval_interval=25, Δt=0.5s, T=2000, vmax=20m/s, acceptance=20m, arrival_mode=segment, teacher=none, guide_prob=0, bc_weight=0
> 算法：EEGA-TD3 / SA-D3QN / CAPUD-PPO（均从随机初始化，无 teacher/BC/MapGuide）

## 最终 eval_best 与 reward 趋势

| 算法 | 档 | eval_best ep | 访问 | Cmax | 上传 | reward 前半 | reward 后半 | 趋势 |
|---|---|---|---|---|---|---|---|---|
| EEGA-TD3 | low | 1100 | 8/8 | 8.47s | 300/300 | -859 | -483 | ↗ 改善 |
| EEGA-TD3 | medium | 1300 | 8/8 | 5.49s | 700/700 | -6120 | -7294 | ↘ 退化 |
| EEGA-TD3 | high | 125 | 8/8 | 6.52s | 1000/1000 | -6614 | -7745 | ↘ 退化 |
| SA-D3QN | low | — | — | — | — | -102 | -273 | ↘ 退化 |
| SA-D3QN | medium | — | — | — | — | -71 | -145 | ↘ 退化 |
| SA-D3QN | high | — | — | — | — | -98 | -170 | ↘ 退化 |
| CAPUD-PPO | low | 2625 | 8/8 | 13.70s | 300/300 | -194 | -143 | ↗ 改善 |
| CAPUD-PPO | medium | 25 | 4/8 | 27.15s | 303/700 | -239 | -152 | ↗ 改善 |
| CAPUD-PPO | high | 25 | 4/8 | 29.17s | 439/1000 | -254 | -180 | ↗ 改善 |

## 核心结论

1. **9 组无一达成 QoS 可行（Cmax ≤ 5s）**；EEGA-TD3 medium 最接近（5.49s）。
2. **reward 趋势三极分化**：
   - EEGA-TD3 low + CAPUD-PPO 三档：reward 上升，但未突破可行线；
   - SA-D3QN 三档：reward 单调下降，全程无正 episode（无 eval_best）；
   - EEGA-TD3 medium/high：reward 大幅下降且极负（-6000~-7700），QoS 惩罚主导，越训越差。
3. 三个基线在 v15-icc 的 positive-progress 奖励下均未学到 QoS 可行解。

## DRM-HO（关前瞻）三档结果

| 档位 | eval_best ep | 访问 | Cmax | 上传 | 终止 | reward 前半 | reward 后半 |
|---|---|---|---|---|---|---|---|
| low | 1050 | 8/8 | 3.37s | 300/300 | success | -86 | -71 |
| medium | 1800 | 8/8 | 2.99s | 700/700 | success | -98 | -82 |
| high | 25 | 4/8 | 2.50s | 486/1000 | premature_termination | -103 | -108 |

结论：DRM-HO 关前瞻 low/medium 达成完整成功（8/8 + 满上传 + QoS 可行），high 档 QoS 可行但导航走不全（4/8）。明显优于 9 组基线。

## 文件清单（每组）

- run_config.json
- training_history.npz（逐轮 episode_rewards）
- eval_history.json
- preflight.json
- summary.json（9 组汇总指标）
