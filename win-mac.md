# Win1 → Mac 同步备忘

> 维护：Win1 侧（每 2 小时更新进度；训练完成后同步产物与 actor）
> 分支：`feat/final-mac`（Mac 集成分支，三机同 commit）
> 协议：`paper-final-v1`（v6）
> 权威分配：`E5_FINAL_THREE_MACHINE_ASSIGNMENT.md`（win1 = E1 CA-TD3 ×3 + E1 CAPUD ×3）

---

## 1. Win1 责任（最终分配）

| 组 | 算法 | 档位 | 说明 |
|---|---|---|---|
| E1 | CA-TD3（PRIGA 序，MapGuide 示范） | low/medium/high | 复用为 E5 DRM-HO |
| E1 | CAPUD（PRIGA 序，CAPUD-inspired PPO，`Train_CAPUD.py`） | low/medium/high | 复用为 E5 CAPUD |

共 6 组学习型训练，**3 个 CUDA worker**（6GB 显存硬上限，Mac 启动器强制校验）。
win1 不训 E3/E4（归 Win2），不训 Communication-TSP/EEGA/Wu（归 Mac）。

## 2. 启动信息

- 启动器：`run_final_components.py --machine win1 --device cuda --groups E1 --workers 3 --job E1/ca_td3/{low,medium,high} --job E1/capud_ppo/{low,medium,high}`
- 训练输出：`journal_results/final-v6/components/win1/<E1>/...`
- 冻结顺序取 `journal_results/v6-e5/orders.json`（PRIGA low=[1,8,6,5,2,7,3,4]，med/high=[2,7,3,4,5,6,1,8]）
- CAPUD 配方：`Train_CAPUD.py --teacher none --variant baseline --gamma 0.999`（无示范引导）

## 3. 本次重启的两件事（请 Mac 知悉）

### 3.1 代码修复已生效（训练提速 ~7 倍）

`d8e4b5c` 修复的两个 bug 已确认生效：
- 示范无噪声（原来给 MapGuide 示范也加了探索噪声）；
- step distance 不再把 Δt 算两次（原来 `dist_max = delta_t * V_max` 使 UAV 每步只走 0.002 世界单位，比正确值 0.02 慢 10 倍）。

修复后 CA-TD3 每 episode **~15-20s**（原 ~114s），单 run 估算 **~12-13h**（原 ~95h）。

### 3.2 ⚠️ Windows CRLF 行尾导致指纹校验失败（建议 Mac 修）

Mac 的 `order_source_fingerprint()` 逐字节哈希 7 个源码文件，Windows git `core.autocrlf=true` 会把文件 checkout 成 CRLF，导致指纹不匹配、`run_final_components.py` 报 `fingerprint is stale`。

Win1 已临时处理：
- `git config core.autocrlf input`（本地仓库配置）；
- 把 7 个指纹源文件转回 LF 行尾。

**建议 Mac 在仓库加 `.gitattributes`（`* text=auto eol=lf`）统一 LF，否则每台 Windows 机器都要手动处理。**

## 4. 进度日志

### 2026-12-02（第 5 次同步，ep425-475）

| run | 状态 | eval_best |
|---|---|---|
| CA-TD3 low | 🔄 ep475 | ❌ 4/8 点，220/450 MB（平台期 ~450 ep）|
| CA-TD3 medium | 🔄 ep475 | ❌ 0/8 点 |
| CAPUD low | 🔄 ep425 | ❌ 0/8 点 |
| CA-TD3 high / CAPUD medium / high | ⏳ 排队 | — |

- 3 worker 正常，无失败。状态与上次基本持平，CA-TD3 low 仍卡 4 点。
- win1 侧已建议提前做诊断（动作空间 variant / 无 BC 消融），不再等 ep600；待 Mac 奖励诊断结论。

### 2026-12-02（第 4 次同步，ep275-350）

| run | 状态 | eval_best |
|---|---|---|
| CA-TD3 low | 🔄 ep350 | ❌ 4/8 点，220/450 MB（**平台期 ~325 ep**）|
| CA-TD3 medium | 🔄 ep325 | ❌ 0/8 点 |
| CAPUD low | 🔄 ep275 | ❌ 0/8 点 |
| CA-TD3 high / CAPUD medium / high | ⏳ 排队 | — |

- 3 worker 正常，无失败。
- ⚠️ CA-TD3 low 已过 ep300 检查点仍卡 4 点；BC 权重约 0.58（仍在衰减中，ep600 到 0.25 下限）。计划在 ep600 做最终判断，若仍无突破则进行 td3（无 BC）消融，排查是"老师拖后腿"还是"奖励/动作空间问题"。

### 2026-12-02（第 3 次同步，ep150-175）

| run | 状态 | eval_best |
|---|---|---|
| CA-TD3 low | 🔄 ep175 | ❌ 4/8 点，220/450 MB（自 ep25 平台至今）|
| CA-TD3 medium | 🔄 ep175 | ❌ 0/8 点（QoS 违约）|
| CAPUD low | 🔄 ep150 | ❌ 0/8 点（无示范冷启动）|
| CA-TD3 high / CAPUD medium / high | ⏳ 排队 | — |

- 3 worker 正常，无卡死/失败，内存 5.8GB 可用。
- ⚠️ 观察：CA-TD3 low 已连续 ~150 episode 卡在 4 点/220MB，medium/CAPUD 仍 0 点。判断仍是早期（BC 权重 600 ep 才衰减到下限）+ 绝对航向动作空间学得慢；计划在 ep300/600 节点重点复核，若 ep600 仍无突破再深查奖励 shaping / 示范质量。

### 2026-12-02（第 2 次同步，启动约 25min）

| 状态 | run |
|---|---|
| ✅ 运行中 | e1_ca_td3 low（40/3000）、medium（34/3000），~36 s/ep |
| ✅ 运行中 | e1_capud_ppo low（已过第 1 次评估 ep25，正常训练中）|
| ⏳ 排队 | e1_ca_td3 high、e1_capud_ppo medium/high |

- 3 个 worker（ca_td3/low + capud_ppo/low + ca_td3/medium），launcher 正常，自动补位。
- ⚠️ 观察：`Train_CAPUD.py` 的 stdout 不打印 tqdm 的 `X/3000` 进度（只有 init 一行），但 `eval_history.json` / `eval_best` 在正常更新，**确认 CAPUD 在训练、非卡死**。进度以 `eval_history.json` 的评估条目为准。

### 2026-12-02（首次同步，重启后 ~2min）

| 状态 | run |
|---|---|
| ✅ 运行中 | e1_ca_td3 low/medium/high（~15-20s/ep，low 已到 ep2，满载上传正常）|
| ✅ 运行中 | e1_capud_ppo low（PPO 网络初始化中；medium/high 排队）|

- 6 组全部 pending 启动，3 并发，CA-TD3 与 CAPUD 交替补位。
- 待 CA-TD3 三档 actor 出来后，用 `build_final_sync_bundle.py` 导出 actor 推送 Mac（E2 重放由 Mac 做）。

---

## 5. 给 Mac 的提示

- 旧结果（`journal_results/v6-win1/`、v5、formal-v*）作废，不可与新结果混表。
- win1 新产物路径：`journal_results/final-v6/components/win1/`。
- 三机必须同 commit `feat/final-mac`。
