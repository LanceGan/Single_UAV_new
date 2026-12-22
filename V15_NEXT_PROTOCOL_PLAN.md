# v15 后续训练配置（side-by-side）

## 1. 版本隔离原则

- **v14 = 当前论文冻结版本**：继续由
  `simulation_protocol.PROTOCOL` 和
  `final_launch_profiles.py` 原始常量定义；
- **v15 = 下一轮候选版本**：
  `simulation_protocol_v15.PROTOCOL_V15` 与
  `final_launch_profiles_v15.py`。
- v15 不会覆盖 v14 的 1000 episode、seed=1、旧 Medium/High 分布和旧
  DRM profile，因此现有 v14 结果仍可复现。
- 在正式实验启动前，还需把 runner 显式接入 v15 模块；当前没有启动任何
  v15 训练。

## 2. v15 数据分布

```text
Low (300 MB) =
[42, 57, 25, 34, 44, 23, 39, 36]

Medium (700 MB) =
[73, 60, 136, 125, 55, 104, 63, 84]

High (1000 MB) =
[102, 104, 154, 135, 129, 130, 118, 128]
```

Low 保持 v14 不变；Medium 是代表性 Medium 交换点 1、2 后得到的分布；
High 是代表性 High 交换点 6、7 后得到的分布。

在当前正式方案二 PRIGA 目标下，seed=42：

| 档位 | 顺序 | 目标值 |
|---|---|---:|
| Low | `[1,8,6,5,3,2,7,4]` | 2.031475 |
| Medium | `[1,8,6,5,4,7,2,3]` | 2.548186 |
| High | `[1,8,6,5,4,7,2,3]` | 3.009326 |

## 3. v15 训练预算

- `episodes = 3000`
- `seed = 42`
- 其它协议字段保持 v14 相同。

## 4. v15 DRM-HO 已配置的 non-lookahead 改动

- heading representation：`target_bearing_residual`
- residual limit：`±30°`
- residual head init：随机初始化，与其它连续学习器一致
- remote speed floor：`5 m/s`
- upload-tightening slowdown：关闭，`a2g_upload_slowdown_speed_mps=0`

## 5. 航向参数化澄清

v14 中并非“只有 DRM-HO 是目标方位残差 ±30°”：

- DRM-HO：`target_bearing_residual ±30°`，但残差头为零初始化；
- EEGA-TD3、CAPUD-PPO、Distance-TSP+CA-TD3：同样是
  `target_bearing_residual ±30°`，但为随机初始化；
- SA-D3QN：离散绝对航向，附加目标方位 ±30° 动作 mask。

v15 将 DRM-HO 改为随机初始化，从而与其它连续学习器在参数化及初始化上统一。

## 6. 正式电磁地图前瞻：待讨论，尚未合入 v15

代码已有可复用的 `variant="AB"` 机制：

- 状态维度从 8 增至 14；
- 沿目标方位旋转的 8 个方向上，在固定前瞻半径处查询；
- 当前 `map_neighborhood_steps=5` 对应
  \(5\times20\times0.1=10\ \mathrm{m}\)；
- 状态只保存两类极值各 3 维：
  - 最高 A2G 方向单位向量 + 归一化值；
  - 最低 G2A 中断概率方向单位向量 + 归一化值。

快速启用现有 AB 的改动较小，但它只给出固定半径上的两个极值方向，并不等于
沿轨迹预测 A2G 上传可行量或 G2A 连续中断预算。正式采用前需要确认所需前瞻
表达；在确认前，v15 DRM profile 保持 baseline 8D。

## 7. 推送前检查

- v14 模型、run_config、metrics、eval/training history、trajectory 与日志
  将纳入版本归档；
- v14 source commit 固定为 `a5e9220`；
- 大型原始训练中间目录（尤其 QoS 扫描 6 GB 目录）不直接进入 Git，
  但 `eval_best` 模型、配置、历史和最终汇总会进入 compact archive；
- 生成 SHA-256 manifest 后随代码一起推送；
- 在正式启动 v15 前，必须重新生成 order cache 并记录实际运行 commit。
