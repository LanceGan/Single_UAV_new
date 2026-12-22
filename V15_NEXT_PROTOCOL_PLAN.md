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

### A2G 塑形权重调整（仅 v15 DRM-HO）

| 参数 | 冻结 v14 | v15 候选 | 原因 |
|---|---:|---:|---|
| `a2g_potential_weight` | 20 | 5 | 降低追随局部SNR梯度的绕飞压力 |
| `a2g_upload_margin_weight` | 100 | 20 | v14下1 s缺口单步惩罚为-0.1，是时间惩罚100倍；降至20后仍显著但不过度主导 |
| `a2g_upload_safety_margin_s` | 2 | 2 | 保持2 s安全裕量语义 |
| `upload_rate_weight` | 10 | 5 | 保留高A2G速率偏好，减少与upload-delay重复激励 |
| `upload_rate_reference_mb_s` | 10 | 10 | 保持速率归一化尺度一致 |
| `upload_delay_weight` | 10 | 10 | 所有学习器共有的上传时延塑形，为公平比较保持不变 |

其他 A2G-blind benchmark 的三项 A2G 权重仍全部为0。

## 5. 航向参数化澄清

v14 中并非“只有 DRM-HO 是目标方位残差 ±30°”：

- DRM-HO：`target_bearing_residual ±30°`，但残差头为零初始化；
- EEGA-TD3、CAPUD-PPO、Distance-TSP+CA-TD3：同样是
  `target_bearing_residual ±30°`，但为随机初始化；
- SA-D3QN：离散绝对航向，附加目标方位 ±30° 动作 mask。

v15 将 DRM-HO 改为随机初始化，从而与其它连续学习器在参数化及初始化上统一。

## 6. 正式电磁地图前瞻：已按论文公式合入 v15

v15 新增独立 `variant="paper_lookahead"`，不改变 v14 的 `AB` 行为：

- 状态维度由 8 增至 **12**；
- \(J=8\) 个世界坐标候选方向，间隔45°；
- 每方向在 \(v_{\max}\Delta t=2\ \mathrm{m}\) 间隔处采样
  \(L=5\) 个点，最大前瞻距离10 m；
- 只有5个采样点全部位于运行区域内时该方向才参与；
- G2A方向为5点中断概率之和最小方向；
- A2G方向为5点平均可用上行速率最大方向；
- 状态加入两个2D单位方向向量：
  \(\mathbf e_{\mathrm{G2A}}\), \(\mathbf e_{\mathrm{A2G}}\)；
- 无待传数据时A2G方向置零；
- 方向仅作为状态信息，不限制连续动作空间。

为避免训练时逐点慢查询，`FinalRadioMaps` 已增加向量化 G2A/A2G batch
查询：G2A批量双线性插值，A2G对12扇区分别双线性插值后取最大速率。

## 7. 推送前检查

- v14 模型、run_config、metrics、eval/training history、trajectory 与日志
  将纳入版本归档；
- v14 source commit 固定为 `a5e9220`；
- 大型原始训练中间目录（尤其 QoS 扫描 6 GB 目录）不直接进入 Git，
  但 `eval_best` 模型、配置、历史和最终汇总会进入 compact archive；
- 生成 SHA-256 manifest 后随代码一起推送；
- 在正式启动 v15 前，必须重新生成 order cache 并记录实际运行 commit。
