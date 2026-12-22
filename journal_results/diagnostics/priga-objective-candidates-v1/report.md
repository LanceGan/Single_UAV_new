# PRIGA objective candidate diagnostics

## 中文结论摘要

1. 正式 PRIGA 已切换为方案二 `upload_gap`；官方三档数据保持
   `[300, 700, 1000] MB` 不变。没有重新训练任何 CA-TD3 网络。
2. 旧版分别归一化目标、统一时间尺度目标、上传时间缺口目标，以及固定
   \(U_{\mathrm{ref}}=140\) s 的对照目标，在现有 Low/Medium/High
   三档下均返回同一个唯一全局最优顺序 `[1,8,6,5,3,2,7,4]`。
3. 旧版分别归一化目标对保持比例的载荷整体缩放严格不变；统一时间尺度虽然恢复了
   尺度敏感性，但需要约 11–31 倍数据量才翻转顺序；上传时间缺口目标只需
   1.49–5.73 倍，且在固定 700 MB 热点扫描中也产生了顺序翻转。
4. 上传时间缺口目标在官方 High 档把第一、二名差距压缩到仅 0.00561。
5. 在固定总量的新代表性 Medium 700 MB 与 High 1000 MB 热点分布下，
   方案二都从原顺序切换到 `[1,8,6,5,4,7,2,3]`，而旧版目标和方案一
   保持原顺序。
6. 用户给出的 `[55,104,63,84,60,73,136,125]` 只是“交换载荷位置”的
   示意，不作为唯一指定目标。对该示意排列复算后，所有目标仍返回原顺序；
   对原代表性 Medium/High 分布的全部 28 种两点交换中，方案二分别在
   11 种排列下选择备选顺序，说明空间对应关系确实会改变临界结果。
7. 但无重训 actor 回放显示，上传时间缺口目标选出的备选顺序均出现 QoS
   违约或任务未完成。由于 actor 只训练于原顺序，这一结果不能证明备选顺序
   本质更差，却足以说明新载荷场景不能直接使用未重训 actor。
8. 新 Medium/High 载荷分布仍只是后续实验候选；在正式更换载荷并重训前，
   应继续使用官方分布与已确认的三档顺序。

## Scope

This bundle was originally produced before adoption to compare candidate
objectives. The production PRIGA objective is now `upload_gap`; the official
payload profiles remain unchanged. No CA-TD3 network was retrained and the
manuscript was not changed.

The compared objectives, all using the same route-level probability-weighted
contiguous G2A outage term divided by 5 s, are:

| ID | Edge cost |
|---|---|
| `current` | \(T_{ij}/T_{\mathrm{ref}}+\hat\tau_{ij}/(\sum I_l/5)\) |
| `fixed_uref_140` | \(T_{ij}/T_{\mathrm{ref}}+\hat\tau_{ij}/140\) |
| `shared_time` | \((T_{ij}+\hat\tau_{ij})/T_{\mathrm{ref}}\) |
| `upload_gap` | \((\max(T_{ij},\hat\tau_{ij})+\hat\tau_{ij})/T_{\mathrm{ref}}\) |

In the diagnostic tables, `current` denotes the legacy pre-adoption
separate-normalization baseline; it is no longer the production objective.
`upload_gap` is the current production objective.

The route-level G2A term remains

\[
\frac{C_{\max}^{\mathrm{pw,ref}}(\mathcal O)}{5}.
\]

Per-edge outage peaks are never summed.

## 1. Exact 8! permutation audit

For every official profile and every candidate, all 40,320 inspection orders
were enumerated. Production `seed=1, population=50, generations=500` PRIGA
reproduced the exact optimum of the current objective on all three profiles.

Let

\[
A=[1,8,6,5,3,2,7,4],\quad
B=[1,8,6,5,4,7,2,3].
\]

All four objective variants return \(A\) as the unique global optimum for all
three official profiles.

| Level | Objective | Best cost | Second | Gap to second |
|---|---|---:|---|---:|
| Low | legacy current | 3.539011 | \(B\) | 0.087030 |
| Low | fixed 140 s | 2.488707 | \(B\) | 0.074041 |
| Low | shared time | 2.031475 | \(B\) | 0.068387 |
| Low | upload gap | 2.031475 | \(B\) | 0.068387 |
| Medium | legacy current | 3.539527 | \(B\) | 0.080853 |
| Medium | fixed 140 s | 3.539527 | \(B\) | 0.080853 |
| Medium | shared time | 2.472353 | \(B\) | 0.071245 |
| Medium | upload gap | 2.480925 | \(B\) | 0.079216 |
| High | legacy current | 3.535208 | \(B\) | 0.080097 |
| High | fixed 140 s | 4.321307 | \(B\) | 0.086867 |
| High | shared time | 2.800354 | \(B\) | 0.073768 |
| High | upload gap | 3.005064 | \(B\) | **0.005609** |

The upload-gap objective therefore makes \(B\) a near-tie runner-up at High,
although it does not change the official optimum.

## 2. Fixed-relative-distribution scaling

Each official payload profile was multiplied by a common factor \(\lambda\)
while preserving all eight payload shares. The first order transition is:

| Base shares | Objective | No change through | First transition | New order |
|---|---|---:|---:|---|
| Low | current | all tested \(\lambda\) | none | — |
| Medium | current | all tested \(\lambda\) | none | — |
| High | current | all tested \(\lambda\) | none | — |
| Low | fixed 140 s | — | \(\lambda\approx13.126\) | `[1,4,7,2,3,5,6,8]` |
| Medium | fixed 140 s | — | \(\lambda\approx5.498\) | `[1,4,7,2,3,5,6,8]` |
| High | fixed 140 s | — | \(\lambda\approx4.620\) | `[1,4,7,2,3,5,6,8]` |
| Low | shared time | — | \(\lambda\approx31.285\) | `[1,4,7,2,3,5,6,8]` |
| Medium | shared time | — | \(\lambda\approx13.103\) | `[1,4,7,2,3,5,6,8]` |
| High | shared time | — | \(\lambda\approx11.013\) | `[1,4,7,2,3,5,6,8]` |
| Low | upload gap | — | \(\lambda\approx5.730\) | `[1,4,7,2,3,5,6,8]` |
| Medium | upload gap | — | \(\lambda\approx1.488\) | \(B\) |
| High | upload gap | — | \(\lambda\approx2.017\) | `[1,4,7,2,3,5,6,8]` |

Thus:

* the current objective is exactly scale-invariant;
* shared-time normalization restores scale sensitivity, but needs an
  order-of-magnitude payload increase before the order changes;
* upload-gap normalization is substantially more responsive to payload scale.

## 3. Fixed-total hotspot sweep

Ten 700 MB hotspot profiles were interpolated from uniform data with
\(\alpha\in[0,1]\). The current and shared-time objectives never changed order.
The upload-gap objective changed from \(A\) to \(B\) in two cases:

* `hot_1_3`: transition at \(\alpha\approx0.4878\);
* `hot_random_3`: transition at \(\alpha\approx0.7883\).

A moderate representative integer profile that separates the objectives is

\[
[60,73,136,125,55,104,63,84],\qquad \sum_iI_i=700\ \mathrm{MB}.
\]

| Objective | Best order | Best cost | Gap to second |
|---|---|---:|---:|
| current | \(A\) | 3.532027 | 0.078406 |
| shared time | \(A\) | 2.469206 | 0.070218 |
| upload gap | \(B\) | 2.547422 | 0.001271 |

This profile is useful for proxy-vs-execution testing, but the upload-gap
decision margin is still narrow.

A corresponding moderate High profile was constructed by a total-preserving
adjustment of only 10 MB:

\[
[102,104,154,135,129,118,130,128],
\qquad \sum_iI_i=1000\ \mathrm{MB}.
\]

| Objective | Best order | Best cost | Gap to second |
|---|---|---:|---:|
| current | \(A\) | 3.536043 | 0.078600 |
| shared time | \(A\) | 2.800854 | 0.072871 |
| upload gap | \(B\) | 3.005692 | 0.001281 |

Thus the representative Medium and High diagnostics are symmetric in their
qualitative behavior: only `upload_gap` changes the optimal order, and its
decision margin is approximately \(1.3\times10^{-3}\).

The Medium vector `[55,104,63,84,60,73,136,125]` is retained only as an
example of spatial reassignment, not as a prescribed final target.  For that
example, all objectives return \(A\); the gaps are 0.071543 (`current`),
0.067339 (`shared_time`) and 0.083742 (`upload_gap`).

All \(\binom{8}{2}=28\) two-point payload swaps of each representative
distribution were also enumerated:

| Representative multiset | Objective | Swaps retaining \(A\) | Swaps switching to \(B\) |
|---|---|---:|---:|
| Medium 700 MB | current | 28 | 0 |
| Medium 700 MB | shared time | 28 | 0 |
| Medium 700 MB | upload gap | 17 | 11 |
| High 1000 MB | current | 28 | 0 |
| High 1000 MB | shared time | 28 | 0 |
| High 1000 MB | upload gap | 17 | 11 |

Thus the upload-gap decision is sensitive not only to the payload multiset but
also to which inspection point receives each payload.  The detailed swap
results are in `spatial_pair_swaps.csv`.

## 4. Search robustness

For the official profiles, all candidates’ fixed-seed and enlarged searches
matched their exact global optima. Across seeds 1–10 with `50 x 500`:

| Level | current | fixed 140 s | shared time | upload gap |
|---|---:|---:|---:|---:|
| Low | 6/10 | 7/10 | 7/10 | 7/10 |
| Medium | 9/10 | 9/10 | 7/10 | 8/10 |
| High | 9/10 | 8/10 | 7/10 | 9/10 |

Increasing the search budget did not change the exact optimum. Low-population
seeds can still stop at a local optimum; this is a GA robustness issue shared
by all candidates rather than a defect specific to one objective.

## 5. Proxy and executed CA-TD3 ordering

The probability-weighted E2 results use a common retained CA-TD3 executor on
five inspection orders. Across mission-complete orders:

* Low: Spearman \(\rho=-0.50\) (\(n=5\));
* Medium: Spearman \(\rho=0.30\) (\(n=5\));
* High: \(\rho=-1.00\), but only two orders completed.

These correlations are weak/inconclusive because raw \(T+\tau\) does not
penalize QoS violations. Every non-PRIGA Low/Medium E2 replay violates the
5 s outage budget, while PRIGA is feasible. High has only two completed
trajectories, and the second one violates QoS.

This demonstrates why only a feasibility-aware comparison can judge the proxy;
negative correlation with raw \(J\) over infeasible orders is not evidence
that the G2A term is wrong.

## 6. Retained-actor deterministic replay

No actor was retrained. The retained DRM-HO eval-best actor for the relevant
source level was replayed on each order:

| Scenario | Order | Complete/upload | \(T+\tau\) | \(C_{\max}\) | QoS |
|---|---|---:|---:|---:|:---:|
| Representative 700 MB | \(A\) | 8/8, 700/700 | **873.9** | 3.752 | ✓ |
| Representative 700 MB | \(B\) | 8/8, 700/700 | 928.4 | 6.436 | × |
| Medium shares \(\times1.5\) | \(A\) | 8/8, 1050/1050 | **1023.5** | 3.123 | ✓ |
| Medium shares \(\times1.5\) | \(B\) | 4/8, 488.0/1050 | infeasible | 1.430 | × |
| Representative 1000 MB | \(A\) | 8/8, 1000/1000 | **1054.6** | 3.773 | ✓ |
| Representative 1000 MB | \(B\) | 8/8, 1000/1000 | 1071.2 | 6.981 | × |
| Official High | \(A\) | 8/8, 1000/1000 | **1057.0** | 3.745 | ✓ |
| Official High | \(B\) | 8/8, 1000/1000 | 1070.9 | 6.834 | × |

For the representative-profile and scaled scenarios, \(B\) is selected
by the upload-gap objective.
For official High, \(A\) remains the upload-gap winner and \(B\) is its
near-tie runner-up.

These replay results do **not** prove that \(B\) is intrinsically worse:

* the actor was trained on the current PRIGA order \(A\);
* the first two scenarios also modify the payload profile or total;
* \(B\) is therefore out-of-distribution for the retained actor.

They do prove that switching PRIGA to the upload-gap objective without
retraining would be unsafe: every newly selected/near-tie alternate order
failed QoS or mission completion under the retained actor.

## 7. Recommendation

1. Production PRIGA now uses `upload_gap`; all official payload profiles still
   return the current order \(A\), so no existing official trajectory needs a
   sequence change.
2. The current implementation is not a GA search failure; the weakness is the
   objective proxy.
3. `shared_time` is the safest normalization correction if only the
   scale-cancellation criticism is addressed. It preserves all official
   orders and does not require actor changes, but has weak scale sensitivity
   in the tested range.
4. `upload_gap` is the most physically informative candidate and best restores
   total-load sensitivity, but its newly selected orders conflict with the
   retained CA-TD3 actors on diagnostic profiles. New Medium/High payload
   experiments therefore still require order-specific CA-TD3 training and
   fair multi-seed evaluation.
5. A G2A hinge penalty remains excluded from this diagnostic round.

## Artifact index

* `summary.json`: all headline results and transitions;
* `official_summary.csv`: exact official results;
* `official_top10.csv`: top ten orders for each objective/profile;
* `benchmark_ranks.csv`: benchmark order ranks under each P1 objective;
* `ga_robustness.csv`: multi-seed and enlarged-budget checks;
* `scale_sweep.csv` / `scale_transitions.csv`: payload-scale scans;
* `hotspot_sweep.csv` / `hotspot_transitions.csv`: 700 MB hotspot scans;
* `representative_profiles.csv`: representative profile comparison;
* `proxy_actual_orders.csv` / `proxy_actual_correlations.csv`: E2 consistency;
* `actor_replay/summary.{json,csv}`: retained-actor replay summary.
