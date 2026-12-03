# Paper-Parameter Rerun: Pre-Change Audit

> Date: 2026-11-30
> Source specification: `/Users/ganruijie.1/grj/P3-13ye-gpt/DRM_HO_final13.tex`
> Archived branch: `archive/feat-mac-v5-2026-11-30`
> Archived tag: `snapshot/feat-mac-v5-2026-11-30`
> Archived commit: `e711f798eefcbe20c84b8523d02672e2cc12503d`
> Active rerun branch: `feat/sumulation_final`

## 1. Scope and status

The complete tracked state of the previous `feat/mac` simulation code and
results was frozen before any code changes. The new
`feat/sumulation_final` branch inherits that commit and will be used only for
the paper-parameter rerun.

This audit does not implement changes. It records the parameters and
configuration decisions that must be resolved before modifying simulation
code.

The previous results under `feat/mac` remain provenance only. They must not be
mixed with results generated on `feat/sumulation_final`.

## 2. Authoritative definitions

### 2.1 Continuous outage

The manuscript defines the running continuous outage as

```text
C[n+1] = C[n] + P_out[n] * delta_t,  if P_out[n] >= kappa_out
C[n+1] = 0,                          otherwise
```

The mission tracks `C_max = max_n C[n]`, and feasibility requires
`C_max <= T_out_max`. A stable slot resets the current interval but does not
erase an earlier peak.

The current code instead adds the full slot duration when
`P_out[n] >= kappa_out`; it does not multiply by `P_out[n]`. The rerun must
follow the manuscript definition.

PRIGA's edge-level outage exposure is a separate additive quantity. It sums
all unstable intervals along a reference edge and does not reset at recovery.

### 2.2 Inspection arrival and upload completion

The rerun configuration must define:

- inspection acceptance radius;
- whether a UAV may continue flying while uploading;
- whether entering the next inspection acceptance region with pending data is
  a mission failure;
- whether a QoS violation terminates the episode or is only recorded and
  evaluated at the end.

The current `World` uses a 50 m acceptance radius in physical units and rejects
arrival when the preceding payload is not fully uploaded.

## 3. Required parameter reconciliation

The target column below follows the current manuscript. No value should be
changed until this table is confirmed.

| Item | Manuscript | Current implementation | Required action |
|---|---:|---:|---|
| GBS count / sectors | 4 / 3 per GBS | 4 / 3 per GBS | Match |
| Inspection points | 6 | 6 | Match |
| Area | 2 km x 2 km | 2 km x 2 km | Match |
| Carrier frequency | 2 GHz | 2 GHz | Match |
| Bandwidth | 10 MHz | 10 MHz in the current protocol and B10 maps | Audit every training/evaluation entry |
| A2G noise | -100 dBm | -100 dBm | Match |
| G2A noise | -100 dBm | approximately -140 dBm | Resolve before map/outage regeneration |
| GBS transmit power | 0.15 W | 0.1 W | Change or revise manuscript |
| UAV transmit power | 0.1 W | 0.1 W | Match |
| Outage budget | 5 s | 6 s in V5 launchers | Change or revise manuscript |
| Continuous-outage accumulation | `P_out * delta_t` | binary `delta_t` | Implement manuscript definition |
| Maximum UAV speed | 20 m/s | 50 m/s | Change or revise manuscript |
| UAV altitude | 100 m | 100 m | Match |
| GBS height | 25 m | 25 m | Match |
| Building area ratio | 0.2 | 0.2 | Match |
| Building density | 100 | 50 | Change or revise manuscript |
| Building height scale | 30 m | 30 m | Match |
| Maximum building height | 50 m | 40 m | Change or revise manuscript |
| Terrain | Not specified in manuscript | 0-60 m terrain layer | Document or remove |
| Payload: Low | `[80,100,60,70,80,60]` MB | `[90,90,60,60,90,60]` MB | Use manuscript vector |
| Payload: Medium | `[160,170,180,110,130,150]` MB | `[180,180,180,120,120,120]` MB | Use manuscript vector |
| Payload: High | `[220,230,280,270,260,240]` MB | `[210,290,290,290,210,210]` MB | Use manuscript vector |
| Rate units | Shannon rate, payload in MB | MB/s conversion in current helper | Keep `/8` throughout |
| Training episodes | 3000 | 3000 | Match |
| Slots per episode | 2000 | 2000 in V5 launcher; some legacy runs use 1000 | Define `delta_t` and enforce one horizon |
| TD3 hidden width/layers | 256 / 3 hidden layers | 256 / 3 hidden layers | Match |
| TD3 learning rates | actor `1e-4`, critic `1e-3` | Match | Match |
| TD3 gamma / batch / buffer / tau | `0.995 / 256 / 2e5 / 0.005` | Match | Match |
| Exploration angle noise | `0.3 -> 0.05` over first 60% | Match | Match |
| PRIGA population / generations | 25 / 500 | 25 / 500 | Match |
| PRIGA parent ratio / mutation | 20% / 0.05 | 20% / 0.05 | Match |
| PRIGA rate term | `I_i / mean_R`, with `R` in MB/s | Uses `log2(1+SNR)` without `B/8` | Align with manuscript |
| PRIGA outage term | `P_out * indicator(P_out >= kappa) * delta_t` | Binary outage duration | Align with manuscript |
| PRIGA final result | Best GA-found permutation | Exact 6-node enumeration overrides GA if different | Decide whether to remove fallback or disclose hybrid method |
| CA-TD3 training | Standard TD3 as described | `td3_bc` with MapGuide demonstrations and behavior cloning in formal runs | Decide method and document it |
| Action | `[speed, absolute heading]` | `[relative heading, displacement]` | Align model/MDP and implementation |
| Inspection radius | Manuscript does not state it in active settings; earlier comment says 5 m | 50 m | Add the chosen value to manuscript and config |
| G2A SINR threshold | Not stated in active simulation setting | 3 dB | Add to manuscript and config |
| Outage probability threshold | Not stated in active simulation setting | 0.5 | Add to manuscript and config |
| Seed and model selection | Not stated | Seed 1 and deterministic `eval_best` | Add evaluation protocol |

## 4. Configuration changes to make after approval

1. Create one canonical simulation configuration loaded by all training,
   planning, evaluation, and plotting scripts.
2. Remove implicit defaults that differ from the manuscript.
3. Record all physical parameters and hashes in every `run_config.json`.
4. Use the same training and evaluation control interval.
5. Select every reported actor by a predeclared deterministic rule.
6. Write incomplete, timeout, upload-failure, and QoS-violation outcomes
   without substituting target values.
7. Regenerate radio maps if any propagation, noise, power, building, or terrain
   parameter changes.
8. Recompute PRIGA orders for the selected payload vectors and rate/outage
   definitions.
9. Re-run every E1-E5 experiment; do not transplant old result values.

## 5. Decisions still required before coding

- Should the rerun follow the manuscript's 5 s outage budget or retain 6 s as
  a superseded experiment?
- Is the manuscript's `-100 dBm` noise intended for both links?
- Is the 0-60 m terrain layer part of the paper model?
- What is the intended inspection acceptance radius?
- What is the intended time step? The manuscript specifies 2000 slots but no
  explicit `delta_t`.
- Should CA-TD3 be standard TD3 or demonstration-assisted TD3-BC?
- Should PRIGA remain a pure GA, or is exact 6-node fallback part of the
  proposed algorithm?
- Should model selection use one seed and `eval_best`, or add independent
  training seeds?

## 6. Freeze rule

`feat/mac` is frozen at `e711f79` and must not receive the paper-parameter
rerun. All new implementation and results belong on
`feat/sumulation_final`. Existing untracked local files and unrelated dirty
files must be preserved and excluded from commits.
