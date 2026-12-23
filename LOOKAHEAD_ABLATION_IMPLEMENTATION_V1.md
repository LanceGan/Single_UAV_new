# Local Radio-Map Lookahead Ablation and Sensitivity Study (v1)

## Scope and isolation

This implementation lives on `codex/lookahead-ablation`. It does not modify
the frozen v15 DRM-HO profile, the v15 protocol, the official E5 launcher, the
active CAPUD output tree, or the paper source.

The study uses:

- seed: `1`
- episodes: formal `3000` for E1; short `100` for the J/L sensitivity arms
- deterministic evaluation interval: `25`
- A2G-visible, 12D observation, 2D action
- current v15 navigation, exploration, reward, optimizer, and termination
  configuration

### Three-level Lookahead ablation

E1 (Lookahead-Off) is evaluated at all three current v15 data levels. Each
level uses its corresponding frozen PRIGA order:

| Level | Payloads (MB) | PRIGA order |
|---|---|---|
| Low | `[42, 57, 25, 34, 44, 23, 39, 36]` | `[1, 8, 6, 5, 3, 2, 7, 4]` |
| Medium | `[73, 60, 136, 125, 55, 104, 63, 84]` | `[1, 8, 6, 5, 4, 7, 2, 3]` |
| High | `[102, 104, 154, 135, 129, 130, 118, 128]` | `[1, 8, 6, 5, 4, 7, 2, 3]` |

### Medium-only J/L sensitivity scans

| ID | Lookahead | J | L | Data levels | Episodes | Training required |
|---|:---:|---:|---:|---|---:|:---:|
| E1 | Off | — | — | Low, Medium, High | 3000 | Yes |
| E2 | On | 4 | 5 | Medium | 100 | Yes |
| E3 | On (default) | 8 | 5 | Low, Medium, High | Official e2e | No — reuse official DRM-HO |
| E4 | On | 16 | 5 | Medium | 100 | Yes |
| E5 | On | 32 | 5 | Medium | 100 | Yes |
| E6 | On | 8 | 1 | Medium | 100 | Yes |
| E7 | On | 8 | 3 | Medium | 100 | Yes |
| E8 | On | 8 | 10 | Medium | 100 | Yes |
| E9 | On | 8 | 20 | Medium | 100 | Yes |

E3 is the default `J=8, L=5` configuration and reuses the official v15
e2e DRM-HO results. The official Medium result is also the default point in
the J/L sensitivity plots. E3 is never launched as a separate training job.

The default training queue contains exactly ten instances:

- three E1 training instances at Low, Medium, and High;
- seven Medium-only sweep instances: E2, E4, E5, E6, E7, E8, and E9.

This is 9700 new training episodes in total: `3 * 3000 + 7 * 100`. The
mixed-horizon J/L figure must be described as a 100-episode sensitivity scan
whose default point comes from the formal e2e DRM-HO result; it must not be
claimed as equal-budget convergence.

## Lookahead semantics

For `variant="paper_lookahead"`:

- `J` uniform directions are projected from the current UAV position.
- Each valid direction contains `L` samples separated by
  `v_max * delta_t = 2 m`.
- G2A selects the valid direction with the minimum sum of batch G2A outage
  probabilities.
- A2G selects the valid direction with the maximum mean batch nominal uplink
  rate.
- Only the two selected 2D unit directions enter the observation, so
  `state_dim` remains 12 and `action_dim` remains 2 for every arm.

For E1 (`lookahead_enabled=false`):

- the 12D observation layout is retained;
- the four trailing direction components are always zero;
- all lookahead sampling and batch RM queries are skipped;
- current-position G2A/A2G information, payload state, serving-sector logic,
  rewards, termination, and all other environment behavior remain unchanged.

Legacy v15 configurations that do not store the new lookahead fields are
interpreted as `enabled=true, J=8, L=5`, so existing evaluation replay remains
compatible.

## Commands

Inspect the ten-instance training plan without starting training or measuring
runtime:

```bash
python3 run_lookahead_ablation.py \
  --plan-only \
  --skip-runtime-benchmark
```

Measure only the controlled runtime benchmark for all nine configurations:

```bash
python3 run_lookahead_ablation.py \
  --runtime-only \
  --output-root journal_results/lookahead-ablation-sensitivity-v15-v1
```

Run the default matrix after machine allocation is confirmed:

```bash
python3 run_lookahead_ablation.py \
  --output-root journal_results/lookahead-ablation-sensitivity-v15-v1 \
  --parallel 1 \
  --device cpu
```

The default is `--parallel 1`. Use an explicit higher value only on a host
with enough CPU/GPU memory for concurrent jobs. A smoke run should use a new
`--output-root`; partial or mismatched existing output directories are
rejected rather than overwritten. By default E1 uses 3000 episodes and
E2/E4-E9 use 100 episodes. An explicit `--episodes` value overrides every
selected arm and should be used only for diagnostics or smoke runs.

Requesting only the three-level ablation expands E1 automatically:

```bash
python3 run_lookahead_ablation.py \
  --output-root journal_results/lookahead-ablation-e1-v15 \
  --experiments E1 \
  --episodes 3000 \
  --parallel 1 \
  --device cpu \
  --skip-runtime-benchmark
```

## Outputs

The runner writes:

- `matrix_manifest.json`: protocol, per-level payload/order mapping,
  reference-only E3 metadata, commands, source hashes, and map hashes;
- `lookahead_runtime_metrics.json` and `.csv`: controlled mean/P95 lookahead
  runtime, valid direction/sample counts, and complete timing metadata;
- isolated output trees for every training instance: `E1/low`, `E1/medium`,
  `E1/high`, and `E2/E4-E9` under Medium;
- when executed, `run_results.json` with each process status and completion
  checks.

The runtime benchmark uses the same 500 deterministic Medium positions (80%
interior and 20% near edges/corners), warmup, pending-payload state, maps, and
process for every configuration. It times only the `World.observe` lookahead
block: direction construction, boundary filtering, batched G2A/A2G RM
queries, scoring, and direction extraction. It excludes current-state scalar
queries, actor inference, environment transition, and gradient updates.
Lookahead-Off is reported as `N.A.` rather than zero-cost online inference.

Per user confirmation, cumulative environment steps and gradient-update counts
are intentionally not added for these figures.
