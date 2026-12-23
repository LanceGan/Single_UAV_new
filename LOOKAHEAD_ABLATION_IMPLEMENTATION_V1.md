# Local Radio-Map Lookahead Ablation and Sensitivity Study (v1)

## Scope and isolation

This implementation lives on `codex/lookahead-ablation`. It does not modify
the frozen v15 DRM-HO profile, the v15 protocol, the official E5 launcher, the
active CAPUD output tree, or the paper source.

The study uses the current v15 Medium scenario:

- payloads: `[73, 60, 136, 125, 55, 104, 63, 84]` MB
- frozen PRIGA order: `[1, 8, 6, 5, 4, 7, 2, 3]`
- seed: `1`
- episodes: `3000`
- deterministic evaluation interval: `25`
- A2G-visible, 12D observation, 2D action
- current v15 navigation, exploration, reward, optimizer, and termination
  configuration

Each arm trains from scratch. The only changed controls are lookahead
enablement, direction count `J`, and sample count `L`.

| ID | Lookahead | J | L | Lookahead distance |
|---|---|---:|---:|---:|
| E1 | Off | — | — | — |
| E2 | On | 4 | 5 | 10 m |
| E3 | On (default) | 8 | 5 | 10 m |
| E4 | On | 16 | 5 | 10 m |
| E5 | On | 32 | 5 | 10 m |
| E6 | On | 8 | 1 | 2 m |
| E7 | On | 8 | 3 | 6 m |
| E8 | On | 8 | 10 | 20 m |
| E9 | On | 8 | 20 | 40 m |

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

Inspect the nine-job plan and write the manifest without starting training:

```bash
python3 run_lookahead_ablation.py \
  --plan-only \
  --skip-runtime-benchmark
```

Measure only the controlled lookahead runtime benchmark:

```bash
python3 run_lookahead_ablation.py \
  --runtime-only \
  --output-root journal_results/lookahead-ablation-sensitivity-v15-v1
```

Run the full matrix after machine allocation is confirmed:

```bash
python3 run_lookahead_ablation.py \
  --output-root journal_results/lookahead-ablation-sensitivity-v15-v1 \
  --episodes 3000 \
  --parallel 1 \
  --device cpu
```

The default is `--parallel 1`. Use an explicit higher value only on a host
with enough CPU/GPU memory for concurrent jobs. A smoke run should use a new
`--output-root`; partial or mismatched existing output directories are
rejected rather than overwritten.

## Outputs

The runner writes:

- `matrix_manifest.json`: protocol, payloads, order, profile, commands, source
  hashes, and map hashes;
- `lookahead_runtime_metrics.json` and `.csv`: controlled mean/P95 lookahead
  runtime, valid direction/sample counts, and complete timing metadata;
- one isolated output tree per arm (`E1` through `E9`);
- when executed, `run_results.json` with each process status and completion
  checks.

The runtime benchmark uses the same 500 deterministic positions (80% interior
and 20% near edges/corners), warmup, pending-payload state, maps, and process
for every arm. It times only the `World.observe` lookahead block: direction
construction, boundary filtering, batched G2A/A2G RM queries, scoring, and
direction extraction. It excludes current-state scalar queries, actor
inference, environment transition, and gradient updates. Lookahead-Off is
reported as `N.A.` rather than zero-cost online inference.

Per user confirmation, cumulative environment steps and gradient-update counts
are intentionally not added for these figures.
