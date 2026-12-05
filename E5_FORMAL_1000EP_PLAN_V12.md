# E5 formal training plan: 1000 episodes

- Protocol: `paper-final-v12-b2-medium700-1000ep`
- Branch: `feat/final-mac`
- Training episodes: `1000`
- Evaluation interval: `25`
- Seed: `1`
- Payload vectors:
  - Low: `[42,57,25,34,44,23,39,36]` = 300 MB
  - Medium: `[92,97,108,94,80,71,75,83]` = 700 MB
  - High: `[102,108,147,138,132,118,127,128]` = 1000 MB

All learning runs use the frozen 2 MHz maps, deterministic actor-only
`eval_best`, conditional QoS completion reward, and no MapGuide or navigation
pretraining.

## Learning jobs

| Pipeline | Low | Medium | High |
|---|---|---|---|
| DRM-HO | 1000 | 1000 | 1000 |
| Distance-TSP + CA-TD3 | 1000 | 1000 | 1000 |
| EEGA + TD3 | 1000 | 1000 | 1000 |
| CAPUD-inspired PPO | 1000 | 1000 | 1000 |
| SA-D3QN | 1000 | 1000 | 1000 |

Total: 15 learning runs. MCO-A* + EEAP-PSO is deterministic and has no
training episodes; its deterministic result is retained separately.

## Machine assignment

| Machine | Pipelines | Runs | Concurrency |
|---|---|---:|---:|
| Win1 | DRM-HO, CAPUD | 6 | 3 CUDA workers |
| Win2 | Distance-TSP + CA-TD3, SA-D3QN | 6 | 3 CPU workers |
| Mac | EEGA + TD3 | 3 | 3 CPU workers |

Do not split one pipeline's Low/Medium/High across machines.

## Output roots

```text
journal_results/e5-official-v12-b2-medium700-1000ep-v1/mac
journal_results/e5-official-v12-b2-medium700-1000ep-v1/win1
journal_results/e5-official-v12-b2-medium700-1000ep-v1/win2
```

## Win1

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v12-b2-medium700-1000ep-v1/win1 \
  --pipeline drm_ho \
  --pipeline capud_g2a_tsp_ppo \
  --levels low medium high \
  --parallel 3 \
  --device cuda
```

Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. On a 6 GB GPU, reduce
only concurrency if needed.

## Win2

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v12-b2-medium700-1000ep-v1/win2 \
  --pipeline distance_tsp_ca_td3 \
  --pipeline sa_d3qn \
  --levels low medium high \
  --parallel 3 \
  --device cpu
```

## Mac

```bash
python run_final_e5.py \
  --output_root journal_results/e5-official-v12-b2-medium700-1000ep-v1/mac \
  --pipeline eega_td3 \
  --levels low medium high \
  --parallel 3 \
  --device cpu
```

## Completion gates

Each run must:

- execute all 1000 episodes;
- save `training_history.npz` with exactly 1000 entries;
- preserve an online `eval_best` checkpoint;
- pass protocol, map-hash, profile, order, and payload validation;
- retain full mission and QoS failures without substituting target values.

Win machines must preserve local uncommitted work. Pulling this plan never
authorizes `reset --hard`, `checkout --`, or bulk overwrite.
