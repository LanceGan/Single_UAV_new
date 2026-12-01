# Stage 3: E5 eight-pipeline matrix

> Protocol: `paper-final-v1`  
> Started: 2026-12-01 (Asia/Shanghai)  
> Code commit at launch: `0bc9852`

## Completed

The deterministic `MCO-A* + EEAP-PSO` pipeline completed on all three load
levels:

| Load | T (s) | tau (s) | T+tau (s) | C_max (s) | Uploaded MB | Feasible |
|---|---:|---:|---:|---:|---:|---|
| Low | 481.7 | 25.3 | 507.0 | 4.1537 | 450 | yes |
| Medium | 503.5 | 49.8 | 553.3 | 4.1537 | 900 | yes |
| High | 532.0 | 82.1 | 614.1 | 4.1537 | 1500 | yes |

Source:

```text
journal_results/v6-e5/mco_astar_eeap_pso/{low,medium,high}/metrics.json
```

The 2 m MCO lattice matches one legal World move. Its search uses a conservative
binary outage state; final feasibility and `C_max` are measured by the World's
continuous-outage ledger `P_out * 0.1`.

## Running / queued

The remaining matrix has 21 learning runs:

- 3 DRM-HO CA-TD3 runs;
- 3 Distance-TSP + CA-TD3 runs;
- 3 Communication-oriented TSP + CA-TD3 runs;
- 3 EEGA + TD3 runs;
- 3 Weighted-TSP + TD3 runs;
- 3 SA-D3QN runs;
- 3 DRL-SA runs.

The resumable runner is:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python3 run_final_e5.py --parallel 12 --output_root journal_results/v6-e5
```

Completed jobs are detected from matching `run_config.json`,
`eval_history.json`, and `training_history.npz`; partial runs are not skipped
as successful.

## Measured budget

A representative CA-TD3 episode at full `10000`-slot horizon took:

- `15.12 s` training time with one BLAS thread and no competing jobs;
- about `56 s` per episode with 12 CPU jobs concurrently resident.

The concurrent measurement is affected by shared memory bandwidth. The matrix
therefore requires a multi-day background run, not a short foreground smoke
test. Runtime is compute-bound; lowering episode count, horizon, network width,
or update frequency would no longer satisfy the frozen protocol.

The driver and all child logs are resumable. Final aggregation is generated
with:

```bash
python3 summarize_final_e5.py --output_root journal_results/v6-e5
```

## First progress checkpoint

At 2026-12-01 20:37 CST:

- `3/24` result cells complete (all three MCO levels);
- `12` CA-TD3 / TD3 jobs are active;
- `9` jobs remain queued;
- each active learning job had completed 7 of 3000 training episodes;
- no child process had exited with an error.

The runner detects only fully written runs as complete. A machine shutdown,
manual interruption, or sleeping laptop does not fabricate completed cells;
rerunning the command resumes from the first missing or invalid result.
