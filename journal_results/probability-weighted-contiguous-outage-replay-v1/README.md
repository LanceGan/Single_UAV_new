# Probability-weighted contiguous outage re-evaluation

This bundle was generated without retraining any model and without modifying the original binary-threshold results.

- `existing_trace_recompute/`: keeps each historical trajectory fixed and recomputes only the probability-weighted continuous outage ledger from logged G2A probabilities.
- `eval_best_actor_replay/`: deterministically reloads retained eval-best actors and replays them in the updated World.  Because the actor observes the current continuous-outage state, these trajectories can differ from the original traces even with frozen weights.
- `summary/`: machine-readable comparison tables and the combined manifest.
