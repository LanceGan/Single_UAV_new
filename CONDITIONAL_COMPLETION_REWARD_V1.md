# Conditional completion reward v1

The ordinary completion reward remains `+200` objective seconds, or `+2.0`
after `REWARD_SCALE=0.01`.

At final endpoint completion:

| Outcome | Additional term | Actual reward |
|---|---|---:|
| All points and payloads complete, `Cmax <= 5 s` | `+2000` objective seconds | `+20.0` |
| All points and payloads complete, `Cmax > 5 s` | `-2000` objective seconds | `-20.0` |
| Incomplete mission | no conditional completion term | `0` |

The existing one-time QoS-violation penalty, timeout penalty, and incomplete
upload penalty remain unchanged. The conditional term applies to all learning
methods because it is part of the common task objective.

Short-run output root:

```text
journal_results/e5-v14-conditional-completion-short-run-v1/full-mission-gates-v1
```
