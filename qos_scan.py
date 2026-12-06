"""QoS-budget-dependent G2A guidance schedule for DRM-HO scans."""

from __future__ import annotations

from dataclasses import dataclass


BASE_QOS_BUDGET_S = 5.0
QOS_BUDGETS_S = (2.0, 4.0, 6.0, 8.0, 10.0)
BASE_OUTAGE_RISK_WEIGHT = 40.0
BASE_CONTIGUOUS_OUTAGE_WEIGHT = 200.0
BASE_QOS_VIOLATION_PENALTY = 1000.0
BASE_FEASIBLE_COMPLETION_REWARD = 2000.0
BASE_INFEASIBLE_COMPLETION_PENALTY = 2000.0


@dataclass(frozen=True)
class QoSScanSchedule:
    qos_budget_s: float
    scale: float
    outage_risk_weight: float
    contiguous_outage_weight: float
    qos_violation_penalty: float
    feasible_completion_reward: float
    infeasible_completion_penalty: float


def scale_for_qos(qos_budget_s: float) -> float:
    qos_budget_s = float(qos_budget_s)
    if qos_budget_s <= 0.0:
        raise ValueError("qos_budget_s must be positive")
    ratio = BASE_QOS_BUDGET_S / qos_budget_s
    return ratio * ratio if qos_budget_s < BASE_QOS_BUDGET_S else ratio


def schedule_for_qos(qos_budget_s: float) -> QoSScanSchedule:
    scale = scale_for_qos(qos_budget_s)
    return QoSScanSchedule(
        qos_budget_s=float(qos_budget_s),
        scale=scale,
        outage_risk_weight=BASE_OUTAGE_RISK_WEIGHT * scale,
        contiguous_outage_weight=BASE_CONTIGUOUS_OUTAGE_WEIGHT,
        qos_violation_penalty=BASE_QOS_VIOLATION_PENALTY * scale,
        feasible_completion_reward=BASE_FEASIBLE_COMPLETION_REWARD * scale,
        infeasible_completion_penalty=BASE_INFEASIBLE_COMPLETION_PENALTY * scale,
    )
