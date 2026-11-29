"""Build the actor-evaluation manifest for E1, E3, and E4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_DATA = ROOT.parent / "P3" / "figs" / "v5" / "source_data"
DEFAULT_OUTPUT = (
    ROOT
    / "journal_results"
    / "v5-dt01-b20-eval"
    / "manifests"
    / "paper_actor_records.json"
)
LOW_ORDER = [1, 6, 2, 3, 5, 4]
MEDIUM_HIGH_ORDER = [1, 6, 5, 4, 2, 3]


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _config(source):
    path = Path(source) / "run_config.json"
    return _read(path) if path.is_file() else {}


def _actor_in(source, token="actoreval_best"):
    models = Path(source) / "models"
    matches = sorted(models.glob(f"*{token}*.pth"))
    if not matches:
        raise FileNotFoundError(f"no eval-best actor under {models}")
    return str(matches[0].resolve())


def _order_from(source, fallback):
    return [int(value) for value in _config(source).get("order", fallback)]


def _e1_records():
    payload = _read(SOURCE_DATA / "e1_payload_trajectories_v5.json")
    records = []
    for record in payload["records"]:
        if not record.get("actor"):
            continue
        source = Path(record["run"])
        records.append(
            {
                "group": "E1",
                "method": f"E1 {record['method']}",
                "level": record["level"],
                "source": str(source.resolve()),
                "actor": str(Path(record["actor"]).resolve()),
                "inspection_order": _order_from(source, LOW_ORDER),
            }
        )
    return records


def _e3_records():
    payload = _read(SOURCE_DATA / "e3_a2g_ablation_v5.json")
    records = []
    for record in payload["records"]:
        source = Path(record["source_path"])
        records.append(
            {
                "group": "E3",
                "method": f"E3 {record['method']}",
                "level": record["level"],
                "source": str(source.resolve()),
                "actor": _actor_in(source),
                "inspection_order": _order_from(source, LOW_ORDER),
            }
        )
    return records


def _e4_qos_actor(run_dir, level, budget):
    run_dir = Path(run_dir)
    candidates = sorted(run_dir.glob("models/*actoreval_best*.pth"))
    if candidates:
        return str(candidates[0].resolve())
    bundle = ROOT / "sync_bundles" / "v4_eval_best_actors"
    if level == "Low" and budget in (3.0, 4.0, 5.0, 6.0, 8.0):
        if budget == 6.0:
            return str((bundle / "w50-50_qos6_actor.pth").resolve())
        if budget == 5.0 and not (
            ROOT
            / "journal_results"
            / "qos-sweep"
            / "qos50"
            / "A"
            / "low"
            / "td3_bc"
        ).is_dir():
            return None
        legacy = ROOT / "journal_results" / "qos-sweep" / f"qos{int(budget)}0" / "A" / "low" / "td3_bc"
        return _actor_in(legacy)
    if level == "Medium" and budget == 6.0:
        return str((bundle / "medium_qos6_actor.pth").resolve())
    if level == "High" and budget == 6.0:
        return str((bundle / "high_qos6_actor.pth").resolve())
    raise FileNotFoundError(f"no QoS {budget:g} actor for {level}: {run_dir}")


def _e4_weight_actor(run_dir, level, w1, w2):
    run_dir = Path(run_dir)
    candidates = sorted(run_dir.glob("models/*actoreval_best*.pth"))
    if candidates:
        return str(candidates[0].resolve())
    bundle = ROOT / "sync_bundles" / "v4_eval_best_actors"
    label = (
        "w80-20_qos6_actor.pth"
        if w1 == 0.8
        else "w20-80_qos6_actor.pth"
        if w1 == 0.2
        else None
    )
    if level == "Low" and label:
        return str((bundle / label).resolve())
    if level == "Low" and (w1, w2) == (0.5, 0.5):
        return str((bundle / "w50-50_qos6_actor.pth").resolve())
    if level == "Medium" and (w1, w2) == (0.5, 0.5):
        return str((bundle / "medium_qos6_actor.pth").resolve())
    if level == "High" and (w1, w2) == (0.5, 0.5):
        return str((bundle / "high_qos6_actor.pth").resolve())
    raise FileNotFoundError(
        f"no weight ({w1:g}, {w2:g}) actor for {level}: {run_dir}"
    )


def _e4_qos_records():
    payload = _read(SOURCE_DATA / "e4_qos_table_v5.json")
    records = []
    fallback = {
        "Low": LOW_ORDER,
        "Medium": MEDIUM_HIGH_ORDER,
        "High": MEDIUM_HIGH_ORDER,
    }
    for record in payload["records"]:
        level = record["level"]
        budget = float(record["qos_budget_s"])
        source = Path(record["source_path"])
        if source.suffix == ".npz":
            if level == "Low" and budget == 6.0:
                source = (
                    ROOT
                    / "journal_results"
                    / "v4-qos"
                    / "w50-50"
                    / "qos6"
                    / "A"
                    / "low"
                    / "td3_bc"
                )
            else:
                source = (
                    ROOT
                    / "journal_results"
                    / "qos-sweep"
                    / f"qos{int(budget)}0"
                    / "A"
                    / "low"
                    / "td3_bc"
                )
        records.append(
            {
                "group": "E4-QoS",
                "method": f"E4 QoS {budget:g}",
                "level": level,
                "outage_max_s": budget,
                "source": str(source.resolve()),
                "actor": _e4_qos_actor(source, level, budget),
                "inspection_order": _order_from(source, fallback[level]),
            }
        )
    return records


def _e4_weight_records():
    payload = _read(SOURCE_DATA / "e4_weight_table_v5.json")
    records = []
    fallback = {
        "Low": LOW_ORDER,
        "Medium": MEDIUM_HIGH_ORDER,
        "High": MEDIUM_HIGH_ORDER,
    }
    for record in payload["records"]:
        level = record["level"]
        w1, w2 = float(record["w1"]), float(record["w2"])
        source = Path(record["source_path"])
        records.append(
            {
                "group": "E4-weight",
                "method": f"E4 weight {w1:.1f}-{w2:.1f}",
                "level": level,
                "w1": w1,
                "w2": w2,
                "source": str(source.resolve()),
                "actor": _e4_weight_actor(source, level, w1, w2),
                "inspection_order": _order_from(source, fallback[level]),
            }
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    records = [
        *_e1_records(),
        *_e3_records(),
        *_e4_qos_records(),
        *_e4_weight_records(),
    ]
    for record in records:
        if record["actor"]:
            actor = Path(record["actor"])
            if not actor.is_file():
                raise FileNotFoundError(actor)
    payload = {
        "protocol": {
            "purpose": "actor-based E1/E3/E4 re-evaluation at 0.1 s",
            "health": "eval-best actors only",
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "records": len(records),
                "groups": {
                    group: sum(record["group"] == group for record in records)
                    for group in sorted({record["group"] for record in records})
                },
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
