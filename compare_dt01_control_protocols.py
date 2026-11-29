"""Compare direct 0.1 s control with the held-command sensitivity run."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "journal_results" / "v5-dt01-b20-eval"
DIRECT = ROOT / "journal_results" / "v5-dt01-b20-eval-direct-control0p1"


def _records(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        (record["experiment"], record["method"], record["level"]): record
        for record in payload["records"]
    }


def main():
    held = _records(BASE / "summary.json")
    direct = _records(DIRECT / "summary.json")
    if held.keys() != direct.keys():
        raise ValueError("protocol summaries contain different result sets")
    rows = []
    for key in sorted(held):
        a, b = held[key], direct[key]
        rows.append(
            {
                "experiment": key[0],
                "method": key[1],
                "level": key[2],
                "held_objective_s": a["objective_s"],
                "direct_objective_s": b["objective_s"],
                "objective_delta_s": (
                    b["objective_s"] - a["objective_s"]
                    if a["objective_s"] is not None
                    and b["objective_s"] is not None
                    else None
                ),
                "held_outage_s": a["contiguous_outage_s"],
                "direct_outage_s": b["contiguous_outage_s"],
                "outage_delta_s": (
                    b["contiguous_outage_s"] - a["contiguous_outage_s"]
                ),
                "held_complete": a["complete"],
                "direct_complete": b["complete"],
                "held_feasible": a["feasible"],
                "direct_feasible": b["feasible"],
            }
        )
    columns = list(rows[0])
    target = BASE / "control_protocol_comparison.csv"
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {"records": len(rows), "output": str(target.resolve())},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
