import json
from pathlib import Path

import diagnose_drm_ho_priga_alternatives as diagnostic


ROOT = Path(__file__).resolve().parents[1]
VERIFICATION = (
    ROOT
    / "journal_results"
    / "probability-weighted-contiguous-outage-replay-v1"
    / "summary"
    / "priga_verification.json"
)


def test_diagnostic_second_best_orders_match_exact_priga_audit():
    audit = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    for level in diagnostic.LEVELS:
        expected = tuple(
            audit["exact_enumeration"][level]["second_best_order"]
        )
        assert diagnostic.SECOND_BEST_ORDER[level] == expected
        assert diagnostic.BEST_ORDER == tuple(
            audit["exact_enumeration"][level]["unique_global_optimum"]
        )
