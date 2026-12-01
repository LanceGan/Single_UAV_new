"""Generate the frozen v6 G2A and A2G radio maps.

The two commands intentionally use the same JSON configuration. Existing maps
are never overwritten; use a new output directory for every regeneration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from journal.radio_map_v6 import Config, DEFAULT_CONFIG_PATH, generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Frozen JSON configuration shared by both maps.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        required=True,
        help="New directory that will receive both NPZ files.",
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    options = json.loads(args.config.read_text(encoding="utf-8"))
    config = Config(**options)
    generate("G2A", config, args.outdir, args.batch, not args.no_plot)
    generate("A2G", config, args.outdir, args.batch, not args.no_plot)


if __name__ == "__main__":
    main()
