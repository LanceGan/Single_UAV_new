"""Validate a frozen v6 G2A/A2G map pair."""

from __future__ import annotations

import argparse
from pathlib import Path

from journal.radio_map_reader import RadioMapBundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expected-config", type=Path)
    args = parser.parse_args()

    bundle = RadioMapBundle.load(
        args.directory / "RadioMap_G2A.npz",
        args.directory / "RadioMap_A2G.npz",
        expected_config_path=args.expected_config,
    )
    summary = bundle.summary()
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
