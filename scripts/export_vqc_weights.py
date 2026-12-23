"""Convert saved VQC weights to JSON.

Usage: python scripts/export_vqc_weights.py artifacts/vqc/seed_1001/vqc_weights.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", type=Path)
    path = parser.parse_args().weights
    state = torch.load(path, map_location="cpu", weights_only=True)
    output = path.with_suffix(".json")
    output.write_text(json.dumps({k: v.tolist() for k, v in state.items()}, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
