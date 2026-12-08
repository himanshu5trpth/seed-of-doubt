#!/usr/bin/env python3
"""Synthetic deterministic-per-seed ML experiment fixture for Seed of Doubt.

NOTE: This script is an intentionally synthetic benchmark fixture used to
demonstrate multi-seed variance and Seed-42 rank flips with zero third-party
dependencies. It never claims to be a real neural-network training run.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

# Calibrated synthetic profiles for pre-registered seeds [42, 101, 202, 303, 404]:
# - baseline: steady across seeds (mean ~0.8184)
# - candidate: wins big on lucky seed=42 (0.8460), then collapses on 101..404
# - stable_candidate: genuinely improves across every pre-registered seed
CALIBRATED_ACCURACY = {
    "baseline": {
        42: 0.8120,
        101: 0.8190,
        202: 0.8240,
        303: 0.8160,
        404: 0.8210,
    },
    "candidate": {
        42: 0.8460,
        101: 0.7810,
        202: 0.7740,
        303: 0.7980,
        404: 0.7890,
    },
    "stable_candidate": {
        42: 0.8410,
        101: 0.8450,
        202: 0.8490,
        303: 0.8380,
        404: 0.8440,
    },
}


def run_synthetic_trial(arm: str, seed: int) -> dict[str, object]:
    random.seed(seed)
    _hash_seed = os.environ.get("PYTHONHASHSEED", str(seed))

    if seed in CALIBRATED_ACCURACY[arm]:
        acc = CALIBRATED_ACCURACY[arm][seed]
    else:
        rng = random.Random(seed)
        if arm == "baseline":
            acc = round(0.818 + rng.uniform(-0.006, 0.006), 4)
        elif arm == "candidate":
            acc = round(0.790 + rng.uniform(-0.025, 0.025), 4)
        else:
            acc = round(0.843 + rng.uniform(-0.005, 0.005), 4)

    loss = round(max(0.05, 1.15 - acc + random.uniform(-0.005, 0.005)), 4)
    return {
        "synthetic_simulation": True,
        "arm": arm,
        "seed": seed,
        "pythonhashseed": _hash_seed,
        "accuracy": acc,
        "val_loss": loss,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic multi-seed experiment fixture.")
    parser.add_argument("--arm", choices=["baseline", "candidate", "stable_candidate"], default="baseline")
    parser.add_argument("--seed", type=int, default=42, help="Trial seed (default: 42).")
    parser.add_argument("--out", default="", help="Optional path to write JSON metrics.")
    parser.add_argument("--crash-seed", type=int, default=None, help="Optional seed to simulate a non-zero crash.")
    args = parser.parse_args()

    if args.crash_seed is not None and args.seed == args.crash_seed:
        raise RuntimeError(f"Simulated CUDA OOM / divergence on seed={args.seed}")

    payload = run_synthetic_trial(args.arm, args.seed)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
