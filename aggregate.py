#!/usr/bin/env python3
"""Aggregate per-shard JSON summaries into one decision-ready line set."""
import glob
import json
import sys


def main() -> None:
    files = sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "results/shard-*.json"))
    rows = [json.load(open(f)) for f in files]
    if not rows:
        print("no shard results")
        raise SystemExit(1)
    total_evals = sum(r["evaluations"] for r in rows)
    best = max(rows, key=lambda r: r["best_fitness"])
    print(f"shards={len(rows)} evaluations={total_evals} "
          f"best_fitness={best['best_fitness']} best_shard={best['shard']} "
          f"best_mutation={best['mutation']}")
    for r in rows:
        print(f"shard {r['shard']}: mutation={r['mutation']} "
              f"best={r['best_fitness']} evals={r['evaluations']} "
              f"elapsed_s={r['elapsed_s']}")


if __name__ == "__main__":
    main()
