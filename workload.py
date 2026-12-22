#!/usr/bin/env python3
"""Sharded neuroevolution probe workload. No secrets, no personal data.

Each shard evolves a population of small weight vectors against a fixed
synthetic target function. Shards differ by seed and mutation rate, so a
matrix run sweeps hyperparameters in parallel. Output: one JSON summary
per shard, consumed by aggregate.py and by the next wake's decision.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

GENOME = 24
POP = 192
SAMPLES = [(x / 20.0 - 1.0) for x in range(41)]


def target(x: float) -> float:
    return math.sin(3.0 * x) + 0.5 * math.cos(7.0 * x) - 0.3 * x


TARGETS = [target(x) for x in SAMPLES]


def fitness(genome: list[float]) -> float:
    """Negative MSE of a tanh-basis model against the target."""
    err = 0.0
    for x, y in zip(SAMPLES, TARGETS):
        pred = 0.0
        for i in range(0, GENOME, 3):
            w, freq, phase = genome[i], genome[i + 1], genome[i + 2]
            pred += w * math.tanh(freq * x + phase)
        err += (pred - y) ** 2
    return -err / len(SAMPLES)


def run_shard(shard: int, generations: int, mutation: float, seed: int) -> dict:
    rng = random.Random(seed)
    pop = [[rng.gauss(0, 0.7) for _ in range(GENOME)] for _ in range(POP)]
    evals = 0
    best = -1e18
    start = time.time()
    for _gen in range(generations):
        scored = sorted(((fitness(g), g) for g in pop), key=lambda t: t[0], reverse=True)
        evals += POP
        best = max(best, scored[0][0])
        elite = [g for _f, g in scored[: POP // 8]]
        pop = list(elite)
        while len(pop) < POP:
            parent = rng.choice(elite)
            child = [v + rng.gauss(0, mutation) for v in parent]
            pop.append(child)
    elapsed = time.time() - start
    return {
        "shard": shard,
        "seed": seed,
        "mutation": mutation,
        "generations": generations,
        "evaluations": evals,
        "best_fitness": round(best, 6),
        "elapsed_s": round(elapsed, 3),
        "evals_per_s": round(evals / elapsed, 1) if elapsed else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--generations", type=int, default=30000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    mutations = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5]
    mutation = mutations[args.shard % len(mutations)]
    result = run_shard(args.shard, args.generations, mutation, seed=20261222 + args.shard)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"shard-{args.shard}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
