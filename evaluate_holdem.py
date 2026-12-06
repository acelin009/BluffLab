"""Fresh shuffled deals, repeated with the agents' seats reversed."""
import argparse
import math
import random
import statistics
from agent import decide, load_model, options
from holdem import BIG, Hand


def score(table, baseline, pair_count, seed):
    rng = random.Random(seed)
    paired = []
    for i in range(pair_count):
        deck_seed = rng.getrandbits(64)
        outcomes = []
        for model_seat in (0, 1):
            h = Hand((100, 100), i % 2, random.Random(deck_seed))
            action_rng = random.Random(rng.getrandbits(64))
            while not h.done:
                v = h.observe()
                if h.actor == model_seat:
                    move, _ = decide(v, table, action_rng)
                elif baseline == "check/call":
                    move = ("call" if v.call else "check", None)
                else:
                    move = action_rng.choice(list(options(v).values()))
                h.act(*move)
            outcomes.append((h.stacks[model_seat] - 100) / BIG)
        paired.append(statistics.mean(outcomes))
    bb100 = 100 * statistics.mean(paired)
    margin = 1.96 * 100 * statistics.stdev(paired) / math.sqrt(pair_count)
    return bb100, margin


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=int, default=3000)
    p.add_argument("--seed", type=int, default=91)
    args = p.parse_args()
    if args.pairs < 2:
        p.error("Use at least two deal pairs.")
    model = load_model()
    for opponent in ("check/call", "uniform"):
        mean, margin = score(model["logits"], opponent, args.pairs, args.seed)
        print(f"{opponent}: {mean:+.1f} bb/100 (approx. 95% CI {mean-margin:+.1f} to {mean+margin:+.1f}), "
              f"{2 * args.pairs:,} hands")
