"""Train both seats by self-play with terminal chip returns (tabular REINFORCE)."""
import argparse
import json
import random
from pathlib import Path
from agent import MODEL_PATH, distribution
from holdem import Hand


def train(hands, seed):
    rng = random.Random(seed)
    table, baselines = {}, {}
    for episode in range(hands):
        stack = 100 if episode % 3 == 0 else rng.randint(2, 198)
        h = Hand((stack, 200 - stack), episode % 2, rng)
        trajectory = []
        while not h.done:
            obs = h.observe()
            key, _, opts, probs = distribution(obs, table)
            choice = rng.choices(range(len(opts)), weights=probs, k=1)[0]
            trajectory.append((h.actor, key, probs, choice))
            h.act(*list(opts.values())[choice])
        for seat, key, probs, choice in trajectory:
            reward = (h.stacks[seat] - h.start[seat]) / 50.0
            baseline = baselines.get(key, 0.0)
            advantage = reward - baseline
            row = table.setdefault(key, [0.0] * len(probs))
            for a, p in enumerate(probs):
                row[a] += 0.045 * advantage * (int(a == choice) - p)
            baselines[key] = baseline + .04 * advantage
    return {"version": 1, "algorithm": "tabular REINFORCE", "hands": hands,
            "seed": seed, "logits": table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    if args.hands < 1:
        parser.error("--hands must be positive")
    model = train(args.hands, args.seed)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(args.out)
    print(f"Trained on {args.hands:,} hands. Saved {len(model['logits']):,} decision states to {args.out}.")
