"""A tabular stochastic policy. Its sole game input is the acting player's observation."""
import json
import math
from collections import Counter
from pathlib import Path
from holdem import rank_hand

MODEL_PATH = Path(__file__).with_name("holdem_policy.json")


def strength(v):
    ranks = [c % 13 + 2 for c in v.hole]
    high, low = sorted(ranks, reverse=True)
    if not v.board:
        if high == low:
            return "high pair" if high >= 10 else "small pair"
        if low >= 10 or (high == 14 and low >= 9):
            return "two high cards"
        if v.hole[0] // 13 == v.hole[1] // 13:
            return "suited"
        return "ace high" if high == 14 else "unpaired"
    cards = v.hole + v.board
    score = rank_hand(cards)
    board_ranks = [c % 13 + 2 for c in v.board]
    if score[0] >= 4:
        made = "straight or better"
    elif score[0] >= 2:
        made = "two pair or trips"
    elif score[0] == 1 and score[1] in ranks:
        made = "top pair or overpair" if score[1] >= max(board_ranks) else "lower pair"
    else:
        made = "unpaired or board pair"
    # Flag draws on incomplete boards. A straight draw needs four distinct ranks.
    if len(v.board) < 5 and score[0] < 4:
        seen = set(ranks + board_ranks)
        if 14 in seen:
            seen.add(1)
        draw = (max(Counter(c // 13 for c in cards).values()) == 4
                or any(len(seen.intersection(range(lo, lo + 5))) == 4 for lo in range(1, 11)))
        if draw:
            made += " + draw"
    return made


def options(v):
    opts = {"match": ("call" if v.call else "check", None)}
    if v.call:
        opts["fold"] = ("fold", None)
    # Sizes are raise-to amounts. Cap model choices at the effective stack.
    effective = min(v.max_to, v.high_bet + v.opponent_stack)
    if v.max_to and effective > v.high_bet:
        for name, fraction in (("half", 0.5), ("pot", 1.0)):
            target = min(v.max_to, max(v.min_to, min(effective, v.high_bet + round((v.pot + v.call) * fraction))))
            move = ("raise", target)
            if move not in opts.values():
                opts[name] = move
    return opts


def describe(move, v):
    kind, target = move
    if kind == "raise":
        return ("Raise to " if v.high_bet else "Bet ") + str(target)
    if kind == "call":
        return f"Call {v.call}"
    return kind.capitalize()


def distribution(v, table):
    opts = options(v)
    price = v.call / (v.pot + v.call)
    price_band = "free" if not v.call else ("small" if price <= .25 else "large")
    depth = min(v.stack, v.opponent_stack) / max(1, v.pot)
    stack_band = "short" if depth < 1 else ("medium" if depth < 4 else "deep")
    feature = strength(v)
    key = "|".join([str(v.street), str(int(v.button)), feature, price_band, stack_band, ",".join(opts)])
    logits = table.get(key, [0.0] * len(opts))
    weights = [math.exp(x - max(logits)) for x in logits]
    denom = sum(weights)
    return key, feature, opts, [x / denom for x in weights]


def decide(v, table, rng):
    key, feature, opts, probs = distribution(v, table)
    moves = list(opts.values())
    idx = rng.choices(range(len(moves)), weights=probs, k=1)[0]
    info = {"feature": feature, "seen": key in table, "action": describe(moves[idx], v),
            "mix": [(describe(m, v), p) for m, p in zip(moves, probs)]}
    return moves[idx], info


def load_model():
    with MODEL_PATH.open(encoding="utf-8") as file:
        data = json.load(file)
    if data.get("version") != 1:
        raise ValueError("Unsupported model format")
    return data
