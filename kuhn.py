from itertools import permutations

CARDS = "JQK"  # Weakest to strongest
DEALS = tuple(permutations(CARDS, 2))

# x = check, b = bet, f = fold, c = call
# Each key is the action history. Its value contains the legal next actions.
ACTIONS = {
    "": "xb",
    "x": "xb",
    "b": "fc",
    "xb": "fc",
}

# A player sees only their own card and the public action history.
KEYS = [(card, history) for history in ACTIONS for card in CARDS]


def payoff(cards, history):
    """Return player 1's net chips at the end of a hand."""
    if history == "bf":      # Player 1 bet and player 2 folded
        return 1
    if history == "xbf":     # Player 1 checked, faced a bet, and folded
        return -1

    stake = 1 if history == "xx" else 2
    p1_wins = CARDS.index(cards[0]) > CARDS.index(cards[1])
    return stake if p1_wins else -stake


def normalize(weights):
    total = sum(weights)
    if total == 0:
        return (0.5, 0.5)
    return tuple(w / total for w in weights)


def train(iterations=10_000):
    regrets = {key: [0.0, 0.0] for key in KEYS}
    totals = {key: [0.0, 0.0] for key in KEYS}

    def visit(cards, history, reach, policy):
        if history not in ACTIONS:
            return payoff(cards, history)

        player = len(history) % 2
        key = (cards[player], history)
        probs = policy[key]
        values = []

        for action, prob in zip(ACTIONS[history], probs):
            child_reach = list(reach)
            child_reach[player] *= prob
            values.append(visit(cards, history + action, child_reach, policy))

        value = sum(p * v for p, v in zip(probs, values))

        # Values are in player 1's chips. Player 2 has the opposite payoff.
        sign = 1 if player == 0 else -1
        for i in range(2):
            regrets[key][i] += reach[1 - player] * sign * (values[i] - value)
            totals[key][i] += reach[player] * probs[i]

        return value

    for _ in range(iterations):
        # Freeze the strategy while evaluating all six possible deals.
        policy = {
            key: normalize([max(0, r) for r in action_regrets])
            for key, action_regrets in regrets.items()
        }
        for cards in DEALS:
            visit(cards, "", [1.0, 1.0], policy)

    return {key: normalize(weights) for key, weights in totals.items()}