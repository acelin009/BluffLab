from itertools import product
from kuhn import ACTIONS, CARDS, DEALS, KEYS, payoff, train


def expected_value(p1, p2):
    """Expected net chips per hand for player 1."""
    def visit(cards, history):
        if history not in ACTIONS:
            return payoff(cards, history)

        seat = len(history) % 2
        policy = (p1, p2)[seat]
        probs = policy[cards[seat], history]

        return sum(
            prob * visit(cards, history + action)
            for action, prob in zip(ACTIONS[history], probs)
        )

    return sum(visit(cards, "") for cards in DEALS) / len(DEALS)


def pure_plans(seat):
    keys = [key for key in KEYS if len(key[1]) % 2 == seat]

    for choices in product((0, 1), repeat=len(keys)):
        yield {
            key: ((1, 0) if choice == 0 else (0, 1))
            for key, choice in zip(keys, choices)
        }


def exploitability(policy):
    # Both bounds use player 1's payoff, so player 2 minimizes it.
    upper = max(expected_value(plan, policy) for plan in pure_plans(0))
    lower = min(expected_value(policy, plan) for plan in pure_plans(1))
    return (upper - lower) / 2


if __name__ == "__main__":
    uniform = {key: (0.5, 0.5) for key in KEYS}
    ai = train(10_000)

    for card in CARDS:
        print(f"P1 opening bet with {card}: {ai[card, ''][1]:.2%}")

    print(f"P1 self-play value:      {expected_value(ai, ai):.6f}")
    print(f"Uniform exploitability:  {exploitability(uniform):.6f}")
    print(f"Trained exploitability:  {exploitability(ai):.6f}")