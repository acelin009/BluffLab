from evaluate import exploitability
from kuhn import train


def make_greedy(policy):
    """Always take the most probable action. Break ties with the first action."""
    greedy = {}
    for state, (p_first, p_second) in policy.items():
        greedy[state] = (1.0, 0.0) if p_first >= p_second else (0.0, 1.0)
    return greedy


if __name__ == "__main__":
    print(f"{'Iterations':>10} {'Learned mix':>14} {'Greedy':>14}")

    for iterations in (10, 100, 1_000, 10_000):
        policy = train(iterations)
        mixed_score = exploitability(policy)
        greedy_score = exploitability(make_greedy(policy))
        print(f"{iterations:>10,} {mixed_score:>14.6f} {greedy_score:>14.6f}")  