from random import choices, sample
from kuhn import ACTIONS, CARDS, payoff, train

NAMES = {"x": "check", "b": "bet", "f": "fold", "c": "call"}


def play_hand(ai, human):
    cards = sample(CARDS, 2)
    history = ""
    print(f"\nYou are player {human + 1}. Your card is {cards[human]}.")

    while history in ACTIONS:
        seat = len(history) % 2
        legal = ACTIONS[history]

        if seat == human:
            prompt = " / ".join(f"{a}={NAMES[a]}" for a in legal)
            action = input(f"{prompt}: ").strip().lower()
            if action not in tuple(legal):
                print("Enter one of the letters shown.")
                continue
        else:
            probs = ai[cards[seat], history]
            action = choices(legal, weights=probs, k=1)[0]
            print(f"AI plays {NAMES[action]}.")

        history += action

    result = payoff(cards, history) * (1 if human == 0 else -1)
    print(f"AI held {cards[1 - human]}. Your net chips: {result:+d}")


if __name__ == "__main__":
    ai = train()
    human = 0

    while True:
        play_hand(ai, human)
        if input("Play again? [y/N] ").strip().lower() != "y":
            break
        human = 1 - human