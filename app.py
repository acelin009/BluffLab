import random
import streamlit as st
from kuhn import ACTIONS, CARDS, payoff, train

LABEL = {"x": "Check", "b": "Bet", "f": "Fold", "c": "Call"}


@st.cache_data
def load_policy():
    return train(10_000)


def deal(number):
    return {
        "number": number,
        "human": (number - 1) % 2,  # Alternate who acts first
        "cards": random.sample(CARDS, 2),
        "history": "",
        "review": [],
    }


def ai_turn(hand, policy):
    history = hand["history"]
    seat = len(history) % 2

    if history not in ACTIONS or seat == hand["human"]:
        return

    card = hand["cards"][seat]
    legal = ACTIONS[history]
    probs = policy[card, history]
    action = random.choices(legal, weights=probs, k=1)[0]

    mix = " / ".join(f"{LABEL[a]} {p:.2%}" for a, p in zip(legal, probs))
    hand["review"].append(f"{mix} → chose **{LABEL[action]}**")

    if card == "J" and action == "b":
        hand["review"].append(
            "That was a bluff. With a Jack, the AI could win only by making you fold."
        )

    hand["history"] += action


def main():
    st.set_page_config(page_title="BluffLab", page_icon="🃏")
    st.title("BluffLab 🃏")
    st.caption("Can you spot a bluff from an AI trained through self-play?")

    with st.expander("How to play"):
        st.write(
            "Each player starts by putting in one chip. K beats Q, and Q beats J. "
            "Check to pass or bet one chip. Facing a bet, call to match it or "
            "fold to give up the pot."
        )

    if "hand" not in st.session_state:
        st.session_state.hand = deal(1)

    hand = st.session_state.hand
    ai_turn(hand, load_policy())
    human = hand["human"]
    history = hand["history"]

    st.caption(f"Hand {hand['number']} · You are player {human + 1}")
    st.metric("Your card", hand["cards"][human])

    moves = [
        f"{'You' if i % 2 == human else 'AI'}: {LABEL[a]}"
        for i, a in enumerate(history)
    ]
    st.write(" → ".join(moves) or "You act first.")

    if history in ACTIONS:
        for col, action in zip(st.columns(2), ACTIONS[history]):
            key = f"{hand['number']}-{history}-{action}"
            if col.button(LABEL[action], key=key):
                hand["history"] += action
                st.rerun()
        return

    # The hand is over. Reveal the AI's card and its decision probabilities.
    net = payoff(hand["cards"], history) * (1 if human == 0 else -1)
    st.subheader(f"Your result: {net:+d} chips")
    st.write(f"The AI held **{hand['cards'][1 - human]}**.")
    st.markdown("**How the AI played this hand**")
    for decision in hand["review"]:
        st.markdown(decision)

    if st.button("Next hand"):
        st.session_state.hand = deal(hand["number"] + 1)
        st.rerun()


if __name__ == "__main__":
    main()