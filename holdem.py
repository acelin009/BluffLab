"""Two-seat no-limit Texas Hold'em. Chip amounts are whole numbers."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from random import Random

SMALL, BIG = 1, 2
STREETS = ("Preflop", "Flop", "Turn", "River")
CATEGORIES = ("High card", "One pair", "Two pair", "Three of a kind", "Straight",
              "Flush", "Full house", "Four of a kind", "Straight flush")


def card_text(card):
    return "23456789TJQKA"[card % 13] + "♣♦♥♠"[card // 13]


def straight_high(ranks):
    values = set(ranks)
    if 14 in values:
        values.add(1)
    run = 0
    for high in range(14, 0, -1):
        run = run + 1 if high in values else 0
        if run == 5:
            return high + 4
    return 0


def rank_hand(cards):
    """Comparable score for the best five out of five to seven cards."""
    ranks = [c % 13 + 2 for c in cards]
    suits = [c // 13 for c in cards]
    flush = []
    for suit, count in Counter(suits).items():
        if count >= 5:
            flush = sorted((r for r, s in zip(ranks, suits) if s == suit), reverse=True)
            high = straight_high(flush)
            if high:
                return (8, high)
            break
    groups = sorted(((n, r) for r, n in Counter(ranks).items()), reverse=True)
    n, top = groups[0]
    if n == 4:
        return (7, top, max(r for r in ranks if r != top))
    if n == 3 and groups[1][0] >= 2:
        return (6, top, groups[1][1])
    if flush:
        return (5, *flush[:5])
    high = straight_high(ranks)
    if high:
        return (4, high)
    others = sorted((r for r in ranks if r != top), reverse=True)
    if n == 3:
        return (3, top, *others[:2])
    if n == 2 and groups[1][0] == 2:
        low = groups[1][1]
        return (2, top, low, max(r for r in others if r != low))
    if n == 2:
        return (1, top, *others[:3])
    return (0, *sorted(ranks, reverse=True)[:5])


def best_five(cards):
    return max(combinations(cards, 5), key=rank_hand)


@dataclass(frozen=True)
class Observation:
    """Everything the acting player may use in a decision."""
    hole: tuple
    board: tuple
    street: int
    button: bool
    pot: int
    stack: int
    opponent_stack: int
    own_bet: int
    high_bet: int
    call: int
    min_to: int
    max_to: int


class Hand:
    def __init__(self, stacks=(100, 100), button=0, rng=None):
        if len(stacks) != 2 or any(type(s) is not int or s <= 0 for s in stacks):
            raise ValueError("Both players need positive whole-chip stacks.")
        if button not in (0, 1):
            raise ValueError("Invalid button seat.")
        self.start = tuple(stacks)
        self.stacks = list(stacks)
        self.button = button
        self.deck = list(range(52))
        (rng or Random()).shuffle(self.deck)
        self.hole = [[], []]
        for _ in range(2):
            for seat in (1 - button, button):
                self.hole[seat].append(self.deck.pop())
        self.board, self.events = [], []
        self.street = 0
        self.bets, self.spent = [0, 0], [0, 0]
        self.last_raise = BIG
        self.pending = {0, 1}
        self.actor = button
        self.done = self.showdown = False
        self.winners = []
        self.settled_pot = 0
        for seat, blind in ((button, SMALL), (1 - button, BIG)):
            amount = min(blind, self.stacks[seat])
            self._put(seat, amount)
            self.log(seat, f"posts {amount}")
        self._advance(button)

    @property
    def pot(self):
        return self.settled_pot if self.done else sum(self.spent)

    def log(self, seat, text):
        self.events.append((STREETS[self.street], seat, text))

    def _put(self, seat, amount):
        self.stacks[seat] -= amount
        self.bets[seat] += amount
        self.spent[seat] += amount

    def observe(self):
        if self.done:
            raise ValueError("This hand is over.")
        p = self.actor
        high = max(self.bets)
        cap = self.bets[p] + self.stacks[p]
        # Only a player facing an opponent with chips can increase the wager.
        can_raise = self.stacks[1-p] > 0 and cap > high
        return Observation(
            tuple(self.hole[p]), tuple(self.board), self.street, p == self.button,
            self.pot, self.stacks[p], self.stacks[1-p], self.bets[p], high,
            min(self.stacks[p], high - self.bets[p]),
            min(cap, high + self.last_raise) if can_raise else 0,
            cap if can_raise else 0)

    def act(self, action, target=None):
        v = self.observe()
        p, other = self.actor, 1 - self.actor
        if action == "fold" and v.call:
            self.log(p, "folds")
            self._finish([other])
            return
        if action == "check" and v.call == 0:
            self.log(p, "checks")
        elif action == "call" and v.call:
            self._put(p, v.call)
            self.log(p, f"calls {v.call}" + (" · all-in" if not self.stacks[p] else ""))
        elif action == "raise" and v.max_to and type(target) is int and v.min_to <= target <= v.max_to:
            self._put(p, target - self.bets[p])
            self.last_raise = max(self.last_raise, target - v.high_bet)
            label = "raises to" if v.high_bet else "bets"
            self.log(p, f"{label} {target}" + (" · all-in" if not self.stacks[p] else ""))
            self.pending = {other}
        else:
            raise ValueError("Illegal action or bet size.")
        self.pending.discard(p)
        self._advance(other)

    def _advance(self, next_player):
        if 0 in self.stacks:
            # A live player facing an outstanding wager must still call or fold.
            live = next((p for p in (0, 1) if self.stacks[p] > 0), None)
            if live is not None and self.bets[live] < self.bets[1-live]:
                self.actor = live
                return
            while self.street < 3:
                self._deal_street()
            self._show()
        elif self.pending:
            self.actor = next_player
        elif self.street == 3:
            self._show()
        else:
            self._deal_street()
            self.bets = [0, 0]
            self.last_raise = BIG
            self.pending = {0, 1}
            self.actor = 1 - self.button

    def _deal_street(self):
        self.street += 1
        self.deck.pop()  # Burn before the flop, turn and river.
        new = [self.deck.pop() for _ in range(3 if self.street == 1 else 1)]
        self.board.extend(new)
        self.log(None, " ".join(map(card_text, new)))

    def _show(self):
        self.showdown = True
        ranks = [rank_hand(cards + self.board) for cards in self.hole]
        self._finish([p for p in (0, 1) if ranks[p] == max(ranks)])

    def _finish(self, winners):
        matched = min(self.spent)
        self.settled_pot = 2 * matched
        for p in (0, 1):
            refund = self.spent[p] - matched
            if refund:
                self.stacks[p] += refund
                self.log(p, f"gets {refund} uncalled chips back")
        for p in winners:
            self.stacks[p] += self.settled_pot // len(winners)
        self.winners, self.done, self.actor = winners, True, None
