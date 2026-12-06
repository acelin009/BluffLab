import random
import unittest
from collections import Counter
from itertools import combinations
from agent import distribution
from holdem import Hand, best_five, rank_hand
from play_holdem import Match


def cards(names):
    return ["cdhs".index(s)*13 + "23456789TJQKA".index(r) for r, s in names.split()]


def five_card_reference(hand):
    # Independent five-card classifier for verifying seven-card comparisons.
    values = sorted([c % 13 + 2 for c in hand], reverse=True)
    counts = Counter(values)
    groups = sorted(counts, key=lambda v: (counts[v], v), reverse=True)
    pattern = tuple(counts[v] for v in groups)
    flush = len({c // 13 for c in hand}) == 1
    wheel = values == [14, 5, 4, 3, 2]
    straight = wheel or (len(counts) == 5 and values[0] - values[-1] == 4)
    if straight and flush:
        return (8, 5 if wheel else values[0])
    if pattern == (4, 1):
        return (7, *groups)
    if pattern == (3, 2):
        return (6, *groups)
    if flush:
        return (5, *values)
    if straight:
        return (4, 5 if wheel else values[0])
    return ({(3, 1, 1): 3, (2, 2, 1): 2, (2, 1, 1, 1): 1}.get(pattern, 0), *groups)


class HoldemTests(unittest.TestCase):
    def test_board_and_position(self):
        for button in (0, 1):
            h = Hand(button=button)
            self.assertEqual((h.actor, h.pot, h.observe().call), (button, 3, 1))
            h.act("call")
            self.assertEqual((h.actor, h.street, h.observe().min_to), (1-button, 0, 4))
            h.act("check")
            for expected in (3, 4, 5):
                self.assertEqual((len(h.board), h.actor), (expected, 1-button))
                h.act("check")
                h.act("check")
            self.assertTrue(h.showdown)
            self.assertEqual(sum(h.stacks), 200)
            self.assertEqual(len(set(h.board + h.hole[0] + h.hole[1])), 9)
            self.assertEqual(len(h.deck), 40)  # 4 private, 5 public, 3 burned

    def test_correct_raise_increments(self):
        h = Hand()
        for invalid in (2, 3, 101, 4.5):
            with self.assertRaises(ValueError):
                h.act("raise", invalid)
        h.act("raise", 7)
        self.assertEqual(h.observe().min_to, 12)
        h.act("raise", 16)
        self.assertEqual(h.observe().min_to, 25)
        h.act("call")
        self.assertEqual((h.street, h.pot, h.observe().min_to), (1, 32, 2))

    def test_all_in_and_refund(self):
        for seat0 in (20, 160):
            h = Hand((seat0, 200-seat0))
            h.act("raise", seat0)
            self.assertFalse(h.done)
            self.assertEqual(h.observe().max_to, 0)
            h.act("call")
            self.assertEqual((len(h.board), h.pot, sum(h.stacks)), (5, 2*min(h.start), 200))
            self.assertTrue(h.showdown)

    def test_short_all_in_raise(self):
        h = Hand((100, 8))
        h.act("raise", 7)
        self.assertEqual((h.observe().min_to, h.observe().max_to), (8, 8))
        h.act("raise", 8)
        self.assertEqual((h.observe().call, h.observe().max_to), (1, 0))
        h.act("fold")
        self.assertEqual(h.stacks, [93, 15])
        self.assertEqual(h.board, [])

    def test_fold_and_forced_all_in_blinds(self):
        h = Hand()
        h.act("fold")
        self.assertEqual((h.winners, h.stacks, h.pot), ([1], [99, 101], 2))
        for stacks in ((1, 199), (199, 1)):
            h = Hand(stacks)
            self.assertTrue(h.showdown)
            self.assertEqual((h.pot, len(h.board)), (2, 5))
        h = Hand((198, 2))
        self.assertFalse(h.done)
        self.assertEqual(h.observe().call, 1)

    def test_best_five_and_ties(self):
        samples = {"As 2s 3s 4s 5s Kd Kc": (8, 5),
                   "Ah Ad Ac Kh Kd Kc 2s": (6, 14, 13),
                   "As 9s 8s 4s 2s 7h 6c": (5, 14, 9, 8, 4, 2),
                   "Ah As Kc Kd Qs Qh 3d": (2, 14, 13, 12)}
        for hand, expected in samples.items():
            self.assertEqual(rank_hand(cards(hand)), expected)
        board = cards("Ts Js Qs Ks As")
        for hole in ("2h 7c", "Kh Kd"):
            self.assertEqual(set(best_five(cards(hole) + board)), set(board))
        h = Hand()
        h.hole = [cards("2h 7c"), cards("Kh Kd")]
        h.board, h.street = board, 3
        h.act("call")
        h.act("check")
        self.assertEqual((h.winners, h.stacks), ([0, 1], [100, 100]))

    def test_reference_evaluator(self):
        rng = random.Random(102)
        for _ in range(2000):
            dealt = rng.sample(range(52), 7)
            reference = max(map(five_card_reference, combinations(dealt, 5)))
            self.assertEqual(rank_hand(dealt), reference)

    def test_random_games_conserve_chips(self):
        rng = random.Random(57)
        for i in range(1500):
            a = rng.randint(1, 199)
            h = Hand((a, 200-a), i % 2, rng)
            for _ in range(500):
                if h.done:
                    break
                self.assertEqual(sum(h.stacks) + h.pot, 200)
                v = h.observe()
                opts = [("call" if v.call else "check", None)]
                if v.call:
                    opts.append(("fold", None))
                if v.max_to:
                    opts.append(("raise", rng.randint(v.min_to, v.max_to)))
                h.act(*rng.choice(opts))
            self.assertTrue(h.done)
            self.assertEqual(sum(h.stacks), 200)
            self.assertGreaterEqual(min(h.stacks), 0)

    def test_policy_view_and_live_response(self):
        m = Match({"hands": 0, "logits": {}})
        v = m.hand.observe()
        m.hand.hole[1] = list(reversed(m.hand.deck[:2]))
        m.hand.deck.reverse()
        self.assertEqual(v, m.hand.observe())
        self.assertEqual(distribution(v, {}), distribution(m.hand.observe(), {}))
        for key in ("ai", "review", "deck"):
            self.assertNotIn(key, m.public_state())
        m.apply({"action": "fold", "version": 0})
        with self.assertRaises(ValueError):
            m.apply({"action": "next", "version": 0})
        self.assertEqual(m.public_state()["net"], -1)
        m.apply({"action": "next", "version": 1})
        self.assertEqual(m.hand.button, 1)


if __name__ == "__main__":
    unittest.main()
