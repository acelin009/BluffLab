# BluffLab ♠

Play heads-up no-limit Texas Hold’em against an agent trained on **50,000 hands of self-play**. After the hand, open **AI review** to see the cards the agent held, which move it chose, and the probability it gave every alternative.

[Play locally](#play-locally) · [Inside one hand](#inside-one-hand) · [See benchmark results](#benchmark-results)

![BluffLab table after a turn fold. The human holds five of diamonds and three of spades, wins 30 chips, and can inspect the hand history alongside the board.](docs/images/turn-pot.webp)

<details>
<summary>Watch an 11-second hand from preflop to showdown</summary>

![A recorded hand of BluffLab. The board runs out queen, seven, seven, six, nine. Chips move with each bet, and the table highlights the human’s winning two pair.](docs/images/table-demo.gif)

</details>

## Play locally

With **Python 3.9+** and Git installed, run:

```bash
git clone https://github.com/acelin009/BluffLab.git
cd BluffLab
python play_holdem.py
```

The game opens in your browser. Python’s standard library runs the server, the game engine, and the model. The trained policy ships with the repository, so you can play immediately. If the browser stays closed, open the local address printed in the terminal.

Each seat starts with 100 chips and the blinds are 1 and 2. Choose a preset or enter any legal whole-chip raise. The amount is your **total bet for the current street**. Stacks carry over between hands, the dealer button alternates, and the **Motion** control lets you skip the animations.

## Inside one hand

The human opened **5♦ 3♠** to 4 chips and called the AI’s reraise to 8. On the **K♦ J♦ 10♠** flop, the AI checked, faced a 2-chip bet, and raised to **22**. Here is what the player saw before the flop and what the AI revealed afterward.

![Two views from the same hand. The human starts with five of diamonds and three of spades. Facing a two-chip flop bet, the AI assigned 23.8% to calling, 24.1% to folding, 26.6% to raising to 12, and 25.5% to raising to 22.](docs/images/hand-review.webp)

The smaller raise had the highest probability at **26.6%**. The bigger raise still happened because the agent *samples* its strategy on every decision. When the **K♣** paired the board on the turn, the AI checked and folded to another 2-chip bet. The uncalled bet came back and the human won **30 chips net**.

## What the agent learned

Both seats share a **tabular REINFORCE** policy. Each decision uses the acting player’s cards and public information. The agent groups situations by street, position, hand strength, draw potential, price to call, stack depth, and legal actions. After each hand, it adjusts the action weights using the chip return relative to a running average for that state.

The shipped model has **808 observed decision states** in a **94 KiB JSON file**. During play it converts each state’s weights to probabilities with softmax. It can fold, check or call, or choose an approximately half-pot or pot-sized bet or raise. An unseen state starts with equal probabilities across the available choices.

![Opening action probabilities for seven starting hands at a 1/2 table. With ace-king offsuit the agent raises to six 88.3% of the time. With five-three offsuit it folds 98.9% of the time.](docs/images/opening-policy.png)

Had the AI been dealt the human’s **5♦ 3♠** on the button above, it would have folded **98.9%** of the time. The chart also shows where the model loses detail. **7♠ 6♠** and **9♠ 2♠** receive the same opening strategy because both map to the *suited* category. The preflop features omit the gap between the two ranks.

## Benchmark results

Each opponent faced the saved model across **3,000 paired deals**. The evaluator played each shuffle twice with the agents’ seats reversed, giving each agent both sides of the cards. Scores are the model’s net **big blinds won per 100 hands** (bb/100).

| Opponent | Hands | Model bb/100 | Approx. 95% interval |
| --- | ---: | ---: | ---: |
| Always checks or calls | 6,000 | **+53.5** | +18.9 to +88.1 |
| Samples uniformly from the model’s legal action menu | 6,000 | **+182.1** | +137.9 to +226.4 |

The intervals use paired-deal averages for this training checkpoint. They measure sampling uncertainty against these two simple opponents. Performance against skilled players and sensitivity to the training seed are open questions.

### Reproduce the results

```bash
python -m unittest -v
python evaluate_holdem.py --pairs 3000 --seed 91
```

The nine tests cover action order, minimum raises, short all-ins, uncalled-chip refunds, and split pots. They also check chip conservation in **1,500** randomly played hands and compare **2,000** seven-card rankings with an independent evaluator that tries all 21 five-card combinations.

To train a second copy of the model from scratch:

```bash
python train_holdem.py --hands 50000 --seed 7 --out my_policy.json
```

The game and evaluator load `holdem_policy.json` by default. Training with `--out my_policy.json` writes the experiment alongside the bundled checkpoint.

## Explore the implementation

| If you want to understand… | Start here |
| --- | --- |
| How the engine settles a short all-in or a board-only tie | [holdem.py](holdem.py) · [test_holdem.py](test_holdem.py) |
| How two private cards become a distribution over moves | [agent.py](agent.py) |
| How self-play updates that distribution | [train_holdem.py](train_holdem.py) |
| How the paired-deal benchmark works | [evaluate_holdem.py](evaluate_holdem.py) |
| How a click becomes a bet, a card reveal, or a post-hand review | [play_holdem.py](play_holdem.py) · [table.html](table.html) |
