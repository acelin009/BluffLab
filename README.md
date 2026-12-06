# BluffLab · Heads-up Texas Hold’em

Play heads-up no-limit Texas Hold’em against a small, locally trained self-play agent. Each player starts with 100 chips. Blinds stay at 1 and 2. The small blind has the button, acts first preflop, and acts last after the flop.

## Run the table

Use Python 3.9 or later. All dependencies are in the Python standard library. Unzip the project, open PowerShell in the folder containing this README and run:

```powershell
python play_holdem.py
```

The launcher opens a local browser tab. If it stays closed, open the address printed in the terminal. Use Ctrl+C to stop. To choose another port, run `python play_holdem.py --port 8766`. A running server hosts one local match. Refreshing the tab resumes that match, and restarting the server starts a fresh one.

## Build it in this order

1. Read **holdem.py**. Start with `Hand._deal_street` for the 3–1–1 board, `Hand.act` for betting and `rank_hand` for best-five comparisons. Follow a check-down from the small blind’s call to showdown.
2. Run `python -m unittest -v`. The suite covers blind order, short stacks, all-in calls, minimum raises, fold settlements, board-only ties and seven-card hand ranking.
3. Read **agent.py**. `Observation` contains the acting player's two cards and public information. `distribution` maps this view to action probabilities. The rival’s cards, the hidden deck and future board are unavailable to this function.
4. Read **train_holdem.py**. Train a fresh model with the command below, then restart the table to load it. The trainer initializes its parameters from scratch.
5. Read **play_holdem.py** and **table.html** to trace a human action from the interface through rule validation and the AI's response. In the browser, play a hand, then expand the decision review to inspect the learned probabilities.

## Try one hand

On hand one you have the button and post one chip. Call one more chip to match the big blind. If the AI checks, three community cards appear. After the next completed betting round the fourth card appears, followed by the fifth after another completed round. The river has its own betting round. Folding settles the hand immediately. A called all-in deals the remaining streets automatically, with each street recorded in the history.

The table accepts check, call, fold, arbitrary legal whole-chip bets and raises, and all-ins. Type the **total commitment for this street** when raising. A full raise must meet the prior full raise increment. A short all-in is allowed. Uncalled excess returns to its owner. At showdown, the best five cards out of seven determine the result, including the possibility of playing the board and splitting the pot. Chip stacks carry over, the button alternates, and a new match becomes available when a player busts. In learning mode, the decision review can also reveal a folded AI hand once play has ended.

## How the agent learns

The bundled policy was trained on 50,000 simulated Hold’em hands with seed 7. Both seats sample from one shared tabular policy. At the end of each hand, a policy-gradient update (REINFORCE) uses the change in each player's chip stack, scaled by 50, and subtracts a running average return for that abstract state. Training mixes even and unequal starting stacks.

The state groups similar decisions by street, position, coarse hand strength, draw potential, price to call, effective stack relative to the pot, and available actions. The agent chooses among fold, check/call, and approximately half-pot or pot-sized bets/raises, capped by stack sizes and legal minimums. The human can use the full legal sizing range. Unseen states receive a uniform distribution. The policy samples its learned distribution at play time. The review displays this distribution, which is different from the probability of winning the hand.

This is a small experimental model. The state discards details such as the full betting history and exact opponent range. Benchmark wins against simple opponents do not establish equilibrium play or skill against expert opponents. The Kuhn poker exploitability numbers belong to the earlier three-card project.

```powershell
python train_holdem.py --hands 50000 --seed 7
python evaluate_holdem.py --pairs 3000 --seed 91
```

The first command replaces the local model file. Use `--out my_policy.json` to keep a separate experiment. The browser and evaluator load `holdem_policy.json` by default.

## Measured results

The evaluation starts each hand with stacks of 100 chips. Each shuffled deal is played twice with the model’s seat reversed. Training uses a separate seed. A positive score in big blinds per 100 hands means the model won chips on average. Intervals use paired-deal means with a normal approximation.

| Opponent | Hands | bb/100 | Approximate 95% interval |
| --- | ---: | ---: | ---: |
| Always check or call | 6,000 | +53.5 | +18.9 to +88.1 |
| Uniform choice among the model’s legal action options | 6,000 | +182.1 | +137.9 to +226.4 |

The tests also compare 2,000 random seven-card results to a separate evaluator that enumerates all 21 five-card combinations, and check chip conservation in 1,500 randomly played hands.

## Rules references

- Texas Hold'em cards and showdown. [PokerStars rules](https://www.pokerstars.com/poker/games/texas-holdem/)
- Heads-up blinds, position and action order. [Heads-up play](https://www.pokerstars.com/poker/learn/news/strategy-to-play-heads-up-poker/)
- Minimum raises and all-in rules. [Poker Tournament Directors Association](https://www.pokertda.com/view-poker-tda-rules/)
