import csv
from time import perf_counter

import pyspiel
from open_spiel.python.algorithms import cfr, exploitability


def main():
    game = pyspiel.load_game("leduc_poker", {"players": 2})
    checkpoints = {1, 5, 10, 25, 50, 100}
    algorithms = {"CFR": cfr.CFRSolver, "CFR+": cfr.CFRPlusSolver}

    with open("leduc_results.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["algorithm", "iterations", "training_seconds", "exploitability"])

        for name, solver_type in algorithms.items():
            solver = solver_type(game)
            training_seconds = 0.0

            for iteration in range(1, max(checkpoints) + 1):
                start = perf_counter()
                solver.evaluate_and_update_policy()
                training_seconds += perf_counter() - start

                if iteration in checkpoints:
                    score = exploitability.exploitability(game, solver.average_policy())
                    writer.writerow([name, iteration, training_seconds, score])
                    print(
                        f"{name:4} | {iteration:3} iterations | "
                        f"{training_seconds:7.2f}s training | exploitability {score:.6f}"
                    )


if __name__ == "__main__":
    main()