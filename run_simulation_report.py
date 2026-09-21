# Run the simulations.
from __future__ import annotations

import argparse
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
SIM_RESULT_DIR = CODE_DIR / "results" / "simulations"


def recompute() -> None:

    import run_nonlinear_experiments
    import run_gibbs_experiments
    import run_expert_comparison

    run_nonlinear_experiments.main()
    run_gibbs_experiments.run_all(run_gibbs_experiments.CONFIG)
    run_expert_comparison.main()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate numerical simulation CSV results and figures.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--recompute",
        dest="recompute",
        action="store_true",
        help="rerun all simulation experiments (default)",
    )
    mode.add_argument(
        "--from-cache",
        dest="recompute",
        action="store_false",
        help="skip recomputation and print the existing result directory",
    )
    parser.set_defaults(recompute=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    SIM_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    if args.recompute:
        recompute()
    print(f"results: {SIM_RESULT_DIR}")


if __name__ == "__main__":
    main()


