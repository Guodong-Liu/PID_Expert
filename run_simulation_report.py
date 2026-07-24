
from __future__ import annotations

import argparse
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
SIM_RESULT_DIR = CODE_DIR / "results" / "simulations"
PRESENTATION_FIG_DIR = CODE_DIR / "results" / "presentation_assets" / "figures"


def expected_outputs(include_expert_comparison: bool = True) -> list[Path]:

    paths = [
        SIM_RESULT_DIR / "nonlinear_four_method_summary.csv",
        SIM_RESULT_DIR / "gibbs_interval_summary.csv",
        PRESENTATION_FIG_DIR / "nonlinear_rolling_metrics.png",
    ]
    if include_expert_comparison:
        paths.extend([
            SIM_RESULT_DIR / "expert_comparison" / "expert_oracle_all_experts_nonlinear_theta.csv",
            SIM_RESULT_DIR / "expert_comparison" / "expert_oracle_selected_methods_nonlinear_theta.csv",
            SIM_RESULT_DIR / "expert_comparison" / "expert_weight_trajectories_nonlinear_theta.png",
        ])
    return paths


def require_outputs(include_expert_comparison: bool = True) -> None:

    missing = [path for path in expected_outputs(include_expert_comparison) if not path.exists()]
    if missing:
        print("missing expected outputs:")
        for path in missing:
            print(f"  {path}")


def recompute() -> None:

    import run_nonlinear_experiments
    import run_gibbs_experiments
    import run_expert_comparison

    run_nonlinear_experiments.main()
    run_gibbs_experiments.run_all(run_gibbs_experiments.CONFIG)
    run_expert_comparison.main()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate or verify numerical simulation CSV results and figures.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--recompute",
        dest="recompute",
        action="store_true",
        help="rerun all simulation experiments before checking outputs (default)",
    )
    mode.add_argument(
        "--from-cache",
        dest="recompute",
        action="store_false",
        help="skip recomputation and only verify existing simulation outputs",
    )
    parser.set_defaults(recompute=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    SIM_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    if args.recompute:
        recompute()
    require_outputs(include_expert_comparison=True)
    print(f"results: {SIM_RESULT_DIR}")


if __name__ == "__main__":
    main()



