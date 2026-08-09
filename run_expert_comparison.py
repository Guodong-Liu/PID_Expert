"""Compare PID-expert aggregation with hindsight experts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import original_pid, precompute_theta_scorecasts
from experiment_utils import trailing_mean, write_csv
from pid_expert import nonlinear_local_expert_grid, pid_expert_aggregation
from run_nonlinear_experiments import CONFIGS, RESULT_DIR, TimeSeriesConfig, load_scores


OUTPUT_DIR = RESULT_DIR / "expert_comparison"


def _slug(value: str) -> str:

    return value.lower().replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").replace("-", "_")


def _result_errors(result: dict[str, Any]) -> np.ndarray:

    if "aggregate_errors" in result:
        return np.asarray(result["aggregate_errors"], dtype=float)
    return np.asarray(result["errors"], dtype=float)


def winkler_score(
    scores: np.ndarray,
    q: np.ndarray,
    alpha: float,
    evaluation_burn_in: int,
) -> float:

    scores_eval = np.asarray(scores, dtype=float)[evaluation_burn_in:]
    q_eval = np.maximum(np.asarray(q, dtype=float)[evaluation_burn_in:], 0.0)
    lengths = 2.0 * q_eval
    excess = np.maximum(scores_eval - q_eval, 0.0)
    return float(np.mean(lengths + (2.0 / alpha) * excess))


def metric_row(
    method: str,
    q: np.ndarray,
    errors: np.ndarray,
    scores: np.ndarray,
    config: TimeSeriesConfig,
    role: str = "",
    expert_index: int | None = None,
    expert: Any | None = None,
    note: str = "",
) -> dict[str, Any]:

    q = np.asarray(q, dtype=float)
    errors = np.asarray(errors, dtype=float)
    eval_slice = slice(config.evaluation_burn_in, None)
    widths = 2.0 * np.maximum(q, 0.0)
    rolling_coverage = trailing_mean(1.0 - errors, config.evaluation_window)
    display_start = min(
        config.evaluation_burn_in + config.evaluation_window,
        q.size - 1,
    )
    return {
        "role": role,
        "method": method,
        "expert_index": "" if expert_index is None else int(expert_index),
        "eta": "" if expert is None else expert.eta,
        "KI": "" if expert is None else expert.KI,
        "Csat": "" if expert is None else expert.Csat,
        "coverage": float(1.0 - np.mean(errors[eval_slice])),
        "mean_width": float(np.mean(widths[eval_slice])),
        "median_width": float(np.median(widths[eval_slice])),
        "min_rolling_coverage": float(np.min(rolling_coverage[display_start:])),
        "max_rolling_coverage": float(np.max(rolling_coverage[display_start:])),
        "winkler": winkler_score(
            scores,
            q,
            config.alpha,
            config.evaluation_burn_in,
        ),
        "selection_note": note,
    }


def all_expert_metrics(
    result: dict[str, Any],
    scores: np.ndarray,
    config: TimeSeriesConfig,
) -> list[dict[str, Any]]:

    expert_q = np.asarray(result["expert_q"], dtype=float)
    expert_errors = np.asarray(result["expert_errors"], dtype=float)
    weights = np.asarray(result["weights"], dtype=float)
    experts = list(result["experts"])
    rows: list[dict[str, Any]] = []
    eval_slice = slice(config.evaluation_burn_in, None)

    for idx, expert in enumerate(experts):
        row = metric_row(
            method=f"Expert {idx}",
            q=expert_q[:, idx],
            errors=expert_errors[:, idx],
            scores=scores,
            config=config,
            expert_index=idx,
            expert=expert,
        )
        row.update(
            {
                "mean_weight": float(np.mean(weights[eval_slice, idx])),
                "max_weight": float(np.max(weights[eval_slice, idx])),
                "final_weight": float(weights[-1, idx]),
                "selected_role": "",
            }
        )
        rows.append(row)
    return rows


def select_oracle_experts(expert_rows: list[dict[str, Any]], target_coverage: float) -> dict[str, dict[str, Any]]:

    def with_note(row: dict[str, Any], note: str) -> dict[str, Any]:
        copied = dict(row)
        copied["selection_note"] = note
        return copied

    selected: dict[str, dict[str, Any]] = {}

    feasible = [r for r in expert_rows if float(r["coverage"]) >= target_coverage]
    if feasible:
        selected["best_feasible"] = with_note(
            min(feasible, key=lambda r: (float(r["mean_width"]), float(r["winkler"]))),
            "coverage >= 0.9 with shortest mean width",
        )
    else:
        selected["best_feasible"] = with_note(
            max(expert_rows, key=lambda r: (float(r["coverage"]), -float(r["mean_width"]))),
            "fallback: highest coverage with shorter width",
        )

    selected["best_evaluation_winkler"] = with_note(
        min(expert_rows, key=lambda r: float(r["winkler"])),
        "lowest evaluation interval score",
    )

    near_under = [r for r in expert_rows if target_coverage - 0.005 <= float(r["coverage"]) < target_coverage]
    if near_under:
        selected["shortest_undercoverage"] = with_note(
            min(near_under, key=lambda r: float(r["mean_width"])),
            "coverage in [0.895, 0.9) with shortest mean width",
        )
    else:
        under = [r for r in expert_rows if float(r["coverage"]) < target_coverage]
        selected["shortest_undercoverage"] = with_note(
            min(under, key=lambda r: (target_coverage - float(r["coverage"]), float(r["mean_width"])))
            if under
            else selected["best_feasible"],
            "fallback when no near-undercoverage expert exists",
        )

    selected["worst_coverage"] = with_note(
        min(expert_rows, key=lambda r: float(r["coverage"])),
        "lowest coverage",
    )
    selected["longest"] = with_note(
        max(expert_rows, key=lambda r: float(r["mean_width"])),
        "largest mean width",
    )
    ranked = sorted(expert_rows, key=lambda r: float(r["winkler"]))
    selected["median"] = with_note(
        ranked[len(ranked) // 2],
        "median rank by evaluation interval score",
    )

    role_map: dict[int, list[str]] = {}
    for role, row in selected.items():
        role_map.setdefault(int(row["expert_index"]), []).append(role)
    for row in expert_rows:
        roles = role_map.get(int(row["expert_index"]), [])
        if roles:
            row["selected_role"] = ";".join(roles)
    return selected


def plot_expert_weight_trajectories(
    output_path: Path,
    pid_expert: dict[str, Any],
    expert_indices: tuple[int, ...],
    display_start: int,
    index_offset: int,
    smooth_window: int = 15,
) -> Path:

    weights = np.asarray(pid_expert["weights"], dtype=float)
    experts = list(pid_expert["experts"])
    x = index_offset + np.arange(display_start, weights.shape[0])
    colors = plt.get_cmap("tab10")(np.linspace(0.0, 0.9, len(expert_indices)))

    rc = {
        "font.size": 15,
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 11,
        "lines.linewidth": 2.8,
        "figure.dpi": 140,
        "savefig.dpi": 300,
    }
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(13.5, 5.6))
        max_smoothed_weight = 0.0
        for color, idx in zip(colors, expert_indices):
            raw = weights[display_start:, idx]
            smoothed = trailing_mean(raw, smooth_window)
            max_smoothed_weight = max(max_smoothed_weight, float(np.nanmax(smoothed)))
            expert = experts[idx]
            label = (
                f"E{idx}: "
                f"$\\eta={expert.eta:g}$, "
                f"$K_I={expert.KI:g}$, "
                f"$C_{{sat}}={expert.Csat:.3g}$"
            )
            ax.plot(x, smoothed, color=color, label=label)

        ax.set_xlabel("Original time index")
        ax.set_ylabel("Expert weight")
        ax.grid(True, alpha=0.22)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(0.0, max(0.01, 1.45 * max_smoothed_weight))
        ax.legend(
            loc="upper right",
            ncol=2,
            frameon=True,
            framealpha=1.0,
            facecolor="white",
            edgecolor="#cccccc",
        )
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
    return output_path


def run_one(config: TimeSeriesConfig, scorecaster: str) -> dict[str, Any]:

    scores, _y, index_offset = load_scores(config)
    scorecasts = (
        precompute_theta_scorecasts(
            scores,
            scorecaster_warmup_length=config.scorecaster_warmup_length,
        )
        if scorecaster == "theta"
        else None
    )
    original = original_pid(
        scores,
        alpha=config.alpha,
        eta=config.lr,
        KI=config.KI,
        Csat=config.Csat,
        proportional_window=config.proportional_window,
        q0=0.0,
        clip_q_min=-np.inf,
        scorecasts=scorecasts,
    )
    experts = nonlinear_local_expert_grid(config.Csat) if config.expert_grid == "nonlinear_local_343" else None
    pid_expert = pid_expert_aggregation(
        scores,
        alpha=config.alpha,
        aggregation_horizon=config.aggregation_horizon,
        proportional_window=config.proportional_window,
        bq_warmup_length=config.bq_warmup_length,
        q0=0.0,
        clip_q_min=0.0,
        scorecasts=scorecasts,
        experts=experts,
    )

    expert_rows = all_expert_metrics(pid_expert, scores, config)
    selected = select_oracle_experts(expert_rows, target_coverage=1.0 - config.alpha)

    original_row = metric_row(
        "Original PID",
        np.asarray(original["q"], dtype=float),
        _result_errors(original),
        scores,
        config,
        role="original_pid",
    )
    pid_expert_row = metric_row(
        "PID-Expert aggregation",
        np.asarray(pid_expert["q"], dtype=float),
        _result_errors(pid_expert),
        scores,
        config,
        role="pid_expert_aggregation",
    )

    common_meta = {
        "experiment": config.name,
        "scorecaster": scorecaster,
        "parameter_rule": "binary_reference",
        "M": len(pid_expert["experts"]),
        "L": config.aggregation_horizon,
        "L_P": config.proportional_window,
        "Bq_warmup_length": config.bq_warmup_length,
        "share": float(pid_expert["share"]),
        "xi_reference_v0": float(pid_expert["reference_second_moment"]),
        "xi_reference_value": float(pid_expert["xi"]),
        "loss_type": "binary",
        "aggregation": "mean",
        "expert_grid": config.expert_grid,
    }
    expert_rows_out = [dict(row, **common_meta) for row in expert_rows]
    selected_rows = [dict(original_row, **common_meta), dict(pid_expert_row, **common_meta)]
    for role, row in selected.items():
        selected_rows.append(dict(row, role=role, method=f"Expert {int(row['expert_index'])}", **common_meta))

    prefix = f"{_slug(config.name)}_{scorecaster}"
    all_path = OUTPUT_DIR / f"expert_oracle_all_experts_{prefix}.csv"
    selected_path = OUTPUT_DIR / f"expert_oracle_selected_methods_{prefix}.csv"
    weight_trajectories_plot = OUTPUT_DIR / f"expert_weight_trajectories_{prefix}.png"

    write_csv(expert_rows_out, all_path)
    write_csv(selected_rows, selected_path)
    plot_expert_weight_trajectories(
        weight_trajectories_plot,
        pid_expert,
        (27, 23, 13, 136, 128),
        config.evaluation_burn_in + config.evaluation_window,
        index_offset,
    )

    return {
        "experiment": config.name,
        "scorecaster": scorecaster,
        "selected_csv": selected_path,
        "all_csv": all_path,
        "weight_trajectories_plot": weight_trajectories_plot,
        "selected_rows": selected_rows,
    }


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config_by_name = {config.name: config for config in CONFIGS}
    jobs = [
        (config_by_name["Nonlinear"], "theta"),
    ]
    infos = []
    for config, scorecaster in jobs:
        print(f"running {config.name}, scorecaster={scorecaster}")
        info = run_one(config, scorecaster)
        infos.append(info)
        pid_row = next(row for row in info["selected_rows"] if row["role"] == "pid_expert_aggregation")
        print(
            f"  PID-expert coverage={float(pid_row['coverage']):.4f}, "
            f"mean_width={float(pid_row['mean_width']):.4f}"
        )

    print(f"outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()








