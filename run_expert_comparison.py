"""Compare PID-expert aggregation with hindsight experts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import original_pid, precompute_theta_scorecasts
from experiment_utils import trailing_mean, trailing_median, write_csv
from pid_expert import nonlinear_local_expert_grid, pid_expert_aggregation
from run_nonlinear_experiments import CONFIGS, RESULT_DIR, TimeSeriesConfig, load_scores


OUTPUT_DIR = RESULT_DIR / "expert_comparison"


def _slug(value: str) -> str:

    return value.lower().replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").replace("-", "_")


def _result_errors(result: dict[str, Any]) -> np.ndarray:

    if "aggregate_errors" in result:
        return np.asarray(result["aggregate_errors"], dtype=float)
    return np.asarray(result["errors"], dtype=float)


def winkler_score(scores: np.ndarray, q: np.ndarray, alpha: float, eval_burn_in: int) -> float:

    scores_eval = np.asarray(scores, dtype=float)[eval_burn_in:]
    q_eval = np.maximum(np.asarray(q, dtype=float)[eval_burn_in:], 0.0)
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
    eval_slice = slice(config.eval_burn_in, None)
    widths = 2.0 * np.maximum(q, 0.0)
    rolling_coverage = trailing_mean(1.0 - errors, config.rolling_window)
    display_start = min(config.eval_burn_in + config.rolling_window, q.size - 1)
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
        "winkler": winkler_score(scores, q, config.alpha, config.eval_burn_in),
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
    eval_slice = slice(config.eval_burn_in, None)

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


def plot_rolling_metrics(
    output_path: Path,
    scores: np.ndarray,
    original: dict[str, Any],
    pid_expert: dict[str, Any],
    selected: dict[str, dict[str, Any]],
    config: TimeSeriesConfig,
    index_offset: int,
) -> Path:

    expert_q = np.asarray(pid_expert["expert_q"], dtype=float)
    expert_errors = np.asarray(pid_expert["expert_errors"], dtype=float)
    methods: list[tuple[str, np.ndarray, np.ndarray, str]] = [
        ("Original PID", np.asarray(original["q"], dtype=float), _result_errors(original), "#1f77b4"),
        ("PID-expert", np.asarray(pid_expert["q"], dtype=float), _result_errors(pid_expert), "#d62728"),
    ]
    colors = ["#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#8c564b", "#7f7f7f"]
    seen_experts: set[int] = set()
    for color, (role, row) in zip(colors, selected.items()):
        idx = int(row["expert_index"])
        if idx in seen_experts:
            continue
        seen_experts.add(idx)
        label = f"{role}: E{idx}"
        methods.append((label, expert_q[:, idx], expert_errors[:, idx], color))

    T = scores.size
    display_start = min(config.eval_burn_in + config.rolling_window, T - 1)
    x = index_offset + np.arange(display_start, T)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    for label, q, errors, color in methods:
        cover = 1.0 - errors
        widths = 2.0 * np.maximum(q, 0.0)
        axes[0].plot(
            x,
            trailing_mean(cover, config.rolling_window)[display_start:],
            label=label,
            color=color,
            linewidth=1.25,
        )
        axes[1].plot(
            x,
            trailing_mean(widths, config.rolling_window)[display_start:],
            label=label,
            color=color,
            linewidth=1.25,
        )
        axes[2].plot(
            x,
            trailing_median(widths, config.rolling_window)[display_start:],
            label=label,
            color=color,
            linewidth=1.25,
        )

    axes[0].axhline(1.0 - config.alpha, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_ylabel("Rolling coverage")
    axes[1].set_ylabel("Rolling mean width")
    axes[2].set_ylabel("Rolling median width")
    axes[2].set_xlabel("Original time index")
    axes[0].set_ylim(max(0.0, 1.0 - config.alpha - 0.18), min(1.02, 1.0 - config.alpha + 0.12))
    for ax in axes:
        ax.grid(True, alpha=0.25)
    axes[0].legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_selected_weights(
    output_path: Path,
    pid_expert: dict[str, Any],
    selected: dict[str, dict[str, Any]],
    eval_burn_in: int,
    index_offset: int,
) -> Path:

    weights = np.asarray(pid_expert["weights"], dtype=float)
    x = index_offset + np.arange(eval_burn_in, weights.shape[0])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    display_names = {
        "best_feasible": "Best feasible",
        "best_evaluation_winkler": "Best interval score",
        "shortest_undercoverage": "Shortest near target",
        "worst_coverage": "Worst coverage",
        "longest": "Longest",
        "median": "Median interval score",
    }
    seen: set[int] = set()
    for role, row in selected.items():
        idx = int(row["expert_index"])
        if idx in seen:
            continue
        seen.add(idx)
        ax.plot(
            x,
            weights[eval_burn_in:, idx],
            linewidth=1.7,
            label=f"{display_names.get(role, role)}: E{idx}",
        )

    ax.set_xlabel("Original time index")
    ax.set_ylabel("Expert weight")
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9.5, ncol=2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_coverage_width_scatter(
    output_path: Path,
    expert_rows: list[dict[str, Any]],
    selected: dict[str, dict[str, Any]],
    original_row: dict[str, Any],
    pid_expert_row: dict[str, Any],
    target_coverage: float,
) -> Path:

    coverages = np.asarray([float(r["coverage"]) for r in expert_rows], dtype=float)
    widths = np.asarray([float(r["mean_width"]) for r in expert_rows], dtype=float)

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    ax.scatter(widths, coverages, s=22, color="#9ca3af", alpha=0.55, label="All experts")
    ax.axhline(target_coverage, color="black", linestyle="--", linewidth=1.0, label="target coverage")
    ax.scatter(
        [float(original_row["mean_width"])],
        [float(original_row["coverage"])],
        marker="D",
        s=90,
        color="#1f77b4",
        label="Original PID",
    )
    ax.scatter(
        [float(pid_expert_row["mean_width"])],
        [float(pid_expert_row["coverage"])],
        marker="*",
        s=170,
        color="#d62728",
        label="PID-expert",
    )

    role_colors = {
        "best_feasible": "#2ca02c",
        "best_evaluation_winkler": "#ff7f0e",
        "shortest_undercoverage": "#9467bd",
        "worst_coverage": "#17becf",
        "longest": "#8c564b",
        "median": "#7f7f7f",
    }
    labeled_indices: set[int] = set()
    for role, row in selected.items():
        idx = int(row["expert_index"])
        ax.scatter(
            [float(row["mean_width"])],
            [float(row["coverage"])],
            s=80,
            color=role_colors.get(role, "#111827"),
            edgecolor="black",
            linewidth=0.5,
            label=f"{role}: E{idx}" if idx not in labeled_indices else role,
        )
        if idx not in labeled_indices:
            ax.annotate(
                f"E{idx}",
                (float(row["mean_width"]), float(row["coverage"])),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )
            labeled_indices.add(idx)

    ax.set_xlabel("Mean width")
    ax.set_ylabel("Coverage")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_one(config: TimeSeriesConfig, scorecaster: str) -> dict[str, Any]:

    scores, _y, index_offset = load_scores(config)
    scorecasts = (
        precompute_theta_scorecasts(scores, warmup_length=config.warmup_length)
        if scorecaster == "theta"
        else None
    )
    original = original_pid(
        scores,
        alpha=config.alpha,
        eta=config.lr,
        KI=config.KI,
        Csat=config.Csat,
        window_length=config.warmup_length,
        q0=0.0,
        clip_q_min=-np.inf,
        scorecasts=scorecasts,
    )
    experts = nonlinear_local_expert_grid(config.Csat) if config.expert_grid == "nonlinear_local_343" else None
    pid_expert = pid_expert_aggregation(
        scores,
        alpha=config.alpha,
        window_length=config.rolling_window,
        warmup_length=config.warmup_length,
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
        "PID-expert aggregation",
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
        "L": config.rolling_window,
        "share": float(pid_expert["share"]),
        "xi_reference_v0": 1.0,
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
    rolling_plot = OUTPUT_DIR / f"expert_oracle_rolling_metrics_{prefix}.png"
    weights_plot = OUTPUT_DIR / f"expert_oracle_selected_weights_{prefix}.png"
    scatter_plot = OUTPUT_DIR / f"expert_oracle_coverage_width_scatter_{prefix}.png"

    write_csv(expert_rows_out, all_path)
    write_csv(selected_rows, selected_path)
    plot_rolling_metrics(rolling_plot, scores, original, pid_expert, selected, config, index_offset)
    plot_selected_weights(weights_plot, pid_expert, selected, config.eval_burn_in, index_offset)
    plot_coverage_width_scatter(
        scatter_plot,
        expert_rows,
        selected,
        original_row,
        pid_expert_row,
        target_coverage=1.0 - config.alpha,
    )

    return {
        "experiment": config.name,
        "scorecaster": scorecaster,
        "selected_csv": selected_path,
        "all_csv": all_path,
        "rolling_plot": rolling_plot,
        "weights_plot": weights_plot,
        "scatter_plot": scatter_plot,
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








