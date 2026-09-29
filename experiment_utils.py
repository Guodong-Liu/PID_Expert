"""Shared utilities for DGPs, rolling metrics, and CSV output."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from baselines import agaci, dtaci, dtaci_reference_params, pid_csat, original_pid
from pid_expert import PIDExpert, pid_expert_aggregation, pid_expert_aggregation_variants


SCENARIOS = ("stationary", "smooth", "jump")


def trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Compute a trailing rolling mean."""

    values = np.asarray(values, dtype=float)
    out = np.empty(values.size, dtype=float)
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    for t in range(values.size):
        start = max(0, t - window + 1)
        out[t] = (cumsum[t + 1] - cumsum[start]) / (t - start + 1)
    return out


def trailing_median(values: np.ndarray, window: int) -> np.ndarray:
    """Compute a trailing rolling median."""

    values = np.asarray(values, dtype=float)
    out = np.empty(values.size, dtype=float)
    for t in range(values.size):
        start = max(0, t - window + 1)
        out[t] = float(np.median(values[start : t + 1]))
    return out


def write_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write a list of dictionaries to CSV."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return output_path

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def generate_two_regime(
    T: int,
    gaps: int,
    sigma1: float,
    sigma2: float,
    rng: np.random.Generator,
    start_state: int = 1,
) -> np.ndarray:
    """Generate the two-regime mean process from the DtACI code."""

    mu_t = 0.0
    prev_jump = 0.0
    current_state = start_state
    mus = np.zeros(T, dtype=float)

    for t_one_based in range(1, T + 1):
        idx = t_one_based - 1
        mus[idx] = mu_t

        if t_one_based % 5 == 0:
            if current_state == 1:
                err = rng.normal(0.0, sigma1)
                mu_t = mu_t + 0.5 * prev_jump + 0.5 * err
            else:
                err = rng.normal(0.0, sigma2)
                mu_t = mu_t + err
            prev_jump = mu_t - mus[idx]

        if t_one_based % gaps == 0:
            current_state = 1 - current_state

    return mus


def _jump_sign(x: float) -> int:
    """Sign rule used in the DtACI notebooks."""

    return 1 if x > 0 else -1


def generate_jump_sequence(
    T: int,
    *,
    big_gap: int = 2000,
    small_gap: int = 500,
    g1: float = 0.15,
    g2: float = 3.0,
    start_state: int = 0,
) -> np.ndarray:
    """Generate the jump mean process from the DtACI code."""

    mu_t = (1 - start_state) * g1 / 2.0 + start_state * g2 / 2.0
    mu_t = -mu_t
    current_state = start_state
    mus = np.zeros(T, dtype=float)

    for t_one_based in range(1, T + 1):
        idx = t_one_based - 1
        mus[idx] = mu_t

        if t_one_based % small_gap == 0:
            mu_t = -mu_t

        if t_one_based % big_gap == 0:
            current_state = 1 - current_state
            mu_t = ((1 - current_state) * g1 / 2.0 + current_state * g2 / 2.0) * (
                -_jump_sign(mu_t)
            )

    return mus


def generate_mu(scenario: str, T: int, rng: np.random.Generator) -> np.ndarray:
    """Generate the three Gibbs/DtACI Section 4.1 mean paths."""

    if scenario == "stationary":
        return generate_two_regime(T=T, gaps=T, sigma1=0.0, sigma2=0.0, rng=rng)
    if scenario == "smooth":
        return generate_two_regime(
            T=T,
            gaps=T,
            sigma1=float(np.sqrt(0.006)),
            sigma2=float(np.sqrt(0.006)),
            rng=rng,
        )
    if scenario == "jump":
        return generate_jump_sequence(T=T)
    return np.zeros(T, dtype=float)


def summarize_by_group(rows: list[dict[str, Any]], metrics: list[str]) -> list[dict[str, Any]]:
    """Summarize trial-level metrics by scenario and method."""

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["scenario"]), str(row["method"])), []).append(row)

    summary: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        methods = [method for method in METHOD_ORDER if (scenario, method) in groups]
        for method in methods:
            items = groups[(scenario, method)]
            out: dict[str, Any] = {"scenario": scenario, "method": method, "n_trials": len(items)}
            for metric in metrics:
                values = np.asarray([float(item[metric]) for item in items], dtype=float)
                out[f"{metric}_mean"] = float(np.mean(values))
                out[f"{metric}_sd"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            summary.append(out)
    return summary

# ---------------------------------------------------------------------------
# KI-rule calibration helpers for real-data experiments
# ---------------------------------------------------------------------------
METHOD_ORDER = (
    "DtACI",
    "AgACI",
    "Original PID",
    "PID-Expert Selection",
    "PID-Expert Average",
    "PID-expert",
)

METHOD_LABELS = {
    "Original PID": "Conformal PID",
    "DtACI": "DtACI",
    "AgACI": "AgACI",
    "PID-expert": "PID-Expert Aggregation",
    "PID-Expert Average": "PID-Expert Average",
    "PID-Expert Selection": "PID-Expert Selection",
}

METHOD_COLORS = {
    "Original PID": "#111111",
    "PID-expert": "#d62728",
    "DtACI": "#6b7075",
    "AgACI": "#9a9a9a",
    "PID-Expert Average": "#ff7f0e",
    "PID-Expert Selection": "#2ca02c",
}

METHOD_LINESTYLES = {
    "Original PID": "-",
    "PID-expert": "-",
    "DtACI": ":",
    "AgACI": "--",
    "PID-Expert Average": "-",
    "PID-Expert Selection": "-",
}

ETA_GRID_EXPANDED = (0.02, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25)
KI_MULTIPLIERS_EXPANDED = (0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0)
CSAT_MULTIPLIERS_EXPANDED = (0.25, 0.35, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)


def finite_positive(value: float, fallback: float = 1.0) -> float:
    """Return a finite positive scale, falling back when needed."""

    value = float(value)
    if np.isfinite(value) and value > 0.0:
        return value
    return float(fallback)


def warmup_scores(scores: np.ndarray, reference_history_length: int) -> np.ndarray:
    """Return the warm-up score segment used to estimate K_I."""

    scores_arr = np.asarray(scores, dtype=float)
    warmup = min(max(int(reference_history_length), 1), scores_arr.size)
    return scores_arr[:warmup]


def infer_ki_bound(scores: np.ndarray, reference_history_length: int) -> float:
    """Estimate K_I by the PID-paper-inspired warm-up score bound."""

    warm = warmup_scores(scores, reference_history_length)
    return finite_positive(float(np.max(np.abs(warm))), fallback=1.0)


def ki_rule_expert_grid(ki_bound: float, csat_star: float) -> list[PIDExpert]:
    """Build the expanded 9 x 9 x 9 PID-expert grid used in the empirical experiments."""

    ki = finite_positive(ki_bound, fallback=1.0)
    csat = finite_positive(csat_star, fallback=1.0)
    return [
        PIDExpert(
            eta=float(eta),
            KI=float(ki * ki_mult),
            Csat=float(csat * csat_mult),
        )
        for eta in ETA_GRID_EXPANDED
        for ki_mult in KI_MULTIPLIERS_EXPANDED
        for csat_mult in CSAT_MULTIPLIERS_EXPANDED
    ]


def rolling_empirical_betas(
    scores: np.ndarray,
    adaptive_calibration_window: int,
) -> np.ndarray:
    """Convert scores to rolling empirical tail probabilities for DtACI/AgACI."""

    scores = np.asarray(scores, dtype=float)
    beta = np.ones(scores.size, dtype=float)
    for t in range(scores.size):
        start = max(0, t - int(adaptive_calibration_window))
        history = scores[start:t]
        beta[t] = (1.0 + float(np.sum(history >= scores[t]))) / (history.size + 1.0)
    return np.clip(beta, 1e-12, 1.0)


def empirical_quantile(values: np.ndarray, prob: float) -> float:
    """Compute a conservative empirical quantile."""

    values = np.asarray(values, dtype=float)
    prob = float(np.clip(prob, 0.0, 1.0))
    return float(np.quantile(values, prob, method="higher"))
def alpha_to_rolling_thresholds(
    scores: np.ndarray,
    alphas: np.ndarray,
    adaptive_calibration_window: int,
) -> np.ndarray:
    """Map DtACI/AgACI alpha_t outputs back to score thresholds q_t."""

    scores = np.asarray(scores, dtype=float)
    alphas = np.asarray(alphas, dtype=float)

    q = np.zeros(scores.size, dtype=float)
    for t in range(scores.size):
        start = max(0, t - int(adaptive_calibration_window))
        history = scores[start:t]
        if history.size == 0:
            q[t] = 0.0
        else:
            alpha_t = float(np.clip(alphas[t], 1e-10, 1.0 - 1e-10))
            q[t] = empirical_quantile(history, 1.0 - alpha_t)
    return q


def run_dtaci_like_method(
    method_name: str,
    scores: np.ndarray,
    *,
    alpha: float,
    adaptive_calibration_window: int,
) -> dict[str, Any]:
    """Run DtACI or AgACI on the rolling empirical beta scale."""

    beta = rolling_empirical_betas(scores, adaptive_calibration_window)
    extra: dict[str, float] = {}
    if method_name == "DtACI":
        eta, sigma, v_pin = dtaci_reference_params(
            alpha,
            adaptive_calibration_window,
        )
        result = dtaci(beta, alpha=alpha, eta=eta, sigma=sigma)
        extra = {"dtaci_eta": eta, "dtaci_sigma": sigma, "dtaci_V_pin": v_pin}
    elif method_name == "AgACI":
        result = agaci(beta, alpha=alpha)

    q = alpha_to_rolling_thresholds(
        scores,
        np.asarray(result["alpha"], dtype=float),
        adaptive_calibration_window,
    )
    weights = np.asarray(result["weights"], dtype=float)
    return {
        "method": method_name,
        "q": q,
        "errors": (np.asarray(scores, dtype=float) > q).astype(float),
        "alpha": np.asarray(result["alpha"], dtype=float),
        "weights": weights,
        "beta": beta,
        **extra,
    }


def slim_pid_expert_result(result: dict[str, Any]) -> dict[str, Any]:
    """Keep only result-level PID-expert outputs to reduce memory use."""

    return {
        "method": result.get("method", "PID-Expert Aggregation"),
        "q": np.asarray(result["q"], dtype=float),
        "aggregate_errors": np.asarray(result["aggregate_errors"], dtype=float),
        "lambda": np.asarray(result["lambda"], dtype=float),
        "lambda_terminal": result.get("lambda_terminal"),
        "share": result.get("share"),
        "xi": result.get("xi"),
        "Bq": result.get("Bq"),
        "nu": result.get("nu"),
        "aggregation_horizon": result.get("aggregation_horizon"),
        "proportional_window": result.get("proportional_window"),
        "bq_warmup_length": result.get("bq_warmup_length"),
    }


def run_empirical_calibration_methods(
    scores: np.ndarray,
    *,
    alpha: float,
    proportional_window: int,
    aggregation_horizon: int,
    bq_warmup_length: int,
    adaptive_calibration_window: int,
    q0: float = 0.0,
    clip_q_min: float = 0.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run the six interval methods on one empirical score series."""

    scores_arr = np.asarray(scores, dtype=float)

    ki_bound = infer_ki_bound(scores_arr, bq_warmup_length)
    csat_star = pid_csat(scores_arr.size)
    experts = ki_rule_expert_grid(ki_bound, csat_star)

    original = original_pid(
        scores_arr,
        alpha=alpha,
        eta=0.1,
        KI=ki_bound,
        Csat=csat_star,
        proportional_window=proportional_window,
        q0=q0,
        clip_q_min=clip_q_min,
    )
    expert = pid_expert_aggregation(
        scores_arr,
        alpha=alpha,
        aggregation_horizon=aggregation_horizon,
        proportional_window=proportional_window,
        bq_warmup_length=bq_warmup_length,
        q0=q0,
        clip_q_min=clip_q_min,
        experts=experts,
    )
    methods = {
        "Original PID": original,
        "PID-expert": slim_pid_expert_result(expert),
        "DtACI": run_dtaci_like_method(
            "DtACI",
            scores_arr,
            alpha=alpha,
            adaptive_calibration_window=adaptive_calibration_window,
        ),
        "AgACI": run_dtaci_like_method(
            "AgACI",
            scores_arr,
            alpha=alpha,
            adaptive_calibration_window=adaptive_calibration_window,
        ),
    }
    variants = pid_expert_aggregation_variants(expert, scores_arr)
    methods.update({name: result for name, result in variants.items() if name != "PID-expert"})
    diagnostics = {
        "proportional_window": proportional_window,
        "aggregation_horizon": aggregation_horizon,
        "bq_warmup_length": bq_warmup_length,
        "adaptive_calibration_window": adaptive_calibration_window,
        "KI_rule": ki_bound,
        "Csat_star": csat_star,
        "M_ki_rule": len(experts),
        "expert_grid": "expanded_729",
        "dtaci_eta": methods["DtACI"].get("dtaci_eta"),
        "dtaci_sigma": methods["DtACI"].get("dtaci_sigma"),
        "dtaci_V_pin": methods["DtACI"].get("dtaci_V_pin"),
    }
    return methods, diagnostics












