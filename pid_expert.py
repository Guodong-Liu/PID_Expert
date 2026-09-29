"""Compact PID-expert aggregation implementation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


REFERENCE_SECOND_MOMENT = 1.3533


@dataclass(frozen=True)
class PIDExpert:
    """PID expert parameters."""

    eta: float
    KI: float
    Csat: float


def default_expert_grid() -> list[PIDExpert]:
    """Return the default 7 x 7 x 7 PID expert grid."""

    eta_grid = (0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2)
    ki_grid = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
    csat_grid = (0.2, 0.3, 0.4, 0.56, 0.7, 0.85, 1.0)
    return [PIDExpert(eta, KI, Csat) for eta in eta_grid for KI in ki_grid for Csat in csat_grid]


def nonlinear_local_expert_grid(csat_center: float) -> list[PIDExpert]:
    """Return the local 343-expert grid for the Nonlinear experiment. """

    eta_grid = (0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2)
    ki_grid = (0.1, 0.25, 0.4, 0.5, 0.75, 1.0, 1.5)
    csat_grid = (0.2, 0.3, 0.4, float(csat_center), 0.7, 0.85, 1.0)
    return [PIDExpert(eta, KI, Csat) for eta in eta_grid for KI in ki_grid for Csat in csat_grid]



def infer_interval_scale_Bq(scores: np.ndarray, bq_warmup_length: int) -> float:
    """Infer the interval-length scale Bq from warm-up scores."""

    scores = np.asarray(scores, dtype=float)

    n = scores.size
    end = min(max(int(bq_warmup_length), 1), n)
    warmup_scores = np.abs(scores[:end])
    eps = np.finfo(float).eps
    score_scale = max(
        float(np.quantile(warmup_scores, 0.9)),
        0.01 * float(np.max(warmup_scores)),
        eps,
    )
    return 2.0 * score_scale


def reference_xi(
    num_experts: int,
    aggregation_horizon: int,
    reference_second_moment: float = REFERENCE_SECOND_MOMENT,
) -> float:


    return float(
        np.sqrt(
            (np.log(2.0 * num_experts * aggregation_horizon) + 1.0)
            / (aggregation_horizon * reference_second_moment)
        )
    )


def fixed_share_update(weights: np.ndarray, losses: np.ndarray, xi: float, share: float) -> np.ndarray:


    weights = np.asarray(weights, dtype=float)
    losses = np.asarray(losses, dtype=float)

    log_tilde = np.log(np.maximum(weights, 1e-300)) - xi * losses
    max_log = float(np.max(log_tilde))
    tilde = np.exp(log_tilde - max_log)
    shared = (1.0 - share) * tilde + share * float(np.sum(tilde)) / weights.size
    total = float(np.sum(shared))
    if not np.isfinite(total) or total <= 0:
        return np.full_like(weights, 1.0 / weights.size)
    return shared / total


def safe_tangent_integrator(integral_error: np.ndarray, t_index: int, experts: list[PIDExpert]) -> np.ndarray:
    """Compute the tangent-saturated integral term."""

    t_eff = max(int(t_index) + 1, 1)
    KI = np.array([expert.KI for expert in experts], dtype=float)
    Csat = np.array([expert.Csat for expert in experts], dtype=float)
    raw = integral_error * np.log(t_eff) / (t_eff * Csat)
    clipped = np.clip(raw, -np.pi / 2.0 + 1e-6, np.pi / 2.0 - 1e-6)
    return KI * np.tan(clipped)


def pid_expert_aggregation(
    scores: np.ndarray,
    *,
    alpha: float = 0.1,
    aggregation_horizon: int = 500,
    proportional_window: int = 500,
    bq_warmup_length: int = 500,
    q0: float = 0.0,
    clip_q_min: float = 0.0,
    scorecasts: np.ndarray | None = None,
    experts: list[PIDExpert] | None = None,
) -> dict[str, np.ndarray | float | list[PIDExpert]]:
    """Run PID-expert aggregation. """

    scores = np.asarray(scores, dtype=float)

    T = scores.size
    expert_list = default_expert_grid() if experts is None else list(experts)
    M = len(expert_list)
    scorecasts_arr = np.zeros(T, dtype=float) if scorecasts is None else np.asarray(scorecasts, dtype=float)

    share = 1.0 / (2.0 * aggregation_horizon)
    xi = reference_xi(M, aggregation_horizon)
    Bq = infer_interval_scale_Bq(scores, bq_warmup_length)

    eta = np.array([expert.eta for expert in expert_list], dtype=float)
    expert_q = np.zeros((T, M), dtype=float)
    expert_errors = np.zeros((T, M), dtype=float)
    weights = np.zeros((T, M), dtype=float)
    aggregate_q = np.zeros(T, dtype=float)
    aggregate_errors = np.zeros(T, dtype=float)
    lambda_values = np.zeros(T, dtype=float)

    p_state = np.full(M, q0, dtype=float)
    current_q = np.full(M, q0, dtype=float)
    current_weights = np.full(M, 1.0 / M, dtype=float)
    integral_error = np.zeros(M, dtype=float)
    lambda_t = 0.0
    nu = 0.02

    for t in range(T):
        if t > 0:
            current_q = np.maximum(current_q, clip_q_min)
        expert_q[t] = current_q
        weights[t] = current_weights
        aggregate_q[t] = float(np.dot(current_weights, current_q))
        aggregate_q[t] = max(aggregate_q[t], clip_q_min)

        expert_miss = (scores[t] > expert_q[t]).astype(float)
        aggregate_miss = float(scores[t] > aggregate_q[t])
        expert_errors[t] = expert_miss
        aggregate_errors[t] = aggregate_miss
        lambda_values[t] = lambda_t

        # Absorb the current aggregate miss before updating the next weights.
        lambda_next = max(0.0, lambda_t + nu * (aggregate_errors[t] - alpha))

        # Binary meta-loss with the post-feedback validity multiplier.
        losses = 2.0 * expert_q[t] / Bq + lambda_next * expert_errors[t]
        current_weights = fixed_share_update(current_weights, losses, xi=xi, share=share)

        lambda_t = lambda_next

        if t == T - 1:
            continue

        # Update each PID expert with the current feedback.
        centered_error = expert_errors[t] - alpha
        integral_error += centered_error
        integrator = safe_tangent_integrator(integral_error, t, expert_list)

        if proportional_window > 0 and t > 0:
            scale_start = max(t - proportional_window, 0)
            local_scores = scores[scale_start:t]
            scale = float(np.max(local_scores) - np.min(local_scores))
        else:
            scale = 1.0

        p_state = p_state + eta * scale * centered_error
        current_q = np.maximum(p_state + integrator + scorecasts_arr[t + 1], clip_q_min)

    return {
        "method": "PID-Expert Aggregation",
        "q": aggregate_q,
        "weights": weights,
        "expert_q": expert_q,
        "expert_errors": expert_errors,
        "aggregate_errors": aggregate_errors,
        "lambda": lambda_values,
        "lambda_terminal": lambda_t,
        "experts": expert_list,
        "share": share,
        "xi": xi,
        "reference_second_moment": REFERENCE_SECOND_MOMENT,
        "Bq": Bq,
        "nu": nu,
        "aggregation_horizon": aggregation_horizon,
        "proportional_window": proportional_window,
        "bq_warmup_length": bq_warmup_length,
    }


def pid_expert_aggregation_variants(result: dict, scores: np.ndarray) -> dict[str, dict]:
    """Return dynamic, uniform, and max-weight PID-expert outputs."""

    expert_q = np.asarray(result["expert_q"], dtype=float)
    weights = np.asarray(result["weights"], dtype=float)
    scores_arr = np.asarray(scores, dtype=float)
    selected = np.argmax(weights, axis=1)
    thresholds = {
        "PID-expert": np.asarray(result["q"], dtype=float),
        "PID-Expert Average": np.mean(expert_q, axis=1),
        "PID-Expert Selection": expert_q[np.arange(expert_q.shape[0]), selected],
    }
    return {
        name: {
            "method": name,
            "q": q,
            "aggregate_errors": (scores_arr > q).astype(float),
        }
        for name, q in thresholds.items()
    }







