"""Compact baselines: Original PID, DtACI, and AgACI."""

from __future__ import annotations

import warnings

import numpy as np

from statsmodels.tsa.forecasting.theta import ThetaModel
def pid_csat(T: int, delta: float = 0.01) -> float:
    """Default PID tangent-saturation Csat rule."""

    log_T = np.log(T)
    return float(2.0 / np.pi * (np.ceil(log_T * delta) - 1.0 / log_T))


def _safe_tan(x: float | np.ndarray) -> float | np.ndarray:
    """Clip tangent input to avoid numerical blow-up."""

    return np.tan(np.clip(x, -np.pi / 2.0 + 1e-6, np.pi / 2.0 - 1e-6))


def _integrator(integral_error: float, t_index: int, Csat: float, KI: float) -> float:
    """Log-tangent integral term for Original PID."""

    if KI == 0.0:
        return 0.0
    t_eff = max(int(t_index), 0)
    return float(KI * _safe_tan(integral_error * np.log(t_eff + 1.0) / (Csat * (t_eff + 1.0))))


def original_pid(
    scores: np.ndarray,
    *,
    alpha: float = 0.1,
    eta: float = 0.1,
    KI: float = 2.0,
    Csat: float | None = None,
    proportional_window: int = 500,
    q0: float = 0.0,
    clip_q_min: float = 0.0,
    scorecasts: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Original PID threshold update. """

    scores = np.asarray(scores, dtype=float)

    T = scores.size
    scorecasts_arr = np.zeros(T, dtype=float) if scorecasts is None else np.asarray(scorecasts, dtype=float)

    Csat_value = pid_csat(T) if Csat is None else float(Csat)
    q = np.zeros(T, dtype=float)
    proportional_state = np.zeros(T, dtype=float)
    covered = np.zeros(T, dtype=float)
    q[0] = q0
    proportional_state[0] = q0

    for t in range(T):
        q[t] = max(q[t], clip_q_min)
        covered[t] = float(q[t] >= scores[t])
        gradient = alpha if covered[t] else -(1.0 - alpha)

        if t > 0:
            start = max(t - proportional_window, 0)
            local_scores = scores[start:t]
            scale = float(np.max(local_scores) - np.min(local_scores))
        else:
            scale = 1.0
        lr_t = eta * scale

        integral_count = t + 1
        integral_error = float(np.sum(1.0 - covered[: t + 1]) - integral_count * alpha)
        integral_term = _integrator(integral_error, t, Csat_value, KI)

        if t < T - 1:
            proportional_state[t + 1] = proportional_state[t] - lr_t * gradient
            q[t + 1] = max(proportional_state[t + 1] + integral_term + scorecasts_arr[t + 1], clip_q_min)

    errors = (scores > q).astype(float)
    return {"method": "Original PID", "q": q, "errors": errors}


def theta_scorecast(
    observed_scores: np.ndarray,
    *,
    ahead: int = 1,
    seasonal_period: int = 1,
    fallback_value: float = 0.0,
) -> float:
    """Forecast a future score with statsmodels ThetaModel."""


    clean_scores = np.nan_to_num(np.asarray(observed_scores, dtype=float))
    if clean_scores.size < max(3, seasonal_period * 2):
        return float(fallback_value)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ThetaModel(clean_scores, period=seasonal_period).fit()
        forecast = np.asarray(model.forecast(ahead), dtype=float).reshape(-1)
    if forecast.size == 0 or not np.all(np.isfinite(forecast)):
        return float(fallback_value)
    return float(forecast[-1])


def precompute_theta_scorecasts(
    scores: np.ndarray,
    *,
    scorecaster_warmup_length: int,
    ahead: int = 1,
    seasonal_period: int = 1,
) -> np.ndarray:
    """Precompute ThetaModel scorecasts shared by Original PID and PID-expert."""

    scores = np.asarray(scores, dtype=float)
    scorecasts = np.zeros(scores.size, dtype=float)
    for t in range(scores.size):
        t_pred = t - ahead + 1
        if t_pred < 0 or t == scores.size - 1:
            continue
        if t_pred > scorecaster_warmup_length and t + ahead < scores.size:
            fallback = scorecasts[t + ahead - 1] if t + ahead - 1 >= 0 else scores[t_pred]
            scorecasts[t + ahead] = theta_scorecast(
                scores[: t_pred + 1],
                ahead=ahead,
                seasonal_period=seasonal_period,
                fallback_value=float(fallback),
            )
    return scorecasts


def _pinball_loss(u: np.ndarray, alpha: float) -> np.ndarray:
    """Pinball loss used by DtACI."""

    return alpha * u - np.minimum(u, 0.0)


def dtaci(
    betas: np.ndarray,
    *,
    alpha: float = 0.1,
    gamma_grid: np.ndarray | None = None,
    sigma: float = 1.0 / 1000.0,
    eta: float = 2.72,
) -> dict[str, np.ndarray]:
    """Weighted-mean alpha sequence for DtACI."""

    betas = np.asarray(betas, dtype=float)
    gammas = default_gamma_grid() if gamma_grid is None else np.asarray(gamma_grid, dtype=float)
    k = gammas.size
    T = betas.size

    expert_alphas = np.full(k, alpha, dtype=float)
    expert_weights = np.full(k, 1.0 / k, dtype=float)
    alpha_seq = np.zeros(T, dtype=float)
    gamma_seq = np.zeros(T, dtype=float)
    weights = np.zeros((T, k), dtype=float)

    for t in range(T):
        probs = expert_weights / float(np.sum(expert_weights))
        weights[t] = probs
        alpha_seq[t] = float(np.dot(probs, expert_alphas))
        gamma_seq[t] = float(np.dot(probs, gammas))

        expert_losses = _pinball_loss(betas[t] - expert_alphas, alpha)
        expert_errors = (expert_alphas > betas[t]).astype(float)
        expert_alphas = expert_alphas + gammas * (alpha - expert_errors)

        log_weights = np.log(np.maximum(expert_weights, 1e-300)) - eta * expert_losses
        shifted = np.exp(log_weights - float(np.max(log_weights)))
        posterior = shifted / float(np.sum(shifted))
        expert_weights = (1.0 - sigma) * posterior + sigma / k

    return {
        "method": "DtACI",
        "alpha": alpha_seq,
        "gamma": gamma_seq,
        "weights": weights,
        "eta": float(eta),
        "sigma": float(sigma),
        "gamma_grid": gammas.copy(),
    }


def agaci(
    betas: np.ndarray,
    *,
    alpha: float = 0.1,
    gamma_grid: np.ndarray | None = None,
    eps: float = 0.001,
) -> dict[str, np.ndarray]:
    """implementation of AgACI """

    betas = np.asarray(betas, dtype=float)
    gammas = default_gamma_grid() if gamma_grid is None else np.asarray(gamma_grid, dtype=float)
    k = gammas.size
    T = betas.size

    expert_alphas = np.full(k, alpha, dtype=float)
    expert_probs = np.full(k, 1.0 / k, dtype=float)
    expert_sq_losses = np.zeros(k, dtype=float)
    expert_etas = np.zeros(k, dtype=float)
    expert_l_values = np.zeros(k, dtype=float)
    expert_max_losses = np.zeros(k, dtype=float)

    alpha_seq = np.zeros(T, dtype=float)
    gamma_seq = np.zeros(T, dtype=float)
    weights = np.zeros((T, k), dtype=float)
    log_k = float(np.log(k))

    for t in range(T):
        probs = expert_probs / float(np.sum(expert_probs))
        weights[t] = probs
        alpha_seq[t] = float(np.dot(probs, expert_alphas))
        error_t = float(alpha_seq[t] > betas[t])
        gamma_seq[t] = float(np.dot(probs, gammas))

        expert_losses = (error_t - alpha) * (expert_alphas - alpha_seq[t])
        expert_sq_losses += expert_losses * expert_losses
        expert_max_losses = np.maximum(expert_max_losses, np.abs(expert_losses))
        expert_e_values = 2.0 ** (np.ceil(np.log2(np.abs(expert_max_losses) + eps)) + 1.0)
        expert_l_values += 0.5 * (
            expert_losses * (1.0 + expert_etas * expert_losses)
            + expert_e_values * (expert_etas * expert_losses > 0.5)
        )

        eta_from_sq = np.full(k, np.inf, dtype=float)
        positive = expert_sq_losses > 0.0
        eta_from_sq[positive] = np.sqrt(log_k / expert_sq_losses[positive])
        expert_etas = np.minimum(1.0 / expert_e_values, eta_from_sq)

        expert_errors = (expert_alphas > betas[t]).astype(float)
        expert_alphas = expert_alphas + gammas * (alpha - expert_errors)

        log_weights = np.log(np.maximum(expert_etas, 1e-300)) - expert_etas * expert_l_values
        shifted = np.exp(log_weights - float(np.max(log_weights)))
        expert_probs = shifted / float(np.sum(shifted))

    return {"method": "AgACI", "alpha": alpha_seq, "gamma": gamma_seq, "weights": weights}


def default_gamma_grid() -> np.ndarray:
    """Gamma expert grid for DtACI and AgACI."""

    return np.asarray([0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256], dtype=float)

def dtaci_reference_params(
    alpha: float,
    adaptation_horizon: int,
    gamma_grid: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return the experiment-specific DtACI ``(eta, sigma, V_pin)``."""

    L = max(int(adaptation_horizon), 1)
    gammas = default_gamma_grid() if gamma_grid is None else np.asarray(gamma_grid, dtype=float)
    k = int(gammas.size)
    alpha_value = float(alpha)
    v_pin = float(alpha_value * alpha_value * (1.0 - alpha_value) * (1.0 - alpha_value) / 3.0)
    eta = float(np.sqrt((np.log(2.0 * k * L) + 1.0) / (L * v_pin)))
    sigma = float(1.0 / (2.0 * L))
    return eta, sigma, v_pin






