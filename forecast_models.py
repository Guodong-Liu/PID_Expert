"""Dataset loading, forecast configuration, and native R prediction caches."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
R_MODELS = {
    "rw_drift": "Random walk with drift",
    "theta": "Theta",
    "auto_ets": "Auto ETS",
    "tbats": "TBATS",
    "stlm_ar": "STLM-AR",
    "nnar": "NNAR",
}
R_MODEL_LABELS = {**R_MODELS, "all_models_average": "Average model"}
DISPLAY_MODELS = ("rw_drift", "auto_ets", "nnar", "all_models_average")
INITIAL_TRAINING_DAYS = {"energy": 14, "bikeshare": 28}
SEED = 20260911


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset-specific experiment configuration."""

    name: str
    display_name: str
    daily_period: int
    weekly_period: int
    fit_window: int
    refit_every: int
    proportional_window: int
    aggregation_horizon: int
    bq_warmup_length: int
    adaptive_calibration_window: int
    evaluation_window: int
    evaluation_burn_in: int


@dataclass(frozen=True)
class SeriesData:
    """Loaded univariate time series."""

    name: str
    timestamps: np.ndarray
    y: np.ndarray
    source_path: Path
    raw_rows: int
    selected_rows: int


ENERGY_CONFIG = DatasetConfig(
    name="energy",
    display_name="Energy last 100 days",
    daily_period=96,
    weekly_period=672,
    fit_window=2688,
    refit_every=96,
    proportional_window=672,
    aggregation_horizon=672,
    bq_warmup_length=672,
    adaptive_calibration_window=672,
    evaluation_window=672,
    evaluation_burn_in=672,
)

BIKESHARE_CONFIG = DatasetConfig(
    name="bikeshare",
    display_name="Bikeshare 2025-2026",
    daily_period=24,
    weekly_period=168,
    fit_window=672,
    refit_every=24,
    proportional_window=168,
    aggregation_horizon=168,
    bq_warmup_length=168,
    adaptive_calibration_window=168,
    evaluation_window=168,
    evaluation_burn_in=168,
)

ENERGY_START = "2025-09-24 00:00:00"
ENERGY_END = "2026-01-01 23:45:00"
BIKESHARE_START = "2025-05-31 00:00:00"
BIKESHARE_END = "2026-05-31 23:00:00"


def parse_datetime_column(values: pd.Series) -> pd.Series:
    """Parse the dataset timestamps."""

    parsed = pd.to_datetime(values)
    return parsed


def load_energy_series(path: Path) -> SeriesData:
    """Load the energy series used in the empirical experiments."""

    df = pd.read_csv(path)
    raw_rows = len(df)
    df = df.copy()
    df["DATE"] = parse_datetime_column(df["DATE"])
    df["Value(kWh)"] = pd.to_numeric(df["Value(kWh)"], errors="coerce")
    mask = (df["DATE"] >= pd.Timestamp(ENERGY_START)) & (df["DATE"] <= pd.Timestamp(ENERGY_END))
    sub = df.loc[mask, ["DATE", "Value(kWh)"]].dropna().sort_values("DATE")
    return SeriesData(
        name="energy",
        timestamps=sub["DATE"].to_numpy(dtype="datetime64[ns]"),
        y=sub["Value(kWh)"].to_numpy(dtype=float),
        source_path=path,
        raw_rows=raw_rows,
        selected_rows=len(sub),
    )


def load_bikeshare_series(path: Path) -> SeriesData:
    """Load the bikeshare series used in the empirical experiments."""

    df = pd.read_csv(path)
    raw_rows = len(df)
    df = df.copy()
    df["time_hour"] = parse_datetime_column(df["time_hour"])
    df["usage_count"] = pd.to_numeric(df["usage_count"], errors="coerce")
    mask = (df["time_hour"] >= pd.Timestamp(BIKESHARE_START)) & (df["time_hour"] <= pd.Timestamp(BIKESHARE_END))
    sub = df.loc[mask, ["time_hour", "usage_count"]].dropna().sort_values("time_hour")
    return SeriesData(
        name="bikeshare",
        timestamps=sub["time_hour"].to_numpy(dtype="datetime64[ns]"),
        y=sub["usage_count"].to_numpy(dtype=float),
        source_path=path,
        raw_rows=raw_rows,
        selected_rows=len(sub),
    )


def r_environment() -> dict[str, str]:
    env = os.environ.copy()
    temp = ROOT / ".r-tmp"
    temp.mkdir(exist_ok=True)
    env.update(TMPDIR=str(temp), LANG="en_US.UTF-8", LC_ALL="en_US.UTF-8", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def r_runtime(rscript: str | None = None) -> tuple[str, dict]:
    executable = rscript or os.environ.get("RSCRIPT") or shutil.which("Rscript")
    library = (ROOT / ".r-library").as_posix()
    expression = (f'.libPaths(c("{library}", .libPaths())); '
                  'cat(R.version.string, "\\n"); '
                  'cat(as.character(packageVersion("forecast")), "\\n"); '
                  'cat(as.character(packageVersion("nnet")), "\\n")')
    result = subprocess.run([executable, "--vanilla", "-e", expression], env=r_environment(),
                            capture_output=True, text=True)
    lines = result.stdout.strip().splitlines()
    return executable, {"R": lines[0], "forecast": lines[1], "nnet": lines[2]}


def build_r_forecast_cache(series: SeriesData, config: DatasetConfig, cache_dir: Path,
                           models: list[str] | None = None, rscript: str | None = None,
                           workers: int = 3, seed: int = 20260911, refit_days: int = 1,
                           max_origins: int = 0, force: bool = False,
                           slow_refit_days: int = 7,
                           initial_training_length: int | None = None) -> tuple[dict, list, dict]:
    executable, versions = r_runtime(rscript)
    models = list(R_MODELS) if models is None else models
    start = config.fit_window if initial_training_length is None else initial_training_length
    count = series.y.size - start
    if max_origins:
        count = min(count, max_origins)
    script = ROOT / "r" / "forecast_empirical.R"
    digest = hashlib.sha256(series.y.astype("<f8").tobytes()
                            + series.timestamps.astype("datetime64[ns]").astype("<i8").tobytes()).hexdigest()
    settings = {"data_sha256": digest, "config": asdict(config), "versions": versions,
                "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                "seed": seed, "refit_days": refit_days, "count": count,
                "initial_training_length": start,
                "protocol": "expanding_initial_history_causal_prefix_refilter_v2"}
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    folder = cache_dir / series.name / fingerprint
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    input_path = folder / "input.csv"
    pd.DataFrame({"timestamp": pd.to_datetime(series.timestamps).strftime("%Y-%m-%d %H:%M:%S"),
                  "y": series.y}).to_csv(input_path, index=False)

    def run_model(name: str) -> tuple[str, np.ndarray, dict]:
        interval = slow_refit_days if name in ("tbats", "nnar") else refit_days
        job_settings = {**settings, "refit_days": interval}
        job_fingerprint = hashlib.sha256(json.dumps(job_settings, sort_keys=True).encode()).hexdigest()[:16]
        job_folder = cache_dir / series.name / job_fingerprint
        job_folder.mkdir(parents=True, exist_ok=True)
        (job_folder / "manifest.json").write_text(json.dumps(job_settings, indent=2), encoding="utf-8")
        output = job_folder / f"{name}.csv"
        if force or not output.exists():
            output.unlink(missing_ok=True)
            command = [executable, "--vanilla", str(script), str(input_path), str(output), name,
                       str(config.daily_period), str(config.fit_window),
                       str(config.daily_period * interval),
                       str(seed + (0 if series.name == "energy" else 10000000)),
                       str(ROOT / ".r-library"), str(max_origins), str(start)]
            print(f"[{series.name}] R start: {name}; log: {job_folder / (name + '.log')}", flush=True)
            with (job_folder / f"{name}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, env=r_environment(), stdout=log, stderr=subprocess.STDOUT)
        frame = pd.read_csv(output)
        prediction = np.full(series.y.size, np.nan)
        prediction[start:start + count] = frame.prediction
        meta = {"dataset": series.name, "model": name, "n": count,
                "elapsed_seconds": float(frame.elapsed_seconds.sum()),
                "parameter_refits": int(frame.parameter_refit.sum()),
                "model_specs": " | ".join(frame.model_spec.dropna().astype(str).unique()),
                "refit_days": interval,
                "cache_file": str(output), "fingerprint": job_fingerprint}
        print(f"[{series.name}] R complete: {name}, {meta['elapsed_seconds']:.1f}s", flush=True)
        return name, prediction, meta

    predictions, diagnostics = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_model, name) for name in models]
        for future in as_completed(futures):
            name, forecast, meta = future.result()
            predictions[name] = forecast
            diagnostics.append(meta)
    return {name: predictions[name] for name in models}, diagnostics, {
        **settings, "model_refit_days": {m: slow_refit_days if m in ("tbats", "nnar")
                                         else refit_days for m in models}}





