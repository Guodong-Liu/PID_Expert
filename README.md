# PID Expert
## File Structure

```text
baselines.py                    Conformal PID, DtACI, and AgACI
pid_expert.py                   PID-Expert aggregation (immediate multiplier update)
experiment_utils.py             Calibration rules, metrics, and simulation helpers
forecast_models.py              Data loading, R forecasts, and point-forecast caches
run_empirical_report.py          Empirical entry point, calibration, metrics, and CSV output
run_nonlinear_experiments.py     Nonlinear calibration from supplied forecast data
run_gibbs_experiments.py         Gibbs DGP experiments (100 trials)
run_expert_comparison.py         Nonlinear PID expert diagnostics
run_simulation_report.py         Run all simulation experiments
run_presentation_assets.py      Simulation assets and fixed empirical figures
r/forecast_empirical.R           Six native R forecast models
data_raw/                       Energy and Bikeshare CSV files
data_simulation/                Supplied Nonlinear one-step forecast data
results/empirical/              Fixed empirical results and point-forecast caches
results/simulations/            Simulation results
results/presentation_assets/    Paper-style simulation and empirical figures
```
