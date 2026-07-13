# PID_Expert

## File Structure

```text
PID_Expert/
  baselines.py                         # Original PID, DtACI, and AgACI
  pid_expert.py                        # PID-expert aggregation
  experiment_utils.py                  # Rolling metrics, Gibbs DGP, CSV helpers, and empirical calibration helpers
  forecast_models.py                   # Point forecast models for Energy and Bikeshare
  run_empirical_report.py              # Empirical experiment 
  run_simulation_report.py             # Simulation result 
  run_presentation_assets.py           # Paper figure and table asset builder
  run_nonlinear_experiments.py         # Nonlinear simulation experiment
  run_gibbs_experiments.py             # Gibbs/DtACI DGP simulation experiment
  run_expert_comparison.py             # PID-expert versus hindsight experts
  requirements.txt                     # Python dependencies
  data_raw/                            # Bundled real-data CSV files
  data_simulation/                     # Cached Nonlinear forecast and score data
  results/                             # Current CSV results and figures
```
