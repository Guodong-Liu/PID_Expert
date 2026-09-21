# PID Expert
## File Structure

```text
PID_Expert/
|-- baselines.py                  PID, DtACI, and AgACI
|-- pid_expert.py                 PID-Expert aggregation
|-- experiment_utils.py           Shared experiment utilities
|-- forecast_models.py            Data loading and R interface
|-- run_empirical_report.py       Empirical experiment runner
|-- run_nonlinear_experiments.py  Nonlinear simulation runner
|-- run_gibbs_experiments.py      Gibbs simulation runner
|-- run_expert_comparison.py      Expert comparison runner
|-- run_simulation_report.py      All-simulation runner
|-- run_presentation_assets.py    Figure and table assets
|-- r/
|   `-- forecast_empirical.R      R forecasting models
|-- data_raw/                     Empirical datasets
|-- data_simulation/              Nonlinear simulation data
|-- results/
|   |-- empirical/                Empirical result table
|   |-- simulations/              Simulation results
|   `-- presentation_assets/      Presentation assets
|-- paper/                        Paper source and assets
`-- requirements.txt              Python dependencies
```

## Reproduce Results

1. Run all simulation experiments, including Nonlinear, Gibbs DGP, and the Nonlinear expert comparison:

```powershell
python -B run_simulation_report.py
```

Simulation tables and numerical results are written to `results/simulations/`.

2. Recompute the complete Energy and Bikeshare empirical experiment:

```powershell
python -B run_empirical_report.py
```
The electricity data is not offered due to confidentiality considerations. The final empirical table is written to `results/empirical/`.

3. After the simulation and empirical results are available, generate the figures and copied data used for presentation and paper assets:

```powershell
python -B run_presentation_assets.py
```

The generated files are written to `results/presentation_assets/`.
