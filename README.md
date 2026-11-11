# Pipeline
Pipeline of the PhD: updated 11-11-2026

# Core scripts:
| Script | Purpose | Status |
|---|---|---|
| `run_model.py` | Main driver: runs STEPS 0–11 for one model | |
| `config.py` | Every parameter of the run | |
| `noise_cut.py` | Suggested cut of the working window and noisy terms | Under review |
| `equilibrium_functions.py` | Convective and ionization zones, regions and masks | |
| `solver_bvp_functions.py` | Search for the radial modes | |
| `grid_functions.py` | Background and perturbed variables on the mesh | |
| `equations_functions.py` | Linear and nonlinear terms of the equations | |
| `gamma1_prime.py` | Check of the Γ₁′ terms | |
| `analysis_functions.py` | Metrics, reports and summaries | |
| `plot_functions.py` | Figures | |
| `robustness_functions.py` | Consistency checks of the pipeline | |
| `delta_eigenfunctions.py` | Nonlinear corrections δω² and δy | Under review |
| `load_CESAM.py`, `load_MESA.py`, `load_GYRE.py` | Model loaders (one per stellar code) | |
| `dedalus_functions.py` | Optional cross-check of the modes with Dedalus | |

# To use:
If the equilibrium model is from CESAM, MESA or GYRE, simply to call call python run_model.py with all necessary set up in config.py. If different, create a loader that mimic the output of load_CESAM.py or load_MESA.py or load_GYRE.py and in config.py add this possibility.

# Configuration
The configuration in config.py requires:
