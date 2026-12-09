"""
run_model.py

Purpose:
    Runs the whole analysis for the model selected in config.py 
    Some results are printed in the terminal, but everything is saved in DIR_RESULT.

Calculation order (the STEP numbers of the terminal banners):
    STEP 0   Save the data of the run (run_info.txt, config_used.py).
    STEP 1   Load the model (loader chosen by MODEL_CODE) and save its parameters.
    STEP 2   Convective and ionization zones.
    STEP 3   The fundamental mode and the overtones (MAX_HARMONIC). Cached in a .pkl and cross-checked
             blindly against Dedalus (skipped, with a warning, if Dedalus is not installed).
    STEP 4   The physical variables on the solver grid 
    STEP 5   For each Am x mode x variant (config.VARIANTS: all, excluded_terms, all_Gamma1p,
             excluded_terms_Gamma1p) x equation, on the SOLVER grid: PP (point-by-point dominance) by
             regions, IB (integrated budgets: shell, mass, uniform), OoM (orders of magnitude), transitions,
             correlation between terms, entropy, NL/L ratio, NL > L regions and Am_crit.
    STEP 6   The same analysis on the MODEL grid.
    STEP 7   NL corrections delta omega2 and delta y (projection and Newton), every variant
    STEP 9   Grid independence (solver vs model) and exclusion identity (all vs excluded_terms).
    STEP 10  Noisy terms: a suggestion of TERMS_EXCLUDE for the next run.
    STEP 11  Summary: summary.txt (readable) + per_run_table.tsv (machine-readable).


Input:
    - config.py: the model (DIR_DATA, NAME_MODEL, MODEL_CODE, PROFILE, CESAM_VERSION) and every setting of the run.
    - The model file (PROFILE): .osc (CESAM), .data (MESA), .GYRE (+ its MESA .prof, PROF_MESA) 


Outputs (in DIR_RESULT; where to look first):
    summary.txt                 THE place to start: star, settings, mode tests, spectrum, grid tests,
                                and one block per run with the dominant L and NL term of every region
    per_run_table.tsv           the same per-run scalars as a table (spreadsheet / numpy; collect_grid.py)
    tables/                     EVERY term (not only the dominant one), every region, the variants side by
                                side (one column each): variants_IB.txt (% of the shell budget),
                                variants_PP.txt (% of nodes won), variants_OoM.txt (mean log10|T|);
                                variants_all.tsv = the three in one table for a spreadsheet. Each .txt
                                starts with the x range of every region (CZ_1, NCZ_2...)
    summary_modes_variants/     the DOMINANT and the SECOND term (any order) of every region, with every
                                mode and variant side by side (one column per mode | variant), both grids:
                                IB_modes_variants.txt (% of the shell budget), PP_modes_variants.txt
                                (% of nodes won), OoM_modes_variants.txt (mean log10|T|); 4 decimals
    delta_omega2.txt            delta omega2 per mode, Am and variant (projection, Newton, pieces,
                                detectability); delta_summary.txt: the same as a table
    spectrum.txt                omega2, periods, frequencies, P/P_F, inertia of every mode
    run_info.txt                versions, the window XLIM, smoothing, modes from cache or not
    noisy_terms.txt             THE suggestion of TERMS_EXCLUDE (meter osc, all modes and equations);
                                <run>_noise_terms.txt only ranks the terms of one run (local_noise)
    delta_y_<mode>_Am_<Am>.txt, delta_y_3eq_<mode>_Am_<Am>_<variant>.txt    delta y of Newton (STEP 7)
    CZ_<model>.txt              the zones: CZ (n_nodes, % of M*, logT at the edges), NCZ, ION, OVERLAP (STEP 2)
    cut_report_<mode>.txt, cross_check_dedalus.txt, config_used.py

Used by:
    run_grid.py (one run per profile of a grid); collect_grid.py reads its per_run_table.tsv.

Last check: 08-12-2026
STATUS:STABLE
"""

import os                      
import time                   
import shutil                  
import pickle                 
import datetime                
import platform                
import scipy                   
import numpy as np
import matplotlib.pyplot as plt 
from config import (NAME_MODEL,MODEL_LABEL, MODEL_CODE, PROFILE, PROF_MESA, CESAM_VERSION, DIR_RESULT,  # the model and the folders
                    FAST_CHECK, PLOTS,DEDALUS_CHECK,                                                      # what to run
                    L_VALUE, MAX_HARMONIC, OMEGA2_HINT, BVP_TOL, CHECK_P_RATIO,            # the modes
                    RHOP_METHOD, SMOOTH_DRHOP, SMOOTH_ALPHA, NOISE_MAX,                    # the variables
                    X_CUT_LOW, X_CUT_SUP, X_ZOOM, X_ENV, X_WINDOWS,                        # the windows
                    N2_NOISE, OSC_TERM_MAX,                                                # noise
                    AM_LIST, EQUATIONS, TERMS_EXCLUDE, ORDER_1, ORDER_2,                   # the analysis
                    EQ_COLORS,                                                             # the figures 
                    VARIANTS)                                                              # the variants of the analysis
                    
from noise_cut import suggest_cut, noisy_terms
from equilibrium_functions import (save_parameters, find_convective_zones, mass_in_zones, ionization_zones,
                                   ionization_vs_convection, build_regions, region_masks, region_windows)
from solver_bvp_functions import find_modes, save_eigenfunctions
try:
    from dedalus_functions import find_modes_dedalus, compare_mode_dicts   # the blind cross-check of STEP 3
    dedalus_ok = True
except ImportError as err:                  
    dedalus_ok = False                      
    dedalus_error = str(err)
    print(f"\nWARNING: Dedalus is not available ({dedalus_error}).\n"
          f"         The cross-check of the modes with Dedalus (STEP 3) will be SKIPPED; the rest of the\n"
          f"         analysis goes on. To use it, install Dedalus (see the header of dedalus_functions.py).\n")
from grid_functions import solver_grid_variables, smooth_drhop_dr
from equations_functions import build_terms_for_equation    
from analysis_functions import (compute_orders, dominant_by_order, pointwise_dominance, dominance_by_region,
                                dominance_entropy, interpret_entropy, dominance_transitions, budgets_by_region,
                                sum_by_order, local_ratio_nl_l, nl_regions, terms_correlation, mode_inertia,
                                critical_amplitude, drop, orders_report, shares_report, transitions_report,
                                spectrum_report, summary_table, summary_long, variants_table, variants_tsv,
                                modes_variants_table)
from plot_functions import (plot_model_profiles, plot_ionization_vs_convection, plot_eigenfunctions,
                            plot_xi_r_nodes, plot_y1_all_modes, plot_variables_grid, plot_terms, plot_terms_log,
                            plot_all_nonlinear_terms, plot_dominance_scatter,
                            plot_dominance_strips, plot_shares_bar, plot_nl_ratio, plot_correlation, plot_delta_y,
                            plot_two_panel, _log10_or_nan, family_color, LINESTYLE_BY_FAMILY,
                            rel_residual, plot_compare_residual, make_title, variant_title, legend_labels, make_name,
                            plot_terms_3eq, plot_ratio_gamma1, plot_ratio_all_modes, write_quicklook)  
from robustness_functions import (report, check_orthogonality, check_period_ratio, check_node_count,
                                  check_surface_limit,
                                  check_solver_grid, compare_rhop_paths, noise_level, local_noise,
                                  check_linear_residual, check_grid_independence, check_exclusion_identity)
from delta_eigenfunctions import delta_omega2_motion_A, newton_step_motion_A, delta_nu_uHz, detectability


# ----------------------------------------------------------------
def maybe_smooth(v, mode, grid, in_window):
    """
    Smooth d(rho')/dr according to SMOOTH_DRHOP (config) and to the noise in the window and in the envelope.
    """
    in_envelope = (v["x"] >= X_ENV[0]) & (v["x"] <= X_ENV[1])
    noise_window = noise_level(v["drhop_dr"][in_window])
    noise_envelope = noise_level(v["drhop_dr"][in_envelope])
    smoothing_needed = max(noise_window, noise_envelope) > NOISE_MAX
    apply_smoothing = SMOOTH_DRHOP is True or (SMOOTH_DRHOP == "auto" and smoothing_needed)
    if apply_smoothing:
        v = smooth_drhop_dr(v)

    needed_text = "recommended" if smoothing_needed else "not needed"
    applied_text = "applied" if apply_smoothing else "not applied"
    print(f"[smooth] {mode} ({grid} grid): noise WS={noise_window:.2e} env={noise_envelope:.2e} -> {needed_text}; {applied_text}")
    return v, noise_window, noise_envelope
# ----------------------------------------------------------------

# ----------------------------------------------------------------
# STEP 0: Save the data of the run
# ----------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))    
start_time = time.perf_counter()                                   
os.makedirs(DIR_RESULT, exist_ok=True)                     
shutil.copy(os.path.join(SCRIPT_DIR, "config.py"), os.path.join(DIR_RESULT, "config_used.py"))  

VARIANT_NAMES = []                       
for name, _, _ in VARIANTS:
    VARIANT_NAMES.append(name)

with open(os.path.join(DIR_RESULT, "run_info.txt"), "w") as f:
    f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M}\n"
            f"python {platform.python_version()}  numpy {np.__version__}  scipy {scipy.__version__}\n"
            f"model {NAME_MODEL} ({MODEL_CODE})  modes F..{MAX_HARMONIC}H  Am {AM_LIST}  rhop {RHOP_METHOD}  "
            f"variants {VARIANT_NAMES}\n")
    for name in sorted(os.environ):
        if name.startswith("NL_"):                       
            f.write(f"{name} = {os.environ[name]}\n")

def banner(title):
    """Print a big title in the terminal, between two lines of '='."""
    print("\n" + "-" * 100 + f"\n{title}\n" + "-" * 100)


def drawn_range(xlim, x):
    """The x range shown in a figure title: the window xlim, or the whole grid x if xlim is None."""
    if xlim:
        return xlim
    return (x[0], x[-1])



# ----------------------------------------------------------------
# STEP 1: Data from the model
# ----------------------------------------------------------------
banner(f"STEP 1: Loading model '{NAME_MODEL}'")
if MODEL_CODE == "MESA":
    from load_MESA import load_model
    m = load_model(PROFILE)
    version = m["header"].get("mesa_version", "?")
elif MODEL_CODE == "GYRE":
    from load_GYRE import load_model
    m = load_model(PROFILE, prof_path=PROF_MESA)
    version = m["header"].get("gyre_version", "?")
elif MODEL_CODE == "PPMSTAR":
    from load_PPMSTAR import load_model
    m = load_model(PROFILE)
    version = "PPMstar"
elif MODEL_CODE == "CESAM":
    from load_CESAM import load_model
    m = load_model(PROFILE, version=CESAM_VERSION)
    version = CESAM_VERSION
else:
    raise ValueError(f"MODEL_CODE = {MODEL_CODE!r}: use 'CESAM', 'MESA', 'GYRE' or 'PPMSTAR'")  
save_parameters(m, NAME_MODEL, DIR_RESULT)
h = m["header"]
const_src = h.get("const_source", f"CESAM_G['{CESAM_VERSION}'] in load_CESAM")      

with open(os.path.join(DIR_RESULT, "run_info.txt"), "a") as f:
    f.write(f"model code: {MODEL_CODE}  version: {version}  constants: {const_src}  "
            f"G={m['const']['G']:.6e}  x_max={m['x'][-1]:.6f}  N={m['x'].size}\n"
            f"omega2_hint {OMEGA2_HINT} (initial range [{0.3*OMEGA2_HINT:.1f}, {3*OMEGA2_HINT:.1f}])\n")
if PLOTS:
    plot_model_profiles(m, DIR_RESULT, model_label=MODEL_LABEL, name_model=NAME_MODEL)

# ----------------------------------------------------------------
# STEP 2: Zones: convective and radiative, ionization
# ----------------------------------------------------------------
banner("STEP 2: Convective and ionization zones")
if MODEL_CODE == "PPMSTAR":
    conv_zones, nonconv_zones = find_convective_zones(m["brunt2"] - N2_NOISE, m["x"])   # 3D noise around N² = 0
else:
    conv_zones, nonconv_zones = find_convective_zones(m["brunt2"], m["x"])
zones_text = " ".join(f"[{x_start:.4f},{x_end:.4f}]" for x_start, x_end in conv_zones)
print(f"\n{len(conv_zones)} convective zones: " + zones_text)
mass_percentages = mass_in_zones(m["x"], m["Mr"], conv_zones)          
ion_zones = ionization_zones(m["x"], m["Gamma10"], m["T0"])
overlap_lines = ionization_vs_convection(ion_zones, conv_zones)         
with open(os.path.join(DIR_RESULT, f"CZ_{NAME_MODEL}.txt"), "w", encoding="utf-8") as f:
    f.write(f"# Zones of {NAME_MODEL} (run_model STEP 2), x = r/R. Read with equilibrium_functions.read_zones_file\n"
            "# CZ      x_in  x_out  n_nodes  mass_%  logT_in  logT_out\n"
            "# NCZ     x_in  x_out\n"
            "# ION     x_start  x_end  Gamma1_min  logT_min  logT_med  species (species last: it can have spaces)\n"
            "# OVERLAP the text of ionization_vs_convection (only to read, read_zones_file skips it)\n")
    for x_in, x_out, percentage in mass_percentages:
        n_nodes = int(np.sum((m["x"] >= x_in) & (m["x"] <= x_out)))       
        logT_in = np.log10(np.interp(x_in, m["x"], m["T0"]))              
        logT_out = np.log10(np.interp(x_out, m["x"], m["T0"]))            
        f.write(f"CZ      {x_in:.8f}  {x_out:.8f}  {n_nodes:7d}  {percentage:.4f}  {logT_in:.4f}  {logT_out:.4f}\n")
    for x_in, x_out in nonconv_zones:
        f.write(f"NCZ     {x_in:.8f}  {x_out:.8f}\n")
    for zone in ion_zones:
        f.write(f"ION     {zone['x_start']:.8f}  {zone['x_end']:.8f}  {zone['Gamma1_min']:.4f}  "
                f"{zone['logT_min']:.4f}  {zone['logT_med']:.4f}  {zone['species']}\n")
    for line in overlap_lines:
        f.write(f"OVERLAP {line}\n")

if PLOTS:
    plot_ionization_vs_convection(m["x"], m["Gamma10"], conv_zones, ion_zones, os.path.join(DIR_RESULT, make_name("Gamma1_zones", NAME_MODEL, window="full") + ".png"),
                                  title=make_title(r"$\Gamma_1$: ionization and convective zones", MODEL_LABEL,
                                                   xlim=drawn_range(None, m["x"])))

# ----------------------------------------------------------------
# STEP 3: Modes
# ----------------------------------------------------------------
banner("STEP 3: Modes")
# The modes are saved in a cache, so that a second run does not search them again.
cache = os.path.join(DIR_RESULT, f"modes_l_{L_VALUE}_H{MAX_HARMONIC}_tol_{BVP_TOL:g}.pkl")
if os.path.exists(cache):
    with open(cache, "rb") as f:
        results = pickle.load(f)
    cache_date = datetime.datetime.fromtimestamp(os.path.getmtime(cache))
    print(f"(modes loaded from CACHE {os.path.basename(cache)}, written {cache_date:%Y-%m-%d %H:%M}: {list(results)}."
          f" Delete it if the model or the solver changed)")
    with open(os.path.join(DIR_RESULT, "run_info.txt"), "a") as f:
        f.write(f"modes loaded from cache {os.path.basename(cache)} (written {cache_date:%Y-%m-%d %H:%M})\n")
else:
    results = find_modes(m, L_VALUE, MAX_HARMONIC, OMEGA2_HINT)
    with open(cache, "wb") as f:
        pickle.dump(results, f)

if "F" not in results:
    raise RuntimeError("F did not converge: revise OMEGA2_HINT / BVP_MAXNODES")

mode_F = results["F"]
print(f"solver grid: {mode_F['sol'].x.size} nodes | model grid: {m['x'].size} nodes | "
      f"identical: {np.array_equal(mode_F['sol'].x, m['x'])}")
period_F_days = 2 * np.pi / (np.sqrt(mode_F["omega2"]) * m["sigmadyn"]) / 86400        
print(f"F: hint {OMEGA2_HINT}   omega2 = {mode_F['omega2']:.8f}  P = {period_F_days:.6f} d  "
      f"nodes = {len(mode_F['nodes'])}  niter = {mode_F['sol'].niter}  rms = {mode_F['sol'].rms_residuals.max():.2e}")

# --- Independent cross-check: Dedalus, blind, paired by number of nodes ---
if dedalus_ok and DEDALUS_CHECK:
    ded = find_modes_dedalus(m, L_VALUE, MAX_HARMONIC, OMEGA2_HINT,
                             splits="auto", sizes=(64, 96),          
                             rtol=5e-3)
    table = compare_mode_dicts(results, ded)
    print("Cross-check Dedalus (blind) vs solve_bvp:")
    print(table)
    with open(os.path.join(DIR_RESULT, "cross_check_dedalus.txt"), "w") as f:
        f.write(table + "\n")
else:
    if not dedalus_ok:
        reason = f"Dedalus not available: {dedalus_error}"
    else:
        reason = "switched off (DEDALUS_CHECK = False)"
    print(f"Cross-check with Dedalus SKIPPED: {reason}")
    with open(os.path.join(DIR_RESULT, "run_info.txt"), "a") as f:
        f.write(f"Dedalus cross-check SKIPPED ({reason})\n")

# All the modes: save the eigenfunctions and their figures
for mode, r in results.items():
    print(f"  {mode:>3s}: omega2 = {r['omega2']:.8f}   nodes at x = {np.array2string(r['nodes'], precision=5)}")
    tag = f"{NAME_MODEL}_l_{L_VALUE}_{mode}"
    save_eigenfunctions(r["sol"], r["omega2"], os.path.join(DIR_RESULT, tag))
    if PLOTS:
        full = drawn_range(None, r["sol"].x)                       
        plot_eigenfunctions(r["sol"], r["omega2"], L_VALUE,
                            os.path.join(DIR_RESULT, make_name("Eigen_y", NAME_MODEL, mode=mode, window="full") + ".png"),
                            title=make_title(rf"Eigenfunctions $y_k$, $l = {L_VALUE}$", MODEL_LABEL,
                                             mode=mode, omega2=r["omega2"], xlim=full))
        plot_eigenfunctions(r["sol"], r["omega2"], L_VALUE,
                            os.path.join(DIR_RESULT, make_name("Eigen_dy", NAME_MODEL, mode=mode, window="full") + ".png"), deriv=True,
                            title=make_title(rf"Derivatives $dy_k/dx$, $l = {L_VALUE}$", MODEL_LABEL,
                                             mode=mode, omega2=r["omega2"], xlim=full))
        plot_xi_r_nodes(r["sol"], r["omega2"], m["Rstar"], r["nodes"],
                        os.path.join(DIR_RESULT, make_name("Nodes", NAME_MODEL, mode=mode, window="full") + ".png"),
                        title=make_title(rf"$y_1$ and $\xi_r$, {len(r['nodes'])} nodes", MODEL_LABEL,
                                         mode=mode, omega2=r["omega2"], xlim=full))
if PLOTS:
    for win, xlim in X_WINDOWS.items():
        plot_y1_all_modes(results, os.path.join(DIR_RESULT, make_name("y1_allmodes", NAME_MODEL, window=win) + ".png"),
                          zones=conv_zones, xlim=xlim,
                          title=make_title("$y_1$ of all the modes", MODEL_LABEL, xlim=drawn_range(xlim, m["x"])))

tests_modes = [check_node_count(results), check_orthogonality(results, m), check_surface_limit(results, m, L_VALUE)]
if "1H" in results:
    tests_modes.append(check_period_ratio(results, m, enforce=CHECK_P_RATIO))
for test in tests_modes:
    report(test, "modes")


# ----------------------------------------------------------------
# STEP 4: Variables on the solver grid, inertia, and the analysis window XLIM
# ----------------------------------------------------------------
banner("STEP 4: Variables on the solver grid")
inertias = {}                           
x_core = None
for x_start, x_end in conv_zones:
    if x_start < 0.01:
        x_core = x_end
        break

for mode, r in results.items():
    v = solver_grid_variables(m, r["sol"], r["omega2"], L_VALUE)
    report(check_solver_grid(m, v), f"{mode} grid identities")
    cut = suggest_cut(v, tag=mode)                     
    x_low = X_CUT_LOW if X_CUT_LOW is not None else cut["value"][0]
    x_high = X_CUT_SUP if X_CUT_SUP is not None else cut["value"][1]
    in_window = (v["x"] >= x_low) & (v["x"] <= x_high)

    report(compare_rhop_paths(v), f"{mode} rho' path (raw)")   
    v, noise_window, noise_envelope = maybe_smooth(v, mode, "solver", in_window)
    rhop_paths = compare_rhop_paths(v)
    report(rhop_paths, f"{mode} rho' path (final)")

    r["vars"] = v
    r["noise"] = noise_window
    r["noise_env"] = noise_envelope
    r["rhop_rec"] = rhop_paths["value"]
    r["cut"] = cut

    inertia, inertia_norm, cumulative_fraction = mode_inertia(v)
    f_core = np.interp(x_core, v["x"], cumulative_fraction) if x_core is not None else np.nan   
    inertias[mode] = dict(I=inertia, I_norm=inertia_norm, f_core=f_core)

    if PLOTS:
        plot_variables_grid(v, v["x"], os.path.join(DIR_RESULT, make_name("Variables", NAME_MODEL, grid="solver", mode=mode,
                                                                        window="full") + ".png"), zones=conv_zones,
                            title=make_title("Variables", MODEL_LABEL, mode=mode, omega2=r["omega2"],
                                             grid="solver", xlim=drawn_range(None, v["x"])))


spectrum_text = spectrum_report(results, m, inertias)
print(spectrum_text)
with open(os.path.join(DIR_RESULT, "spectrum.txt"), "w") as f:
    f.write(spectrum_text)
suggested_lows = []
suggested_highs = []
for mode, r in results.items():
    with open(os.path.join(DIR_RESULT, f"cut_report_{mode}.txt"), "w") as f:
        f.write(r["cut"]["detail"])                   
    suggested_lows.append(r["cut"]["value"][0])
    suggested_highs.append(r["cut"]["value"][1])
auto_low = max(suggested_lows)
auto_high = min(suggested_highs)

XLIM = (X_CUT_LOW if X_CUT_LOW is not None else auto_low,
        X_CUT_SUP if X_CUT_SUP is not None else auto_high)
print(f"[cut] x in [{XLIM[0]:.3g}, {XLIM[1]:.6g}]  (noise suggested [{auto_low:.3g}, {auto_high:.6g}])")

with open(os.path.join(DIR_RESULT, "run_info.txt"), "a") as f:
    f.write(f"\ncut: x in [{XLIM[0]:.6g}, {XLIM[1]:.6g}]  "
            f"(config: {X_CUT_LOW}, {X_CUT_SUP}; noise suggested: {auto_low:.6g}, {auto_high:.6g})\n")
    f.write(f"rho' method used: {RHOP_METHOD}   smoothing: {SMOOTH_DRHOP}  NOISE_MAX={NOISE_MAX}  alpha={SMOOTH_ALPHA}\n")
    for mode, r in results.items():
        smoothing_text = "smoothing recommended" if max(r["noise"], r["noise_env"]) > NOISE_MAX else "smoothing not needed"
        applied_text = "yes" if r["vars"]["_meta"].get("smoothed") else "no"
        f.write(f"  {mode:>3s}: omega2={r['omega2']:.8f}  rho' path recommended={r['rhop_rec']:8s}  "
                f"noise WS={r['noise']:.2e} env={r['noise_env']:.2e} -> {smoothing_text}; applied: {applied_text}\n")  



# ----------------------------------------------------------------
def top_term(shares, order, wanted_order):
    """
    The term with the largest share among the terms of one order (ORDER_1 or ORDER_2).
    """
    best_term, best_share = "—", 0.0
    for term, share in shares.items():
        if term == "_none" or order[term] != wanted_order:
            continue
        if best_term == "—" or share > best_share:
            best_term, best_share = term, share
    return best_term, best_share
# ----------------------------------------------------------------

# ----------------------------------------------------------------
# STEP 5: analysis per (grid, Am, mode, equation)
# ----------------------------------------------------------------
def run_one(eq, mode, Am, v, outdir, grid, variant="all", exclude=(), with_Gamma1p=False):
    """
    Analysis of one equation / mode / Am / variant on v. 
    Parameters
    ----------
    eq : str
        "Continuity", "Momentum" or "Energy".
    mode : str
        "F", "1H"...
    Am : float
        Amplitude.
    v : dict
        Output of solver_grid_variables (solver or model grid).
    outdir : str
        Folder of this combination.
    grid : str
        "solver" or "model" (only for the messages).
    variant : str, optional
        Name of the variant (config.VARIANTS): used in the file names and messages. Default "all".
    exclude : tuple of str, optional
        Terms to leave out (TERMS_EXCLUDE for the excluded_terms variants).
    with_Gamma1p : bool, optional
        True: Energy gets the 2 Gamma1' terms (the *_Gamma1p variants). Default False.

    Returns
    -------
    pack : dict
        x, omega2, terms, order, labels, ratio, sum_nl, sum_l and summary (the scalars that go to
        per_run_table.tsv and summary.txt) and the full tables of every term per region (for tables/,
        STEP 11): budgets {weight: {region: {term: fraction}}}, shares {region: {term: fraction of nodes}},
        orders {region: {term: compute_orders statistics}}.
    """
    tag = f"{eq}_{mode}_Am_{Am:g}_{variant}"                        
    run_path = os.path.join(outdir, tag)                            
    x = v["x"]
    omega2 = v["_meta"]["omega2"]
    Rstar = v["_meta"]["Rstar"]
    masks = region_masks(x, conv_zones, nonconv_zones, XLIM)        
    windows = region_windows(conv_zones, nonconv_zones, XLIM)       
    in_window = masks["WS"]
    print(f"\n--- {grid} | {tag} ---")

    # --- the terms (only the dimensionless ones, their order and their labels are used) ---
    _, t, _, _, order, labels, _ = build_terms_for_equation(eq, v=v, Am=Am, outdir=outdir, with_Gamma1p=with_Gamma1p)
    excluded = [term for term in t if term in exclude]            
    t = drop(t, exclude)
    order = drop(order, exclude)
    labels = drop(labels, exclude)
    keys = list(t)

    np.savetxt(f"{run_path}_terms_dimless.txt", np.column_stack([x] + list(t.values())),
               header="x " + " ".join(keys), fmt="%.8e")

    # --- noise of each term inside the window: INFORMATION (the ranking of this run).
    noise_terms = {}
    for term in keys:
        noise_terms[term] = local_noise(t[term][in_window])
    ranking = sorted(noise_terms.items(), key=lambda item: -item[1])   
    with open(f"{run_path}_noise_terms.txt", "w", encoding="utf-8") as f:
        f.write("Worst local noise of each term in the window (local_noise): INFORMATION only.\n"
                "The suggestion of TERMS_EXCLUDE is in noisy_terms.txt (STEP 9, meter osc, all modes and equations).\n")
        for term, term_noise in ranking:
            f.write(f"  {term:12s} {term_noise:.2e}\n")
    print("noisiest terms: " + ", ".join(f"{term}={term_noise:.1e}" for term, term_noise in ranking[:3]))

    def title(what, xlim=XLIM):
        """Title of the figures of this run (make_title); xlim = the range drawn (default: the window)."""
        return make_title(what, MODEL_LABEL, Am, variant, excluded, mode, omega2, eq, xlim=xlim, grid=grid)

    def figure_path(what, window=None):
        """Path of a figure of this run (make_name), in the folder of the run. window=None: the analysis window XLIM."""
        return os.path.join(outdir, make_name(what, NAME_MODEL, Am, variant, grid, mode, window, eq) + ".png")

    lin_test = check_linear_residual(dict(terms=t, order=order), in_window, x=x)
    report(lin_test, tag)

    # 1) PP (point by point): dominance node by node, every region 
    dom_reg = dominance_by_region(t, order, masks)
    with open(f"{run_path}_dominance.txt", "w", encoding="utf-8") as f:
        for region, region_dominance in dom_reg.items():
            text = shares_report(region_dominance["shares"], order, region_dominance["n"],
                                 f"PP (point by point) — {tag} — {region}", region_dominance["lin"], region_dominance["nl"])
            f.write(text)
            print(text)
    entropy = dominance_entropy(dom_reg["WS"]["shares"], len(keys))
    print(f"Entropy (WS) = {entropy:.3f}  -> {interpret_entropy(entropy)}")
    if PLOTS:
        dominance_WS = dom_reg["WS"]["dom"]
        plot_dominance_scatter(dominance_WS, x[in_window], keys, order, figure_path("PP_scatter"), zones=conv_zones,
                               title=title("PP, dominant term"))
        plot_dominance_strips(dominance_WS, x[in_window], keys, figure_path("PP_strips"), zones=conv_zones,
                              title=title("PP, dominant term and order"))
        plot_dominance_strips(dominance_WS, x[in_window], keys, figure_path("PP_strips", window="zoom"), zones=conv_zones,
                              title=title("PP, dominant term and order", xlim=X_ZOOM), xlim=X_ZOOM)
        plot_shares_bar(dom_reg["WS"]["shares"], order, figure_path("PP_bars_WS"), title=title("PP, WS"),
                        ylabel="PP: % of nodes won")

    # 2) IB (integrated budgets), every region (screen: only shell)
    budgets = {}
    with open(f"{run_path}_budgets.txt", "w", encoding="utf-8") as f:
        for weight in ("shell", "mass", "uniform"):
            budgets[weight] = budgets_by_region(t, x, 1.0, windows, weight=weight, rho=v["rho0_norm"])
            for region, fractions in budgets[weight].items():
                linear_share = sum(share for term, share in fractions.items() if order[term] == ORDER_1)
                text = shares_report(fractions, order, title=f"IB ({weight}) — {tag} — {region}",
                                     linear_total=linear_share, nonlinear_total=1 - linear_share)
                f.write(text)
                if weight == "shell":
                    print(text)
                if PLOTS:
                    plot_shares_bar(fractions, order, figure_path(f"IB_{weight}_{region}"),
                                    title=title(rf"IB$_{{\rm {weight}}}$, {region}"), ylabel="IB: % of the integrated budget")

    # 3) OoM (orders of magnitude) + percentiles (screen: only WS)
    orders_by_region = {}
    with open(f"{run_path}_orders.txt", "w", encoding="utf-8") as f:
        for region, mask in masks.items():
            if mask.any():
                orders = compute_orders(t, mask)
                orders_by_region[region] = orders
                text = orders_report(orders, dominant_by_order(orders, order), order, int(mask.sum()), x.size,
                                     f"OoM (orders of magnitude) — {tag} — {region}")
                f.write(text)
                if region == "WS":
                    print(text)

    # 4) transitions (file only)
    profiles = {"rho0": v["rho0"][in_window], "p0": v["p0"][in_window], "T0": v["T0"][in_window]}
    trans = dominance_transitions(pointwise_dominance(t, order, in_window), x[in_window], profiles,
                                  build_regions(x, conv_zones, nonconv_zones))
    with open(f"{run_path}_transitions.txt", "w", encoding="utf-8") as f:
        f.write(transitions_report(trans, f"Transitions — {tag} (inside the window x in [{XLIM[0]:g}, {XLIM[1]:g}])"))

    # 5) correlation (file + figure)
    corr = terms_correlation(t, in_window)
    np.savetxt(f"{run_path}_corr.txt", corr, fmt="%.6f", header=" ".join(keys))
    if PLOTS:
        plot_correlation(corr, keys, figure_path("Correlation"), title=title("Correlation"))

    # 6) sums and NL/L ratio (file only)
    ratio = local_ratio_nl_l(t, order)
    sum_nl = sum_by_order(t, order, ORDER_2)
    sum_l = sum_by_order(t, order, ORDER_1)
    am_crit = critical_amplitude(ratio, Am)
    regions_nl, ratio_clean = nl_regions(ratio, x, XLIM)
    np.savetxt(f"{run_path}_sums_ratio.txt", np.column_stack([x, sum_l, sum_nl, ratio, ratio_clean, am_crit]),
               header="x sum_L sum_NL ratio ratio_clean Am_crit\n"
                      "sum_L, sum_NL: ALGEBRAIC sums (sum_L ~ 0: the linear residual); "
                      "ratio = local ratio sum|T_NL| / sum|T_L| (NaN where sum|T_L| = 0), NOT sum_NL / sum_L; "
                      "ratio_clean = ratio inside the window XLIM, NaN outside; Am_crit = Am / ratio (inf where ratio <= 0)",
               fmt="%.10e")
    if PLOTS:
        for win, xlim in X_WINDOWS.items():
            plot_terms_log(t, order, x, omega2, figure_path("Terms", window=win), zones=conv_zones, labels=labels,
                           title=title("Terms", xlim=drawn_range(xlim, x)), xlim=xlim)
            plot_terms(t, x, Rstar, omega2, outdir, zones=conv_zones, labels=labels, xlim=xlim,
                       name_prefix=make_name("Term", NAME_MODEL, Am, variant, grid, mode, win, eq),
                       title_info=dict(model=MODEL_LABEL, Am=Am, variant=variant, excluded=excluded, mode=mode,
                                       omega2=omega2, eq=eq, xlim=drawn_range(xlim, x), grid=grid))
        plot_nl_ratio({eq: ratio}, x, figure_path("LocalRatio", window="full"), zones=conv_zones, regions=regions_nl,
                      title=title("Local ratio", xlim=drawn_range(None, x)))

    # ---------- summary: dominant L and NL per metric, in every region ----------
    x_first_nl = regions_nl[0][0] if regions_nl else np.nan       
    summary = dict(model=NAME_MODEL, mass_msun=float(m["Mstar"] / m["const"]["MSUN"]),
                   omega2=omega2, lin_resid=lin_test["value"], n_transitions=len(trans),
                   x_first_nl=x_first_nl,
                   am_crit_min=float(np.nanmin(am_crit[in_window])),
                   noisiest_term=ranking[0][0], noisiest_noise=float(ranking[0][1]))  
    am_crit_in_window = am_crit[in_window]
    if not np.any(np.isfinite(am_crit_in_window)):       
        summary["am_crit_x"] = np.nan                    
    else:
        summary["am_crit_x"] = float(x[in_window][np.nanargmin(am_crit_in_window)]) 
    for region in dom_reg:                      
        orders = orders_by_region[region]       
        dominant = dominant_by_order(orders, order)
        summary[f"{region}_orders_L"] = dominant["term_1"]        
        summary[f"{region}_orders_L_val"] = dominant["val_1"]
        summary[f"{region}_orders_NL"] = dominant["term_2"]
        summary[f"{region}_orders_NL_val"] = dominant["val_2"]

        # percentiles of the leading terms 
        for term_key, order_label in ((dominant["term_1"], "L"), (dominant["term_2"], "NL")):
            for percentile in ("p5", "p50", "p95"):
                summary[f"{region}_orders_{order_label}_{percentile}"] = (orders[term_key][percentile]
                                                                          if term_key is not None else np.nan)

        for wanted_order, order_label in ((ORDER_1, "L"), (ORDER_2, "NL")):
            term, share = top_term(dom_reg[region]["shares"], order, wanted_order)
            summary[f"{region}_nbn_{order_label}"] = term                    
            summary[f"{region}_nbn_{order_label}_pct"] = 100 * share
            if region in budgets["shell"]:
                term, share = top_term(budgets["shell"][region], order, wanted_order)
            else:
                term, share = "—", np.nan
            summary[f"{region}_ib_{order_label}"] = term                    
            summary[f"{region}_ib_{order_label}_pct"] = 100 * share
        for weight, column in [("shell", "ib"), ("mass", "ibmass"), ("uniform", "ibuni")]:
            if region in budgets[weight]:
                linear_total = 0.0
                nonlinear_total = 0.0
                for term, share in budgets[weight][region].items():
                    if order[term] == ORDER_1:
                        linear_total = linear_total + share          
                    elif order[term] == ORDER_2:
                        nonlinear_total = nonlinear_total + share    
                summary[f"{region}_{column}_L_total_pct"] = 100 * linear_total
                summary[f"{region}_{column}_NL_total_pct"] = 100 * nonlinear_total
            else:
                summary[f"{region}_{column}_L_total_pct"] = np.nan
                summary[f"{region}_{column}_NL_total_pct"] = np.nan
    shares_by_region = {}                      
    for region in dom_reg:
        shares_by_region[region] = dom_reg[region]["shares"]
    return dict(x=x, omega2=omega2, terms=t, order=order, labels=labels, excluded=excluded, ratio=ratio, sum_nl=sum_nl, sum_l=sum_l,
                summary=summary, budgets=budgets, shares=shares_by_region, orders=orders_by_region)
    

# ----------------------------------------------------------------
# STEPS 5 and 6: the analysis on the solver grid (5) and on the model grid (6).
# ----------------------------------------------------------------
packs = {}
for grid in ("solver", "model"):                                  
    num_step = 5 if grid == "solver" else 6
    banner(f"STEP {num_step}: Analysis on the {grid} grid")
    os.makedirs(os.path.join(DIR_RESULT, grid), exist_ok=True)   
    for mode, r in results.items():                               
        if grid == "solver":
            v = r["vars"]
        else:
            v = solver_grid_variables(m, r["sol"], r["omega2"], L_VALUE, x_grid=m["x"])
            in_window = (v["x"] >= XLIM[0]) & (v["x"] <= XLIM[1])
            v, _, _ = maybe_smooth(v, mode, "model", in_window)
            r["vars_model"] = v                                   

        np.savetxt(os.path.join(DIR_RESULT, grid, f"rhop_Poisson_vs_Unno_{mode}_{grid}.txt"),
                   np.column_stack([v["x"], v["rhop_poisson"], v["rhop_unno"],
                                    rel_residual(v["rhop_poisson"], v["rhop_unno"]),
                                    np.isin(v["x"], m["x"])]),
                   header="x rhop_poisson rhop_unno resid on_model_grid(1=yes,0=no)\n"
                          "resid = rel_residual(P, U) = |P-U|/max|U| (same as the figure); "
                          "normalized eigenfunctions (y1 = 1 at the last node of the grid)",
                   fmt="%.10e")

        if PLOTS:
            plot_compare_residual(v["rhop_poisson"], v["rhop_unno"], v["x"],
                                  os.path.join(DIR_RESULT, grid, make_name("rhop_Poisson_vs_Unno", NAME_MODEL, grid=grid, mode=mode,
                                                                         window="full") + ".png"),
                                  labels=(r"$\rho'_{\rm Poisson}$", r"$\rho'_{\rm Unno}$"),
                                  omega2=r["omega2"], zones=conv_zones, x_model=m["x"],
                                  title=make_title(r"$\rho'_{\rm Poisson}$ vs $\rho'_{\rm Unno}$", MODEL_LABEL, mode=mode,
                                                   omega2=r["omega2"], grid=grid, xlim=drawn_range(None, v["x"])))
        for Am in AM_LIST:                                        
            for variant, excl, with_G1p in VARIANTS:             
                for eq in EQUATIONS:                             
                    outdir = os.path.join(DIR_RESULT, grid, f"Am_{Am:g}", variant, f"Mode_{mode}", eq)
                    os.makedirs(outdir, exist_ok=True)
                    packs[(grid, variant, Am, mode, eq)] = run_one(eq, mode, Am, v, outdir, grid, variant=variant,
                                                                   exclude=excl, with_Gamma1p=with_G1p)
                if PLOTS and len(EQUATIONS) == 3:
                    mode_dir = os.path.dirname(outdir)            
                    def path_variant(what, window, eq="3eq"):
                        if eq == "3eq":
                            folder = mode_dir
                        else:
                            folder = os.path.join(mode_dir, eq)
                        return os.path.join(folder, make_name(what, NAME_MODEL, Am, variant, grid, mode, window, eq) + ".png")


                    excluded_3eq = []
                    for e in EQUATIONS:
                        excluded_3eq = excluded_3eq + packs[(grid, variant, Am, mode, e)]["excluded"]
                    all_eqs = ", ".join(EQUATIONS)                 #

                    def title_3eq(what, xlim):
                        return make_title(what, MODEL_LABEL, Am, variant, excluded_3eq, mode, r["omega2"], all_eqs,
                                          xlim=drawn_range(xlim, v["x"]), grid=grid)
                    families = {}
                    ratios = {}
                    for e in EQUATIONS:
                        pack = packs[(grid, variant, Am, mode, e)]
                        families[e.lower()] = (pack["terms"], pack["order"], pack["labels"])
                        ratios[e] = pack["ratio"]
                    for win, xlim in X_WINDOWS.items():            # full, zoom, env
                        plot_all_nonlinear_terms(families, v["x"], r["omega2"],
                                                 path_variant("NLterms", win),
                                                 zones=conv_zones, xlim=xlim, title=title_3eq("Nonlinear terms", xlim))
                        plot_nl_ratio(ratios, v["x"],
                                      path_variant("LocalRatio", win),
                                      zones=conv_zones, xlim=xlim, title=title_3eq("Local ratio", xlim))
                                        # NL/L of the 3 equations, two-panel thesis format (one figure per variant)
                    curves = []
                    for e in EQUATIONS:
                        curves.append((np.where(ratios[e] > 0, ratios[e], np.nan), EQ_COLORS[e], "-", e))
                    plot_two_panel(curves, v["x"],
                                   path_variant("LocalRatio", "fullzoom"),
                                   zones=conv_zones, hline=1, ylabel=r"$\Sigma|T_{2nd}|/\Sigma|T_{1st}|$",
                                   title=title_3eq("Local ratio", None), robust_ylim=True)
                                      
                    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]   
                    for e in EQUATIONS:
                        pack = packs[(grid, variant, Am, mode, e)]
                        texts = legend_labels(list(pack["terms"]), pack["order"], pack["labels"])   
                        curves = []
                        for i, term in enumerate(pack["terms"]):
                            linestyle = "--" if pack["order"][term] == ORDER_2 else "-"
                            curves.append((_log10_or_nan(pack["terms"][term]),
                                           cycle[i % len(cycle)], linestyle, texts[term]))
                        plot_two_panel(curves, v["x"],
                                       path_variant("Terms", "fullzoom", eq=e),   
                                       zones=conv_zones, yscale="linear", ylabel=r"$\log_{10}|T_i|$",
                                       title=make_title("Terms", MODEL_LABEL, Am, variant, pack["excluded"], mode,
                                                        pack["omega2"], e, xlim=drawn_range(None, v["x"]), grid=grid),
                                       robust_ylim=True)
                    curves = []
                    for e in EQUATIONS:
                        pack = packs[(grid, variant, Am, mode, e)]
                        keys_nl = [term for term in pack["terms"] if pack["order"][term] == ORDER_2]
                        for i, term in enumerate(keys_nl):
                            curves.append((_log10_or_nan(pack["terms"][term]), family_color(e.lower(), i, len(keys_nl)),
                                           LINESTYLE_BY_FAMILY[e.lower()], pack["labels"].get(term, term)))  
                    plot_two_panel(curves, v["x"],
                                   path_variant("NLterms", "fullzoom"),  
                                   zones=conv_zones, yscale="linear", ylabel=r"$\log_{10}|T_i|$",
                                   title=title_3eq("Nonlinear terms", None), robust_ylim=True)
                    families_3eq = {}
                    for e in EQUATIONS:
                        pack = packs[(grid, variant, Am, mode, e)]
                        families_3eq[e] = (pack["terms"], pack["order"], pack["labels"])
                    plot_terms_3eq(families_3eq, v["x"], path_variant("Terms", "fullzoom"),
                                   zones=conv_zones, title=title_3eq("Terms", None))

                
                    plot_ratio_gamma1(ratios, v["x"], v["Gamma10"], path_variant("LocalRatio_Gamma1", "fullzoom"),
                                      zones_conv=conv_zones, zones_ion=ion_zones,
                                      title=title_3eq(r"Local ratio and $\Gamma_1$", None))

            if PLOTS and len(EQUATIONS) == 3:
                for variant_all, variant_excluded in (("all", "excluded_terms"), ("all_Gamma1p", "excluded_terms_Gamma1p")):
                    if variant_all not in VARIANT_NAMES or variant_excluded not in VARIANT_NAMES:
                        continue                                  
                    curves = []
                    excluded_3eq = []                             
                    for e in EQUATIONS:
                        excluded_3eq = excluded_3eq + packs[(grid, variant_excluded, Am, mode, e)]["excluded"]
                        ratio_all = packs[(grid, variant_all, Am, mode, e)]["ratio"]
                        curves.append((np.where(ratio_all > 0, ratio_all, np.nan), EQ_COLORS[e], "-", f"{e} (all)"))
                        ratio_excluded = packs[(grid, variant_excluded, Am, mode, e)]["ratio"]
                        if not np.allclose(ratio_excluded, ratio_all, equal_nan=True):   
                            curves.append((np.where(ratio_excluded > 0, ratio_excluded, np.nan), EQ_COLORS[e], "--",
                                           rf"{e} (no $\partial\hat\rho'/\partial\hat r$)"))
                    plot_two_panel(curves, v["x"],
                                   os.path.join(DIR_RESULT, grid, f"Am_{Am:g}",          
                                                make_name("LocalRatio", NAME_MODEL, Am, f"{variant_all}_vs_{variant_excluded}",
                                                          grid, mode, "fullzoom", "3eq") + ".png"),
                                   zones=conv_zones, hline=1,
                                   ylabel=r"$\Sigma|T_{2nd}|/\Sigma|T_{1st}|$",
                                   title=make_title("Local ratio", MODEL_LABEL, Am,
                                                    f"{variant_title(variant_all)} vs {variant_title(variant_excluded, excluded_3eq)}",
                                                    mode=mode, omega2=r["omega2"], eq=", ".join(EQUATIONS),
                                                    xlim=drawn_range(None, v["x"]), grid=grid))
    if PLOTS:
        for Am in AM_LIST:
            for variant in VARIANT_NAMES:
                ratios_by_mode = {}                               
                for mode in results:
                    ratios_of_mode = {}
                    for e in EQUATIONS:
                        ratios_of_mode[e] = packs[(grid, variant, Am, mode, e)]["ratio"]
                    ratios_by_mode[mode] = (packs[(grid, variant, Am, mode, EQUATIONS[0])]["x"], ratios_of_mode)
                excluded_3eq = []                                  
                for e in EQUATIONS:
                    excluded_3eq = excluded_3eq + packs[(grid, variant, Am, list(results)[0], e)]["excluded"]
                plot_ratio_all_modes(ratios_by_mode,
                                     os.path.join(DIR_RESULT, grid, f"Am_{Am:g}", variant,
                                                  make_name("LocalRatio", NAME_MODEL, Am, variant, grid, "allmodes",
                                                            "fullzoom", "3eq") + ".png"),
                                     zones=conv_zones,
                                     title=make_title("Local ratio", MODEL_LABEL, Am, variant, excluded_3eq,
                                                      mode=", ".join(results), eq=", ".join(EQUATIONS), grid=grid))

# ----------------------------------------------------------------
# STEP 7: NL corrections delta omega2 and delta y (see delta_eigenfunctions.py)
#   Only the NL terms of Momentum, WITH the term in A (MIId and MIIId carry omega2, so they also change
#   when omega2 changes):
#     (1) projection  delta_omega2_motion_A   numerator AND denominator inside the window XLIM
#     (2) Newton      newton_step_motion_A    delta omega2 and delta y; its inertia covers the whole star,
#                                             so it agrees with (1) only to ~2e-3 (see its docstring)
#   Momentum has neither Gamma1' nor d(rho')/dr terms: the result is the SAME in every variant, so it is
#   computed ONCE per mode and Am, with the terms of variant "all", on the solver grid (Newton solves on sol.x).
#   Window: XLIM, the same as the whole analysis (decision 06-10-2026).
#   A DIAGNOSTIC of the size of the NL terms, not the corrected frequency (ATTENTION note of delta_eigenfunctions.py).
# ----------------------------------------------------------------
banner("STEP 7: delta omega2 (NL corrections, Momentum with the term in A)")
lines_d = []                                       # the text of delta_omega2.txt
rows_d = []                                        # the rows of delta_summary.txt

if "Momentum" not in EQUATIONS or "all" not in VARIANT_NAMES:
    print("STEP 7 skipped: it needs 'Momentum' in EQUATIONS and the variant 'all' in config.VARIANTS")
else:
    for mode, r in results.items():
        omega2_mode = r["omega2"]
        for Am in AM_LIST:
            terms_momentum = packs[("solver", "all", Am, mode, "Momentum")]["terms"]   # dimensionless Momentum terms, solver grid

            # (1) projection and (2) Newton, both with the term in A
            delta_momentum = delta_omega2_motion_A(r["vars"], terms_momentum, window=XLIM)
            newton_momentum = newton_step_motion_A(m, r["sol"], r["vars"], terms_momentum, window=XLIM)

            # frequency and period: omega2 + delta is an UPPER BOUND of the NL effect, not a corrected frequency
            dnu = delta_nu_uHz(delta_momentum, omega2_mode, m["sigmadyn"])                       # microHz
            P0 = 2 * np.pi / (np.sqrt(omega2_mode) * m["sigmadyn"]) / 86400                       # period of the mode, days
            P1 = 2 * np.pi / (np.sqrt(omega2_mode + delta_momentum) * m["sigmadyn"]) / 86400      # period with omega2 + delta, days
            parts_dy = []                                                                         # size of each delta y_k against y_k
            for i in range(4):
                rel = np.max(np.abs(newton_momentum["delta_y"][i])) / np.max(np.abs(r["sol"].y[i]))
                parts_dy.append(f"dy{i + 1}={rel:.1e}")
            dy_rel = "  ".join(parts_dy)
            diff_newton = abs(newton_momentum["delta_omega2"] / delta_momentum - 1)              # Newton against the projection

            lines_d.append(f"{mode:>3s} Am={Am:g}: omega2={omega2_mode:.6f}  omega2+delta={omega2_mode + delta_momentum:.6f}  "
                           f"P={P0:.6f}->{P1:.6f} d  (upper bound of the NL effect, NOT a corrected period)")
            lines_d.append(f"    (1) projection: delta_omega2={delta_momentum:.3e}  delta/omega2={delta_momentum / omega2_mode:.3e}  "
                           f"dnu={dnu:+.4f} uHz")
            lines_d.append(f"    (2) Newton:     delta_omega2={newton_momentum['delta_omega2']:.3e}  diff vs (1)={diff_newton:.1e}  "
                           f"success={newton_momentum['success']}  |  {dy_rel}")
            lines_d.append(detectability(dnu, k=2.5))

            np.savetxt(os.path.join(DIR_RESULT, f"delta_y_{mode}_Am_{Am:g}.txt"),
                       np.column_stack([r["sol"].x, newton_momentum["delta_y"].T]),
                       header="x dy1 dy2 dy3 dy4   Newton with the term in A (newton_step_motion_A), source = NL terms of Momentum",
                       fmt="%.8e")
            if PLOTS:
                for win, xlim in X_WINDOWS.items():
                    plot_delta_y(r["sol"], newton_momentum["delta_y"], omega2_mode, newton_momentum["delta_omega2"],
                                 os.path.join(DIR_RESULT, make_name("deltay", NAME_MODEL, Am, None, "solver", mode, win,
                                                                    "Momentum") + ".png"), zones=conv_zones, xlim=xlim,
                                 title=make_title(rf"$\delta y$ (Newton, with A), $\delta\omega^2$ = {newton_momentum['delta_omega2']:.3e}",
                                                  MODEL_LABEL, Am, mode=mode, omega2=omega2_mode, eq="Momentum",
                                                  xlim=drawn_range(xlim, r["sol"].x), grid="solver"))

            rows_d.append(dict(model=NAME_MODEL, mode=mode, Am=Am, omega2=omega2_mode, projection=delta_momentum,
                               newton=newton_momentum["delta_omega2"], rel=delta_momentum / omega2_mode, dnu_uHz=dnu))

if lines_d:
    print("\n".join(lines_d))
    with open(os.path.join(DIR_RESULT, "delta_omega2.txt"), "w", encoding="utf-8") as f:
        f.write(f"NL corrections (convention |e^{{i sigma t}}| = 1: an upper bound). Window x in [{XLIM[0]:g}, {XLIM[1]:g}] "
                "(XLIM, the same as the whole analysis).\n"
                "Only the NL terms of Momentum, with the term in A (the same in every variant): (1) projection, numerator\n"
                "and denominator in the window; (2) Newton, inertia of the whole star. They must agree to ~2e-3.\n"
                + "\n".join(lines_d) + "\n")
if rows_d:
    with open(os.path.join(DIR_RESULT, "delta_summary.txt"), "w", encoding="utf-8") as f:
        keys = list(rows_d[0])
        f.write(" ".join(f"{k:>12s}" for k in keys) + "\n")
        for row in rows_d:
            cells = []
            for k in keys:
                if isinstance(row[k], float):
                    cells.append(f"{row[k]:>12.4e}")
                else:
                    cells.append(f"{str(row[k]):>12s}")
            f.write(" ".join(cells) + "\n")

# ----------------------------------------------------------------
# STEP 8: grid independence (solver vs model) and exclusion identity (all vs excluded_terms)
# ----------------------------------------------------------------
banner("STEP 8: Grid independence (solver vs model) and exclusion identity")
grid_tests = []
excl_tests = []
for (grid, variant, Am, mode, eq), pack in packs.items():
    if grid == "solver":                                                 
        test = check_grid_independence(pack, packs[("model", variant, Am, mode, eq)])
        test["ctx"] = f"{variant} {mode} {eq} Am={Am:g}"
        report(test, test["ctx"])
        grid_tests.append(test)
    if variant in ("all", "all_Gamma1p"):                                 
        partner_variant = variant.replace("all", "excluded_terms")       
        if partner_variant not in VARIANT_NAMES:
            continue                                                      
        masks_ws = region_masks(pack["x"], conv_zones, nonconv_zones, XLIM)["WS"]
        test = check_exclusion_identity(pack, packs[(grid, partner_variant, Am, mode, eq)], TERMS_EXCLUDE, masks_ws)
        test["ctx"] = f"{grid} {variant} {mode} {eq} Am={Am:g}"
        report(test, test["ctx"])
        excl_tests.append(test)

# ----------------------------------------------------------------
# STEP 9: noisy terms: a suggestion of TERMS_EXCLUDE for the next run
# ----------------------------------------------------------------
banner("STEP 9: Noisy terms (suggestion of TERMS_EXCLUDE)")
if "all" not in VARIANT_NAMES:
    print("  STEP 9 skipped: it needs the variant 'all' (every term) in config.VARIANTS")
else:
    worst_osc = {}                                                    
    for mode in results:
        for eq in EQUATIONS:
            pack = packs[("solver", "all", AM_LIST[0], mode, eq)]    
            in_window_pack = (pack["x"] >= XLIM[0]) & (pack["x"] <= XLIM[1])  
            for term, osc, x_osc in noisy_terms(pack["terms"], pack["x"], in_window_pack):
                if term not in worst_osc or osc > worst_osc[term][0]:
                    worst_osc[term] = (osc, x_osc, mode, eq)

    noisy = sorted(term for term in worst_osc if worst_osc[term][0] > OSC_TERM_MAX)
    suggested = set(noisy) | {term[:-1] for term in noisy if term.endswith("d")}   


    def as_python_set(terms):
        if not terms:
            return "set()"
        return "{" + ", ".join(f'"{term}"' for term in sorted(terms)) + "}"


    lines = [f"Noisy terms: worst box-oscillation (osc, same meter as cut_report) in x in [{XLIM[0]:.3g}, {XLIM[1]:.3g}]",
             f"solver grid, variant 'all', threshold osc > {OSC_TERM_MAX}",
             f"  {'term':<12}{'osc':>6}{'x':>8}  {'mode':<5}equation"]
    for term, (osc, x_osc, mode, eq) in sorted(worst_osc.items(), key=lambda item: -item[1][0]):  
        flag = "  <-- noisy" if osc > OSC_TERM_MAX else ""
        lines.append(f"  {term:<12}{osc:6.2f}{x_osc:8.3f}  {mode:<5}{eq}{flag}")
    lines.append("")
    lines.append("Suggested for the next run (config.py):")
    lines.append("TERMS_EXCLUDE = " + as_python_set(suggested))
    if suggested == set(TERMS_EXCLUDE):
        lines.append("(same as the current TERMS_EXCLUDE)")
    else:
        lines.append("(current TERMS_EXCLUDE = " + as_python_set(TERMS_EXCLUDE) + ")")
    text_noisy = "\n".join(lines)
    print(text_noisy)
    with open(os.path.join(DIR_RESULT, "noisy_terms.txt"), "w") as f:
        f.write(text_noisy + "\n")
# ----------------------------------------------------------------
# STEP 10: summary of the run
# ----------------------------------------------------------------
banner("STEP 10: Summary")


def verdict(passed):
    """passed=True -> OK, None -> INFO, False -> FAIL."""
    if passed:
        return "OK"
    elif passed is None:
        return "INFO"
    else:
        return "FAIL"


CAPTIONS = {
    "MODE TESTS":
        "# Health checks of the linear modes: node count (mode n must have exactly n nodes),\n"
        "# orthogonality (<xi_i,xi_j> ~ identity; value = worst off-diagonal, stable vs quadrature),\n"
        "# and P(1H)/P(F) (range calibrated on HADS -> reported as INFO for other star types).\n",
    "SPECTRUM":
        "# One line per mode: dimensionless omega2 (units GM/R^3), period, frequency, period ratio\n"
        "# to F, normalized inertia I/(MR^2), and f_core = fraction of inertia below the core boundary.\n",
    "GRID INDEPENDENCE":
        "# Same analysis on solver vs model grid, for EVERY variant: a FAIL only in 'all'/'all_Gamma1p'\n"
        "# (with the drho'/dr terms) and not in 'excluded_terms*' points to those terms.\n"
        "# Pointwise values are grid-independent by construction (chain rule); this test checks what\n"
        "# CAN depend on the grid: integrated and counted quantities. Three pieces per line:\n"
        "#   budget NL rel diff : relative difference between grids of the shell-budget share of the\n"
        "#                        DOMINANT NL term, in EVERY region (WS, CZ_n, NCZ_n, CZ_all...).\n"
        "#                        value (left, vs threshold 0.05) = the worst of these.\n"
        "#   PP NL diff (% pts) : difference, in percentage points, of the node share won by the\n"
        "#                        dominant NL term, in every region -> checks the dominance RANKING,\n"
        "#                        not amplitudes.\n"
        "#   NL/L=1 at x=a/b    : position of the first NL/L>1 crossing on each grid (Δ = |a-b|).\n"
        "#                        nan/nan = the ratio never reaches 1 on either grid; that agreement\n"
        "#                        is itself a pass.\n"
        "# [INFO] nan = no region with a finite NL budget in BOTH grids: nothing was compared\n"
        "#        (neither a pass nor a fail; it was a silent OK with value 0 before 08-11-2026).\n",
    "EXCLUSION IDENTITY":
        "# Bookkeeping check between each 'all' variant and its 'excluded_terms' one: removing a set of terms must\n"
        "# change the NL/L ratio by EXACTLY the |T| of the removed terms. value = max deviation from\n"
        "# that identity over all nodes (~1e-16 = machine precision = exact; threshold 1e-9).\n"
        "# Momentum excludes nothing -> value and shares are 0 EXACT (negative control of the test).\n"
        "# detail = weight of the EXCLUDED drho'/dr terms in the total NL budget Sigma|T_2nd|:\n"
        "#   median = typical weight across nodes; max = worst single node (1.000 = there the kept\n"
        "#   NL terms cross zero and the excluded ones are the entire NL sum: geometry, not pathology).\n"
        "# It measures the IMPORTANCE of the excluded terms, not robustness: a large median means any\n"
        "# NL statement for that equation must be quoted per variant. Reported once per grid.\n",
    "PER-RUN TABLE (readable)":
        "# One block per (grid, variant, Am, mode, equation); machine-readable copy in per_run_table.tsv.\n"
        "# Per region (WS = whole window, CZ_n = convective zones, NCZ_n = the others) and per metric,\n"
        "# the dominant linear and NL term with its value:\n"
        "#   OoM      = orders of magnitude: mean log10|T| (dex); L minus NL = the 'linearity gap'.\n"
        "#   PP       = point by point: % of nodes where the term is the largest of ALL terms (tournament:\n"
        "#              a term can contribute everywhere and still score 0 if it never ranks first).\n"
        "#   IB_shell = integrated budget: % of the shell budget (this one IS contribution, never exactly 0).\n"
        "#   IB_tot / IBm_tot / IBu_tot = total % of ALL the L and ALL the NL terms in the budget\n"
        "#              with weight shell (volume), mass, uniform (radius). Column names in\n"
        "#              per_run_table.tsv keep the short names: orders = OoM, nbn = PP, ib = IB.\n"
        "#   The noisiest term of each run and its relative noise are in per_run_table.tsv\n"
        "#   (noisiest_term, noisiest_noise); the full ranking in <run>_noise_terms.txt; THE suggestion\n"
        "#   of TERMS_EXCLUDE in noisy_terms.txt.\n"
        "# 'other:' line: lin_resid = worst relative residual of the linearized equation (machine\n"
        "# precision on the model grid; interpolation-limited on the solver grid, read as INFO there;\n"
        "# for Energy with rho' Unno it is zero BY CONSTRUCTION); x_first_NL>L = first SUSTAINED\n"
        "# region with NL/L>1 (isolated nodes do not count, so it can be nan even when\n"
        "# Am_crit_min < Am); Am_crit_min = amplitude at which NL/L=1 at the single worst node;\n"
        "# transitions = changes of the ORDER (1st <-> 2nd) of the dominant term along x, inside the\n"
        "# window (noise can make it flip several times in a row: many close transitions = noise).\n",
}


def section(f, title):
    """Write the section title followed by its caption."""
    f.write(f"\n{title}\n{CAPTIONS[title]}")

c = m["const"]
with open(os.path.join(DIR_RESULT, "summary.txt"), "w", encoding="utf-8") as f:
    f.write("=" * 100 + "\n")
    f.write(f"RUN {NAME_MODEL}  ({MODEL_CODE})   {datetime.datetime.now():%Y-%m-%d %H:%M}\n")
    f.write(f"profile : {PROFILE}\n")
    f.write(f"results : {DIR_RESULT}\n")
    f.write(f"star    : M={m['Mstar'] / c['MSUN']:.3f} Msun  R={m['Rstar'] / c['RSUN']:.3f} Rsun  "
            f"Teff={h.get('Teff', np.nan):.0f} K  Xc={h.get('XC', np.nan):.4f}  L={h.get('Lum_Lsun', np.nan):.3f} Lsun\n")
    f.write(f"run     : xlim={XLIM}  rhop={RHOP_METHOD}  smooth={SMOOTH_DRHOP}  Am={AM_LIST}  "
            f"omega2_hint={OMEGA2_HINT}  FAST_CHECK={FAST_CHECK}\n")
    f.write(f"contains: grids=('solver','model')  variants={VARIANT_NAMES}  eqs={EQUATIONS}  "
            f"modes={list(results)}  ->  {len(packs)} runs  (machine-readable copy: per_run_table.tsv)\n")
    f.write("=" * 100 + "\n")

    section(f, "MODE TESTS")
    for test in tests_modes:
        f.write(f"  [{verdict(test['passed'])}] {test['name']}: {test['value']}  {test['detail']}\n")

    section(f, "SPECTRUM")
    f.write(spectrum_report(results, m, inertias))

    section(f, "GRID INDEPENDENCE")
    for test in grid_tests:
        f.write(f"  [{verdict(test['passed'])}] {test['ctx']}: {test['value']:.3e}  {test['detail']}\n")

    section(f, "EXCLUSION IDENTITY")
    for test in excl_tests:
        f.write(f"  [{verdict(test['passed'])}] {test['ctx']}: {test['value']:.3e}  {test['detail']}\n")

    section(f, "PER-RUN TABLE (readable)")          
    f.write(summary_long(packs))

with open(os.path.join(DIR_RESULT, "per_run_table.tsv"), "w", encoding="utf-8") as ftsv:
    ftsv.write(summary_table(packs))

print(f"summary  -> {os.path.join(DIR_RESULT, 'summary.txt')}")
print(f"per-run  -> {os.path.join(DIR_RESULT, 'per_run_table.tsv')}")
tables_dir = os.path.join(DIR_RESULT, "tables")
os.makedirs(tables_dir, exist_ok=True)
regions_text = f"Regions (x = r/R, inside the window XLIM = [{XLIM[0]:g}, {XLIM[1]:g}]; WS = the whole window):\n"
for region, parts in region_windows(conv_zones, nonconv_zones, XLIM).items():
    regions_text += f"  {region:8s} " + "  ".join(f"[{x_start:.4f}, {x_end:.4f}]" for x_start, x_end in parts) + "\n"
for metric in ("IB", "PP", "OoM"):
    with open(os.path.join(tables_dir, f"variants_{metric}.txt"), "w", encoding="utf-8") as f:   
        f.write(f"RUN {NAME_MODEL} ({MODEL_CODE})\n" + regions_text + "\n" + variants_table(packs, VARIANT_NAMES, metric))
with open(os.path.join(tables_dir, "variants_all.tsv"), "w", encoding="utf-8") as f:
    f.write(variants_tsv(packs, VARIANT_NAMES))
print(f"variants -> {tables_dir}")

summary_dir = os.path.join(DIR_RESULT, "summary_modes_variants")
os.makedirs(summary_dir, exist_ok=True)
for metric in ("IB", "PP", "OoM"):
    with open(os.path.join(summary_dir, f"{metric}_modes_variants.txt"), "w", encoding="utf-8") as f:   
        f.write(f"RUN {NAME_MODEL} ({MODEL_CODE})\n" + regions_text + "\n" + modes_variants_table(packs, VARIANT_NAMES, metric))
print(f"modes and variants -> {summary_dir}")

run_text = (f"RUN {NAME_MODEL} ({MODEL_CODE})   {datetime.datetime.now():%Y-%m-%d %H:%M}\n"
            f"profile : {PROFILE}\nresults : {DIR_RESULT}\n"
            f"run     : xlim={XLIM}  Am={AM_LIST}  variants={VARIANT_NAMES}  FAST_CHECK={FAST_CHECK}\n\n"
            "Modes (dimensionless omega2, units G M / R^3):\n")
for mode, r in results.items():
    run_text += f"  {mode:4s} omega2 = {r['omega2']:.4f}\n"
run_text += "\n" + regions_text
tests_text = "MODE TESTS\n"
for test in tests_modes:
    tests_text += f"  [{verdict(test['passed'])}] {test['name']}: {test['value']}  {test['detail']}\n"
tests_text += "\nGRID INDEPENDENCE\n"
for test in grid_tests:
    tests_text += f"  [{verdict(test['passed'])}] {test['ctx']}: {test['value']:.3e}  {test['detail']}\n"
tests_text += "\nEXCLUSION IDENTITY\n"
for test in excl_tests:
    tests_text += f"  [{verdict(test['passed'])}] {test['ctx']}: {test['value']:.3e}  {test['detail']}\n"
text_pages = [("Run, modes and regions", run_text), ("Tests", tests_text)]
for title, file_path in (("Zones (STEP 2)", os.path.join(DIR_RESULT, f"CZ_{NAME_MODEL}.txt")),
                         ("IB: dominant and second term", os.path.join(summary_dir, "IB_modes_variants.txt")),
                         ("PP: dominant and second term", os.path.join(summary_dir, "PP_modes_variants.txt")),
                         ("OoM: dominant and second term", os.path.join(summary_dir, "OoM_modes_variants.txt"))):
    if os.path.exists(file_path):                                  
        with open(file_path, encoding="utf-8") as f:
            text_pages.append((title, f.read()))
Am_quicklook = AM_LIST[0]                                          
image_pages = [("Gamma1, ionization and convective zones",
                os.path.join(DIR_RESULT, make_name("Gamma1_zones", NAME_MODEL, window="full") + ".png"))]
for mode in results:
    mode_dir = os.path.join(DIR_RESULT, "solver", f"Am_{Am_quicklook:g}", "all", f"Mode_{mode}")
    for what in ("Terms", "LocalRatio", "LocalRatio_Gamma1"):
        image_pages.append((f"{what}, mode {mode}",
                            os.path.join(mode_dir, make_name(what, NAME_MODEL, Am_quicklook, "all", "solver", mode,
                                                             "fullzoom", "3eq") + ".png")))
image_pages.append(("Local ratio, every mode",
                    os.path.join(DIR_RESULT, "solver", f"Am_{Am_quicklook:g}", "all",
                                 make_name("LocalRatio", NAME_MODEL, Am_quicklook, "all", "solver", "allmodes",
                                           "fullzoom", "3eq") + ".png")))
quicklook_path = os.path.join(DIR_RESULT, f"{NAME_MODEL}_quicklook.pdf")
write_quicklook(quicklook_path, text_pages, image_pages)
print(f"quicklook -> {quicklook_path}")


# Total time
time_t = time.perf_counter() - start_time
print(f"total time: {time_t / 60:.1f} min")
with open(os.path.join(DIR_RESULT, "run_info.txt"), "a") as f:
    f.write("\n")
    f.write(f"total time: {time_t / 60:.1f} min\n")
