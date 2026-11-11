"""
run_model.py

Purpose:
    Runs the whole analysis for the model selected in config.py (the "conductor": it computes
    nothing by itself, it calls every module in order and saves the results).
    Some results are printed in the terminal, but everything is saved in DIR_RESULT.

Calculation order (the STEP numbers of the terminal banners):
    STEP 0   Save the data of the run (run_info.txt, config_used.py).
    STEP 1   Load the model (loader chosen by MODEL_CODE) and save its parameters.
    STEP 2   Convective and ionization zones.
    STEP 3   The fundamental mode and the overtones (MAX_HARMONIC). Cached in a .pkl and cross-checked
             blindly against Dedalus (skipped, with a warning, if Dedalus is not installed).
    STEP 4   The physical variables on the solver grid (rho' path, smoothing yes/no), the inertia of
             each mode, and the analysis window XLIM (noise_cut suggests, config decides).
    STEP 5   For each Am x mode x variant (config.VARIANTS: all, excluded_terms, all_Gamma1p,
             excluded_terms_Gamma1p) x equation, on the SOLVER grid: PP (point-by-point dominance) by
             regions, IB (integrated budgets: shell, mass, uniform), OoM (orders of magnitude), transitions,
             correlation between terms, entropy, NL/L ratio, NL > L regions and Am_crit.
            
    STEP 6   The same analysis on the MODEL grid.
    STEP 7   Check of the hypothesis Gamma1' = 0 (Energy): gamma1_prime.py against the pipeline.
    STEP 8   NL corrections delta omega2 and delta y (projection and Newton), every variant. A DIAGNOSTIC
             of the size of the NL terms, not the corrected frequency (time part fixed: see the
             ATTENTION note of delta_eigenfunctions.py; decision 09-10-2026).
    STEP 9   Grid independence (solver vs model) and exclusion identity (all vs excluded_terms).
    STEP 10  Noisy terms: a suggestion of TERMS_EXCLUDE for the next run.
    STEP 11  Summary: summary.txt (readable) + per_run_table.tsv (machine-readable).
    Every quantity of the analysis (STEPS 5-9) is computed in the SAME window XLIM (decision 06-10-2026).


Input:
    - config.py: the model (DIR_DATA, NAME_MODEL, MODEL_CODE, PROFILE, CESAM_VERSION) and every setting of the run.
      A launcher (run_all_models.py, run_grid.py) can override them with NL_* environment variables
      (written in run_info.txt).
    - The model file (PROFILE): .osc (CESAM), .data (MESA), .GYRE (+ its MESA .prof, PROF_MESA) or .txt (PPMSTAR).
    - Optional: the modes cache modes_l_<l>_H<MAX_HARMONIC>_tol_<BVP_TOL>.pkl in DIR_RESULT (STEP 3; delete it
      to recompute the modes, e.g. after changing the boundary conditions).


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
    delta_y_<mode>_Am_<Am>.txt, delta_y_3eq_<mode>_Am_<Am>_<variant>.txt    delta y of Newton (STEP 8)
    <grid>/dgamma1_dr_noise_<mode>.txt, .../Energy/Gamma1p_<tag>_orders.txt   the Gamma1' check (STEP 7, both grids,
                                every region + ION, ION_1, ION_2...); gamma1p_consistency.txt: pipeline vs gamma1_prime.py
    CZ_<model>.txt              the zones: CZ (n_nodes, % of M*, logT at the edges), NCZ, ION, OVERLAP (STEP 2)
    <model>_quicklook.pdf       ONE PDF to look at the run: tests, zones, tables and the key figures (STEP 11)
    cut_report_<mode>.txt, cross_check_dedalus.txt, config_used.py
    <grid>/Am_<Am>/<variant>/Mode_<mode>/<equation>/
                                one folder per run: <tag>_dominance.txt, _budgets.txt, _orders.txt,
                                _transitions.txt, _corr.txt, _sums_ratio.txt (R(x), Am_crit(x)),
                                _noise_terms.txt, _terms_dimless.txt, and the figures

Depends on (what MUST exist for run_model to start; see claude/run_model_core_scripts.md):
    ALWAYS (unconditional imports, in load order):
        config                  every parameter; importing it RUNS code: creates DIR_RESULT, sets the figure
                                fonts, applies FAST_CHECK
        noise_cut               suggest_cut, noisy_terms                              (STEPS 4, 10)
        equilibrium_functions   convective / ionization zones, regions, masks         (STEPS 1, 2, 5-9)
        solver_bvp_functions    find_modes, save_eigenfunctions                       (STEP 3)
        grid_functions          solver_grid_variables, smooth_drhop_dr                (STEPS 4, 6)
        equations_functions     build_terms_for_equation, Gamma1p_KEYS / LABELS       (STEPS 5-7)
        gamma1_prime            the Gamma1' = 0 check                                 (STEP 7)
        analysis_functions      dominance, budgets, orders, NL/L, reports, summaries  (STEPS 4-6, 11)
        plot_functions          every figure; imported even with PLOTS = False
                                (rel_residual is used in STEP 6 without figures)      (STEPS 1-8)
        robustness_functions    report and every check_*, noise_level, local_noise    (STEPS 3-5, 9)
        delta_eigenfunctions    delta omega2 and delta y (projection, Newton)         (STEP 8)
    ONE loader, chosen by MODEL_CODE (imported inside STEP 1):
        load_CESAM | load_MESA | load_GYRE (needs PROF_MESA too) | load_PPMSTAR
    OPTIONAL (try / except: without Dedalus a warning is printed and the cross-check of STEP 3 is skipped):
        dedalus_functions       find_modes_dedalus, compare_mode_dicts
    Minimum to start: config + 10 modules + 1 loader = 12 files (13 with Dedalus)..

Used by:
    run_grid.py (one run per profile of a grid); collect_grid.py reads its per_run_table.tsv.

How to run:
    (a) One model by hand: edit the 5 EDIT lines of config.py (MODEL AND PATHS) and run
            python run_model.py
        FAST_CHECK = True in config.py -> smoke test (only F and the first Am); False -> full run.
    (b) Many models: run_model.py is launched once per model, as a separate Python, by
            python run_all_models.py      (the models of the paper)
            python run_grid.py            (the MESA grid)
    Results in DIR_RESULT: start with summary.txt (or <model>_quicklook.pdf).

History:
    2026-09-24  reviewed line by line. Fixed: the folder DIR_RESULT/<grid> is created before the
                first figure is saved there (it failed on a new results folder with PLOTS = True);
                one line per mode in run_info.txt (the "\\n" was missing); the code version in
                run_info.txt is chosen by MODEL_CODE (a GYRE model with its MESA profile reported
                the MESA version); the Dedalus cross-check uses splits="auto" (the splits were
                those of CESAM M15X04N2000); without Dedalus installed, a clear warning and the
                analysis goes on without the cross-check (before, the import stopped the run); explicit
                import of matplotlib (it came through "from config import *"); the transitions are
                counted inside the window only (CHANGES n_transitions: before, the whole grid,
                including the centre and the surface); a warning when the modes come from the
                cache; the L total of the budgets is also saved in the summary; the delta_y files
                have consistent names; the combined figures of STEPS 5-6 are named
                WHAT_WHERE_AMPLITUDE_MODE_WINDOW.png (the two-panel FIG_* end in _full) and drawn for
                the three X_WINDOWS (full, zoom, env); FIG_all_NL has the family markers; noise of
                each term (noise_terms.txt, a suggestion for TERMS_EXCLUDE; noisiest_term in the
                summary); caption of GRID INDEPENDENCE corrected (every region, dominant NL term); dead
                code and old instructions removed; texts in English.
    2026-10-06  follows the review of the core modules: nl_regions without the floor on the
                denominator (NL_DEN_FLOOR removed: CHANGES the Energy NL > L regions and x_first_nl);
                dominance_by_region without x; shares_report(linear_total=, nonlinear_total=);
                delta omega2 in the window XLIM (window=XLIM in the 6 calls of STEP 8, was 0.02-0.98:
                CHANGES every delta omega2). Results before 06-10-2026: rerun.
    2026-10-07  STEP 10 counts the oscillations inside the window XLIM (in_window_pack) and prints the
                suggested TERMS_EXCLUDE as a Python set (as_python_set); STEP 7 reports the noise of
                dGamma10/dr in WS and ION (local_noise, MIN_NODES) before the Gamma1' check.
    2026-10-08  colour-blind figures: FIG_NLratio with config.EQ_COLORS, FIG_all_NL with family_color
                and LINESTYLE_BY_FAMILY (the Gamma1' terms in the energy family), NO markers any more
                (the "family markers" of the 24-09 entry are gone).
    2026-10-09  review (texts only, no change of results): header (STEP 8 is a diagnostic, outputs of
                STEPS 7-8, To do updated), the import line of plot_functions, banner docstring, the
                "outer" window of STEP 7 -> X_WINDOWS ("env"), the duplicated h = m["header"], STEP
                banners all with "# ----", blank lines with spaces.
    2026-10-12  STEP 8 names (only local variables; the column names of delta_summary.txt are unchanged):
                w0 -> omega2_mode, d -> delta_momentum, L -> linear_forces, w2 -> omega2_floor,
                nw -> newton_momentum, da -> delta_solver, dm -> delta_model (it read as a mass element),
                na -> newton_all, tC/tM/tE -> terms_C/M/E, mC/mM/mE -> model_terms_C/M/E,
                dd -> delta_result, grid_d -> grid_of_row. Floor test: only {"TermMIId": linear_forces}
                (sum_nonlinear counts missing terms as 0). run_one passes XLIM to build_terms_for_equation
                (with X_CUT_LOW = None it would have raised TypeError). STEP 7: x_ini / x_fin -> x_start /
                x_end. Header: Used by (run_all_models.py). FAST_CHECK: delta_omega2.txt and
                delta_summary.txt identical.
    2026-10-31  fig_title: ONE format for the titles of the figures (model, what, mode, omega2 with 4 decimals,
                A, mesh, variant), with MODEL_LABEL (config); FIG_terms, FIG_all_NL and FIG_terms_Energy with
                robust_ylim=True (plot_two_panel).
    2026-11-06  tables/ (STEP 11): IB (shell), PP and OoM of EVERY term in every region, one column per
                variant (analysis_functions.variants_table / variants_tsv); run_one also returns budgets,
                shares and orders. Names in every text, title and caption: PP (point by point = node by
                node), IB (integrated budget), OoM (orders of magnitude); the column names of
                per_run_table.tsv keep orders / nbn / ib (read by collect_grid and fig_*). No change of results.
    2026-11-07  FIGURE TITLES only, no change of results: fig_title and VARIANT_LABELS replaced by
                plot_functions.make_title (two lines: MODEL_LABEL | A | variant | grid mesh | mode, omega2 /
                what | equation | x range), in EVERY figure (also the model, the modes, delta y).
                drawn_range gives the x range of the title. run_one keeps the terms REALLY excluded in
                each equation (excluded, also in the pack) for "excluded terms (CVd, EIXd)"; the figures
                of the 3 equations use the union. Legends: legend_labels adds " (2nd order)" only in the
                figures that mix both orders (FIG_terms, FIG_terms_Energy, the _log_ figures); the labels
                of equations_functions no longer carry it. Names in the titles: PP, IB_shell/mass/uniform,
                Local ratio (was NL/L), Terms, Nonlinear terms. _label no longer imported.
    2026-11-07  summary_modes_variants/ (STEP 11): IB (shell), PP and OoM, the dominant and the second term of
                every region, one column per mode | variant, both grids (analysis_functions.modes_variants_table).
                tables/ and the summary tables with 4 decimals. No change of results.
    2026-11-07  FILE NAMES of every figure with plot_functions.make_name (old -> new: figure_names_2026-11-07.md):
                NAME_MODEL_A<A>_variant_grid_mode_window_equation_what, only "_"; window full / zoom / env /
                fullzoom (the two-panel FIG_*) / none (the analysis window XLIM); "3eq" = the 3 equations together.
                The STEP 7 figures say "Gamma1p_check_" in what: without it, its NL-terms figure of variant all would
                get the same name as the one of STEPS 5-6 in the same folder and overwrite it.
                Text files NOT renamed. No change of results.
    2026-11-07  STEP 7 on BOTH grids (was solver only) and in EVERY region (was WS and ION): WS, CZ_*, NCZ_*, ION (all
                the ionization zones together) and ION_1, ION_2... (each one alone; species and x range in the file
                header); also passed to run_gamma1_check, so its report has every region too. The consistency check
                (pipeline vs gamma1_prime.py) is saved in gamma1p_consistency.txt (was only printed). New files on the
                model grid: model/dgamma1_dr_noise_<mode>.txt, model/.../Energy/Gamma1p_*.txt and figures.
    2026-11-07  NEW FORMAT of CZ_<model>.txt (STEP 2): one line per zone, CZ (with n_nodes, % of M*, logT at the
                edges), NCZ, ION (with logT_med and the species), OVERLAP (the text of ionization_vs_convection);
                x with 8 decimals. Read with equilibrium_functions.read_zones_file (the old files, Python lists
                in text, are no longer read). No change of results.
    2026-11-07  STEP 7, Gamma1p_<tag>_orders.txt: a region with 0 nodes in the window (e.g. NCZ_2 of CESAM I, above
                X_CUT_SUP) gets the line "0 nodes in the working window -> not measured" (it was skipped silently),
                as dgamma1_dr_noise_<mode>.txt already did. No change of results.
    2026-11-07  NEW FIGURES (STEPS 5-6, PLOTS = True), per mode and variant, in the folder of the mode:
                ..._fullzoom_3eq_Terms (every term of the 3 equations, formulas in the legend) and
                ..._fullzoom_3eq_LocalRatio_Gamma1 (local ratio + Gamma1, ionization zones hatched); per grid, Am and
                variant: ..._allmodes_fullzoom_3eq_LocalRatio (every mode). STEP 11: <model>_quicklook.pdf (run,
                modes and regions, tests, Gamma1' consistency, zones, IB / PP / OoM tables, key figures of the
                solver grid, variant all, first Am). No change of results.
    2026-11-08  review of the core scripts. STEP 7: max_deviation = np.max(deviations) (was max: a nan could give
                OK; now nan -> FAIL). _sums_ratio.txt: a second header line says what each column is (ratio = local
                ratio sum|T_NL| / sum|T_L|, not sum_NL / sum_L); the first line is unchanged (read by ratio_summary.py).
                run_info.txt: the NL_* settings sent by a launcher. summary.txt: section GAMMA1' CONSISTENCY (STEP 7)
                and the [INFO] case in the GRID INDEPENDENCE caption. Duplicated h = m["header"] removed again (STEP 11).
                Header: Input, How to run. Results unchanged, except a STEP 7 status that was OK with a nan (now FAIL).

To do:
  - AMPLITUDE CONVENTION (Y00 vs Am): kept as it is (Am * Y00 * shape) with the supervisor on
    04-10-2026, REOPENED on 05-10-2026: Moya & Rodriguez-Lopez 2009 (arXiv:0912.4343, Eqs. 1-3) give
    dR/R = A_real WITHOUT Y00, so if Am is the observed dR/R every 2nd-order term is too small by
    sqrt(4 pi) ~ 3.54 (the 1st-order terms do not change). Question for the supervisor: is Am the
    coefficient of Y00 or dR/R? Options: (a) Y_0_0 = 1 in equations_functions; (b) Am = (dR/R)
    sqrt(4 pi) in config. It may change whether the NL terms are negligible: rerun after deciding.
  - NORMALIZATION POINT OF THE MODES (to discuss with the supervisor): y1 = 1 at the LAST node of the
    grid, not at x = 1 (CESAM x_last ~ 1.0005, GYRE ~ 1.003: xi_r/R at x = 1 differs by up to 2.2 %).
    Option A: renormalize at x = 1 after solving (delta_eigenfunctions must follow). See the To do of
    solver_bvp_functions.
  - CENTRAL BC FOR RADIAL MODES: kept as it is (y1(x0) = 0) with the supervisor on 04-10-2026. Known
    consequence: an artificial boundary layer at x < ~0.01 (frequencies unaffected, 1e-8; dxi_r/dr
    3x wrong at x0). Fix if ever revisited: 3 y1 + Vg (y2 - y3) = 0 for l = 0; then DELETE the
    modes cache (.pkl), rerun one model and compare the terms at x < 0.02.
  - A* THERMODYNAMIC CONSISTENCY (check_Astar.py): CESAM models have A* inconsistent with
    Eq. 1 of Moya et al. 2008 in the ionization zones (ratio 6-165); MESA and GYRE are coherent.
    All models have spikes of A* at the convective core boundary, amplified by dA*/dr, which feed
    the noise of TermCV and TermEIX. Pending tests: (A) run a CESAM model with A* from the file vs
    A* from Eq. 1; (B) compare the linear residual with the NL terms in the ionization zones;
    (C) compare CESAM vs MESA envelope NL/L.
  - SMOOTHING OF d(rho')/dr (grid_functions.smooth_drhop_dr): explore other smoothings.
    Found on 24-09-2026: sigma = 1.4826 MAD of the VALUES of q = rho'/rho0 measures the size of
    the signal, not of the noise; in a toy test the spline (alpha = 3e-3) flattened a real
    feature of the envelope and even changed the sign of d(rho')/dr there. Only TermCV and
    TermEIX use d(rho')/dr (the "excluded_terms" variant is not affected). Old runs with smoothing ON
    (the old code always smoothed) may carry this effect in those two terms.
    Options to test:
      A) sigma from the noise: DER_SNR (Stoehr et al. 2008), a MAD of the second differences,
         sigma = 1.482602/sqrt(6) * median(|2 q_i - q_(i-2) - q_(i+2)|), with alpha = 1
         (SciPy/FITPACK: s ~ N when sigma is the noise). In the toy test it recovered the
         feature (peak 1.00-1.07 x true). robustness_functions.noise_level already does this.
      B) no smoothing, but a better model: finer mesh, or remesh and re-integrate the mass and
         hydrostatic equations (Moya et al. 2008).
      C) the Poisson path for rho' (no A*, but needs d2y4/dr2).
    Compare TermCV and TermEIX in the envelope for one model: raw / old smoothing / new smoothing.
    ALSO: maybe_smooth decides with noise_level (a median), blind to noise that lives in one zone
    (e.g. an ionization zone): if SMOOTH_DRHOP = "auto" is ever used, decide with local_noise.
  - ORTHOGONALITY TEST (robustness_functions.overlap_matrix): it integrates up to x = 1; with a
    grid that ends below x = 1 (possible in CESAM) it gives nan (FAIL; seen again on 09-10-2026 in
    test_solver_plots, homogeneous star). Proposed fix, not applied: integrate up to
    x_end = min(1, last x of the model and of every solution).
  - CESAM age units: confirm Myr (load_CESAM.py assumes Myr -> yr).
  - COLOURS: the family figures are colour-blind safe since 08-10-2026 (FIG_all_NL, FIG_NLratio,
    All_NL_terms). Still with TERM_COLORS (config, not CVD-safe): the per-term figures (dominance,
    budgets, plot_terms, plot_terms_log); and FIG_terms_Energy draws the Gamma1' terms in two greens
    (STEP 7). Check with a CVD simulator (e.g. Coblis) before changing them.
  - DELTA OMEGA2 (STEP 8): kept as a diagnostic (time part fixed, decision 09-10-2026). The road map
    to the real shift (2nd and 3rd order, MESA RSP) is in the To do of delta_eigenfunctions.py.

Last check: 08-11-2026
"""

import os                      # paths and folders
import time                    # total run time
import shutil                  # copy config.py to the results folder
import pickle                  # the modes cache (.pkl): saves a Python object as it is (see STEP 3)
import datetime                # date of the run
import platform                # Python version, for run_info.txt
import scipy                   # only for its version, in run_info.txt
import numpy as np
import matplotlib.pyplot as plt   # used directly in STEPS 5-7 (plt.rcParams); before, it came hidden through config
# every setting of the run (see config.py). Importing config also runs it: it creates DIR_RESULT,
# sets the font sizes of the figures, and applies FAST_CHECK (the values imported are the final ones)
from config import (NAME_MODEL,MODEL_LABEL, MODEL_CODE, PROFILE, PROF_MESA, CESAM_VERSION, DIR_RESULT,  # the model and the folders
                    FAST_CHECK, PLOTS,DEDALUS_CHECK,                                                      # what to run
                    L_VALUE, MAX_HARMONIC, OMEGA2_HINT, BVP_TOL, CHECK_P_RATIO,            # the modes
                    RHOP_METHOD, SMOOTH_DRHOP, SMOOTH_ALPHA, NOISE_MAX,                    # the variables
                    X_CUT_LOW, X_CUT_SUP, X_ZOOM, X_ENV, X_WINDOWS,                        # the windows
                    N2_NOISE, OSC_TERM_MAX,                                                # noise
                    AM_LIST, EQUATIONS, TERMS_EXCLUDE, ORDER_1, ORDER_2,                   # the analysis
                    EQ_COLORS,                                                             # the figures (colour of each equation)
                    VARIANTS)                                                              # the variants of the analysis
                    
from noise_cut import suggest_cut, noisy_terms
from equilibrium_functions import (save_parameters, find_convective_zones, mass_in_zones, ionization_zones,
                                   ionization_vs_convection, build_regions, region_masks, region_windows)
from solver_bvp_functions import find_modes, save_eigenfunctions
try:
    from dedalus_functions import find_modes_dedalus, compare_mode_dicts   # the blind cross-check of STEP 3
    dedalus_ok = True
except ImportError as err:                  # ModuleNotFoundError (no Dedalus) is a kind of ImportError
    dedalus_ok = False                      # the analysis goes on WITHOUT the cross-check
    dedalus_error = str(err)
    print(f"\nWARNING: Dedalus is not available ({dedalus_error}).\n"
          f"         The cross-check of the modes with Dedalus (STEP 3) will be SKIPPED; the rest of the\n"
          f"         analysis goes on. To use it, install Dedalus (see the header of dedalus_functions.py).\n")
from grid_functions import solver_grid_variables, smooth_drhop_dr
from equations_functions import build_terms_for_equation, Gamma1p_LABELS, Gamma1p_KEYS   # Gamma1p_LABELS: LaTeX of the Gamma1' terms (STEP 7)
from gamma1_prime import run_gamma1_check, gamma1_prime, terms_gamma1_prime, MIN_NODES     # the Gamma1' = 0 check (STEP 7)
from analysis_functions import (compute_orders, dominant_by_order, pointwise_dominance, dominance_by_region,
                                dominance_entropy, interpret_entropy, dominance_transitions, budgets_by_region,
                                sum_by_order, local_ratio_nl_l, nl_regions, terms_correlation, mode_inertia,
                                critical_amplitude, drop, orders_report, shares_report, transitions_report,
                                spectrum_report, summary_table, summary_long, variants_table, variants_tsv,
                                modes_variants_table)
# NOTE: _log10_or_nan is an internal helper of plot_functions (leading "_"), imported here on
# purpose (documented in its Conventions): if it is ever renamed there, update this import.
from plot_functions import (plot_model_profiles, plot_ionization_vs_convection, plot_eigenfunctions,
                            plot_xi_r_nodes, plot_y1_all_modes, plot_variables_grid, plot_terms, plot_terms_log,
                            plot_all_nonlinear_terms, plot_dominance_scatter,
                            plot_dominance_strips, plot_shares_bar, plot_nl_ratio, plot_correlation, plot_delta_y,
                            plot_two_panel, _log10_or_nan, family_color, LINESTYLE_BY_FAMILY,
                            rel_residual, plot_compare_residual, make_title, variant_title, legend_labels, make_name,
                            plot_terms_3eq, plot_ratio_gamma1, plot_ratio_all_modes, write_quicklook)   # new figures + quicklook (07-11-2026)
from robustness_functions import (report, check_orthogonality, check_period_ratio, check_node_count,
                                  check_surface_limit,
                                  check_solver_grid, compare_rhop_paths, noise_level, local_noise,
                                  check_linear_residual, check_grid_independence, check_exclusion_identity)
from delta_eigenfunctions import (delta_omega2_motion, delta_omega2_all, newton_step_motion, newton_step_all,
                                  delta_nu_uHz, detectability)

# Names used in this script (short, because they appear hundreds of times):
#   m        the model: dict from load_model (x, rho0, Mr, header, const, sigmadyn...)
#   results  {mode: r}, the modes from find_modes ("F", "1H", ...); r = one mode: dict(sol, omega2, nodes,
#            and later vars, vars_model, noise, cut...)
#   v        the variables of one mode on one grid: dict from solver_grid_variables
#   t        the DIMENSIONLESS terms of one equation: {term name: array}
#   order    {term name: ORDER_1 or ORDER_2}
#   packs    {(grid, variant, Am, mode, equation): p}, p = the output of run_one for that combination
#   XLIM     (x_low, x_high): the analysis window, the SAME for every step (decision 06-10-2026)

# ----------------------------------------------------------------
def maybe_smooth(v, mode, grid, in_window):
    """
    Smooth d(rho')/dr according to SMOOTH_DRHOP (config) and to the noise in the window and in the envelope.

    SMOOTH_DRHOP = True: always smooth. "auto": smooth only if the relative noise of d(rho')/dr in
    the working window ("WS") or in the envelope (X_ENV) exceeds NOISE_MAX. False: never.
    The noise is measured BEFORE smoothing (noise_level: a median; see the To do of the header).

    Parameters
    ----------
    v : dict
        Output of solver_grid_variables.
    mode, grid : str
        Only for the printed message.
    in_window : np.ndarray of bool
        True at the points inside the working window.

    Returns
    -------
    (v, noise_window, noise_envelope): v smoothed or not, and the relative noise of d(rho')/dr in the
    window and in X_ENV.
    """
    in_envelope = (v["x"] >= X_ENV[0]) & (v["x"] <= X_ENV[1])
    noise_window = noise_level(v["drhop_dr"][in_window])
    noise_envelope = noise_level(v["drhop_dr"][in_envelope])
    smoothing_needed = max(noise_window, noise_envelope) > NOISE_MAX
    apply_smoothing = SMOOTH_DRHOP is True or (SMOOTH_DRHOP == "auto" and smoothing_needed)
    # Python note: "is True" on purpose: the text "auto" also counts as true in an "if", so
    #   "if SMOOTH_DRHOP:" would smooth always with "auto"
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
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))     # the folder of this script (works from any folder)
start_time = time.perf_counter()                                   # start of the clock
os.makedirs(DIR_RESULT, exist_ok=True)                     # create the results folder if it does not exist (first run of a model)
shutil.copy(os.path.join(SCRIPT_DIR, "config.py"), os.path.join(DIR_RESULT, "config_used.py"))   # the exact settings of this run

VARIANT_NAMES = []                       # only the names: ["all", "excluded_terms", "all_Gamma1p", "excluded_terms_Gamma1p"]
for name, _, _ in VARIANTS:
    VARIANT_NAMES.append(name)

with open(os.path.join(DIR_RESULT, "run_info.txt"), "w") as f:
    f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M}\n"
            f"python {platform.python_version()}  numpy {np.__version__}  scipy {scipy.__version__}\n"
            f"model {NAME_MODEL} ({MODEL_CODE})  modes F..{MAX_HARMONIC}H  Am {AM_LIST}  rhop {RHOP_METHOD}  "
            f"variants {VARIANT_NAMES}\n")
    for name in sorted(os.environ):
        if name.startswith("NL_"):                       # the settings sent by a launcher: they override config.py
            f.write(f"{name} = {os.environ[name]}\n")

def banner(title):
    """Print a big title in the terminal, between two lines of '='."""
    print("\n" + "-" * 100 + f"\n{title}\n" + "-" * 100)


# The figure titles are built by plot_functions.make_title (two lines, the same in every figure):
#   MODEL_LABEL | A | variant | grid mesh | mode, omega2
#   what | equation | x range


def drawn_range(xlim, x):
    """The x range shown in a figure title: the window xlim, or the whole grid x if xlim is None."""
    if xlim:
        return xlim
    return (x[0], x[-1])



# ----------------------------------------------------------------
# STEP 1: Data from the model
# ----------------------------------------------------------------
# One branch per stellar code: it loads the model with its loader and gives the version of the code
# that WROTE the model (a GYRE model loaded with its MESA profile has both gyre_version and
# mesa_version in the header: the version is chosen by MODEL_CODE).
# Another code: add one branch here + its module load_<code>.py (same output format as the others).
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
    raise ValueError(f"MODEL_CODE = {MODEL_CODE!r}: use 'CESAM', 'MESA', 'GYRE' or 'PPMSTAR'")   # e.g. "Mesa" (case matters)
save_parameters(m, NAME_MODEL, DIR_RESULT)
h = m["header"]
const_src = h.get("const_source", f"CESAM_G['{CESAM_VERSION}'] in load_CESAM")      # where G, R, M came from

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
mass_percentages = mass_in_zones(m["x"], m["Mr"], conv_zones)          # (x_in, x_out, % of M*) of each CZ
ion_zones = ionization_zones(m["x"], m["Gamma10"], m["T0"])
overlap_lines = ionization_vs_convection(ion_zones, conv_zones)         # the overlap text, also printed

# CZ_<model>.txt: one line per zone, the first word says the kind (CZ, NCZ, ION, OVERLAP), columns split by spaces.
#   Read it back ONLY with equilibrium_functions.read_zones_file. x with 8 decimals: the outer zones are
#   ~1e-3 wide, so 4 decimals would change their width by up to 10 %.
with open(os.path.join(DIR_RESULT, f"CZ_{NAME_MODEL}.txt"), "w", encoding="utf-8") as f:
    f.write(f"# Zones of {NAME_MODEL} (run_model STEP 2), x = r/R. Read with equilibrium_functions.read_zones_file\n"
            "# CZ      x_in  x_out  n_nodes  mass_%  logT_in  logT_out\n"
            "# NCZ     x_in  x_out\n"
            "# ION     x_start  x_end  Gamma1_min  logT_min  logT_med  species (species last: it can have spaces)\n"
            "# OVERLAP the text of ionization_vs_convection (only to read, read_zones_file skips it)\n")
    for x_in, x_out, percentage in mass_percentages:
        n_nodes = int(np.sum((m["x"] >= x_in) & (m["x"] <= x_out)))       # nodes of the zone (its edges are nodes)
        logT_in = np.log10(np.interp(x_in, m["x"], m["T0"]))              # log10 T at the inner edge (a node: no real interpolation)
        logT_out = np.log10(np.interp(x_out, m["x"], m["T0"]))            # log10 T at the outer edge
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
# ATTENTION: the name only depends on l, MAX_HARMONIC and BVP_TOL. If the model, BVP_MAXNODES,
# X_MIN_NODE or the boundary conditions change, DELETE this file by hand.
# How pickle works: pickle.dump "freezes" a Python object into a file and pickle.load "thaws" it,
# identical. It is used (and not np.savetxt) because `results` holds, for each mode, the whole
# solve_bvp solution object, with its function sol.sol(x, nu): a text file can only keep numbers.
# Two cautions: (1) the file depends on the SciPy version (if a cache fails to load after an update,
# delete it); (2) never load a .pkl you did not create: loading a pickle can run code.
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
period_F_days = 2 * np.pi / (np.sqrt(mode_F["omega2"]) * m["sigmadyn"]) / 86400        # period of F, days
print(f"F: hint {OMEGA2_HINT}   omega2 = {mode_F['omega2']:.8f}  P = {period_F_days:.6f} d  "
      f"nodes = {len(mode_F['nodes'])}  niter = {mode_F['sol'].niter}  rms = {mode_F['sol'].rms_residuals.max():.2e}")

# --- Independent cross-check: Dedalus, blind, paired by number of nodes ---
# splits="auto": the domains are chosen on THIS model by recursive bisection (dedalus_functions.auto_splits:
# a domain is cut in halves until a Chebyshev sum represents c1, Vg, U, A*; + a fixed surface cut).
# sizes = (low, high) Chebyshev points per domain, the same in every domain. Skipped (with a warning) if
# Dedalus is not installed or if DEDALUS_CHECK = False (config).
if dedalus_ok and DEDALUS_CHECK:
    ded = find_modes_dedalus(m, L_VALUE, MAX_HARMONIC, OMEGA2_HINT,
                             splits="auto", sizes=(64, 96),          # automatic domains, the same points in each one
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
        full = drawn_range(None, r["sol"].x)                       # these three figures show the whole star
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
inertias = {}                            # {mode: dict(I, I_norm, f_core)}: keys read by spectrum_report

# The CZ that starts at the centre (x_start < 0.01): its outer edge defines the "core". None if there is none.
x_core = None
for x_start, x_end in conv_zones:
    if x_start < 0.01:
        x_core = x_end
        break

for mode, r in results.items():
    v = solver_grid_variables(m, r["sol"], r["omega2"], L_VALUE)
    report(check_solver_grid(m, v), f"{mode} grid identities")

    # the window of THIS mode, only to decide the smoothing (the analysis uses the common window XLIM,
    # computed below; with X_CUT_LOW and X_CUT_SUP fixed in config both are the same)
    cut = suggest_cut(v, tag=mode)                      # on the data BEFORE smoothing
    x_low = X_CUT_LOW if X_CUT_LOW is not None else cut["value"][0]
    x_high = X_CUT_SUP if X_CUT_SUP is not None else cut["value"][1]
    in_window = (v["x"] >= x_low) & (v["x"] <= x_high)

    report(compare_rhop_paths(v), f"{mode} rho' path (raw)")     # Unno vs Poisson, before smoothing
    v, noise_window, noise_envelope = maybe_smooth(v, mode, "solver", in_window)
    rhop_paths = compare_rhop_paths(v)
    report(rhop_paths, f"{mode} rho' path (final)")

    r["vars"] = v
    r["noise"] = noise_window
    r["noise_env"] = noise_envelope
    r["rhop_rec"] = rhop_paths["value"]
    r["cut"] = cut

    inertia, inertia_norm, cumulative_fraction = mode_inertia(v)
    f_core = np.interp(x_core, v["x"], cumulative_fraction) if x_core is not None else np.nan   # fraction of the inertia inside the core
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

# The analysis window XLIM: suggested by the noise, decided by config.
# Each mode suggested its own cut (loop above); the analysis of STEPS 5-9 uses ONE window for all
# the modes, so that their results are comparable: the most conservative one (the highest x_low,
# the lowest x_high), which is clean for every mode at once.
suggested_lows = []
suggested_highs = []
for mode, r in results.items():
    with open(os.path.join(DIR_RESULT, f"cut_report_{mode}.txt"), "w") as f:
        f.write(r["cut"]["detail"])                   # the full cut report of this mode (noise_cut)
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
                f"noise WS={r['noise']:.2e} env={r['noise_env']:.2e} -> {smoothing_text}; applied: {applied_text}\n")   # one line per mode



# ----------------------------------------------------------------
def top_term(shares, order, wanted_order):
    """
    The term with the largest share among the terms of one order (ORDER_1 or ORDER_2).
    ('—', 0.0) if there is no candidate. "_none" (nodes without a winner) never counts.
    Ties: the first term in the order of `shares` wins.
    Example: shares {"CI": 0.5, "CVd": 0.3, "CVId": 0.2}, wanted_order = ORDER_2 -> ("CVd", 0.3).
    """
    best_term, best_share = "—", 0.0
    for term, share in shares.items():
        if term == "_none" or order[term] != wanted_order:
            continue
        if best_term == "—" or share > best_share:
            best_term, best_share = term, share
    return best_term, best_share
    # Python note: a, b = x, y assigns two variables at once (here: the term and its share)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
# STEP 5: analysis per (grid, Am, mode, equation)
# ----------------------------------------------------------------
def run_one(eq, mode, Am, v, outdir, grid, variant="all", exclude=(), with_Gamma1p=False):
    """
    Analysis of one equation / mode / Am / variant on v. Prints the essentials; everything goes to files
    (one folder per combination: see "Outputs" in the module docstring).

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
    tag = f"{eq}_{mode}_Am_{Am:g}_{variant}"                        # e.g. Energy_F_Am_0.002_all_Gamma1p
    run_path = os.path.join(outdir, tag)                            # every file of this run: f"{run_path}_budgets.txt"...
    x = v["x"]
    omega2 = v["_meta"]["omega2"]
    Rstar = v["_meta"]["Rstar"]
    masks = region_masks(x, conv_zones, nonconv_zones, XLIM)        # {region: True inside}: WS = the whole window
    windows = region_windows(conv_zones, nonconv_zones, XLIM)       # {region: [(x_start, x_end), ...]}: for the budgets
    in_window = masks["WS"]
    print(f"\n--- {grid} | {tag} ---")

    # --- the terms (only the dimensionless ones, their order and their labels are used) ---
    _, t, _, _, order, labels, _ = build_terms_for_equation(eq, v=v, Am=Am, outdir=outdir, with_Gamma1p=with_Gamma1p)
    # Python note: "_" is the usual name for "a value I do not use" (here: the dimensional terms and the factors)
    excluded = [term for term in t if term in exclude]             # the terms REALLY removed in this equation (for the titles)
    t = drop(t, exclude)
    order = drop(order, exclude)
    labels = drop(labels, exclude)
    keys = list(t)

    np.savetxt(f"{run_path}_terms_dimless.txt", np.column_stack([x] + list(t.values())),
               header="x " + " ".join(keys), fmt="%.8e")

    # --- noise of each term inside the window: INFORMATION (the ranking of this run).
    #     The ONE suggestion of TERMS_EXCLUDE is STEP 10 (noisy_terms.txt, meter osc, as noise_cut).
    #     local_noise (robustness_functions) = the worst noise in ANY zone of the window, relative to
    #     the size of the whole term: it also sees terms that are noisy only in one zone (the core
    #     edge, an ionization zone), which noise_level (a median) would miss.
    #     TERMS_EXCLUDE itself has a physical reason (the terms with d(rho')/dr) and must be the same in
    #     every model of a grid, so that the "excluded_terms" variant means the same everywhere.
    noise_terms = {}
    for term in keys:
        noise_terms[term] = local_noise(t[term][in_window])
    ranking = sorted(noise_terms.items(), key=lambda item: -item[1])     # from the noisiest to the cleanest
    with open(f"{run_path}_noise_terms.txt", "w", encoding="utf-8") as f:
        f.write("Worst local noise of each term in the window (local_noise): INFORMATION only.\n"
                "The suggestion of TERMS_EXCLUDE is in noisy_terms.txt (STEP 10, meter osc, all modes and equations).\n")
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

    # 1) PP (point by point): dominance node by node, every region (screen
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

    # 2) IB (integrated budgets), every region (screen: only shell). All dimensionless: r -> x, rho0 -> rho0_norm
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

    # 3) OoM (orders of magnitude) + percentiles (screen: only WS). Kept in orders_by_region for the summary.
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

    # 4) transitions (file only), INSIDE THE WINDOW: outside it (the centre, the surface) the
    #    dominant order flips because of noise and of the central BC, not because of physics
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
    x_first_nl = regions_nl[0][0] if regions_nl else np.nan       # first sustained NL > L region (nan if none)
    summary = dict(model=NAME_MODEL, mass_msun=float(m["Mstar"] / m["const"]["MSUN"]),
                   omega2=omega2, lin_resid=lin_test["value"], n_transitions=len(trans),
                   x_first_nl=x_first_nl,
                   am_crit_min=float(np.nanmin(am_crit[in_window])),
                   noisiest_term=ranking[0][0], noisiest_noise=float(ranking[0][1]))   # see noise_terms.txt
    # where the worst node lives (the x whose node sets am_crit_min); nan if there is no worst node
    am_crit_in_window = am_crit[in_window]
    if not np.any(np.isfinite(am_crit_in_window)):       # critical_amplitude gives inf (never nan) where NL/L <= 0
        summary["am_crit_x"] = np.nan                    # inf everywhere: no NL contribution in the window, no worst node
    else:
        summary["am_crit_x"] = float(x[in_window][np.nanargmin(am_crit_in_window)])
    # Column names keep the short names orders (OoM), nbn (PP) and ib (IB): check_grid_independence,
    #   collect_grid.py and the fig_* scripts read them, and the old per_run_table.tsv files use them    
    for region in dom_reg:                      # every region with nodes (WS, CZ_all, CZ_1..., NCZ_all...)
        orders = orders_by_region[region]       # computed in 3): the same regions (both skip the empty ones)
        dominant = dominant_by_order(orders, order)
        summary[f"{region}_orders_L"] = dominant["term_1"]        # mean log10|T|
        summary[f"{region}_orders_L_val"] = dominant["val_1"]
        summary[f"{region}_orders_NL"] = dominant["term_2"]
        summary[f"{region}_orders_NL_val"] = dominant["val_2"]

        # percentiles of the leading terms (already computed by compute_orders)
        for term_key, order_label in ((dominant["term_1"], "L"), (dominant["term_2"], "NL")):
            for percentile in ("p5", "p50", "p95"):
                summary[f"{region}_orders_{order_label}_{percentile}"] = (orders[term_key][percentile]
                                                                          if term_key is not None else np.nan)

        for wanted_order, order_label in ((ORDER_1, "L"), (ORDER_2, "NL")):
            term, share = top_term(dom_reg[region]["shares"], order, wanted_order)
            summary[f"{region}_nbn_{order_label}"] = term                    # % of nodes
            summary[f"{region}_nbn_{order_label}_pct"] = 100 * share
            if region in budgets["shell"]:
                term, share = top_term(budgets["shell"][region], order, wanted_order)
            else:
                term, share = "—", np.nan
            summary[f"{region}_ib_{order_label}"] = term                     # % of the shell budget
            summary[f"{region}_ib_{order_label}_pct"] = 100 * share
        # Total L and NL shares of the integrated budget (ALL the terms of each order, not only the
        # dominant one), one per weighting scheme. Column names: ib (shell) | ibmass (mass) | ibuni (uniform).
        for weight, column in [("shell", "ib"), ("mass", "ibmass"), ("uniform", "ibuni")]:
            if region in budgets[weight]:
                linear_total = 0.0
                nonlinear_total = 0.0
                for term, share in budgets[weight][region].items():
                    if order[term] == ORDER_1:
                        linear_total = linear_total + share          # all the 1st-order terms together
                    elif order[term] == ORDER_2:
                        nonlinear_total = nonlinear_total + share    # all the 2nd-order terms together
                summary[f"{region}_{column}_L_total_pct"] = 100 * linear_total
                summary[f"{region}_{column}_NL_total_pct"] = 100 * nonlinear_total
            else:
                summary[f"{region}_{column}_L_total_pct"] = np.nan
                summary[f"{region}_{column}_NL_total_pct"] = np.nan
    shares_by_region = {}                       # only the shares of dom_reg (the node arrays "dom" are not kept)
    for region in dom_reg:
        shares_by_region[region] = dom_reg[region]["shares"]
    return dict(x=x, omega2=omega2, terms=t, order=order, labels=labels, excluded=excluded, ratio=ratio, sum_nl=sum_nl, sum_l=sum_l,
                summary=summary, budgets=budgets, shares=shares_by_region, orders=orders_by_region)
    

# ----------------------------------------------------------------
# STEPS 5 and 6: the analysis on the solver grid (5) and on the model grid (6).
# Nesting levels are marked in the comments. The two-panel thesis figures (FIG_terms per equation,
# FIG_all_NL per variant, FIG_NLratio all + excluded_terms) are saved in the folder of their combination.
# ----------------------------------------------------------------
packs = {}
for grid in ("solver", "model"):                                  # level 0
    num_step = 5 if grid == "solver" else 6
    banner(f"STEP {num_step}: Analysis on the {grid} grid")
    os.makedirs(os.path.join(DIR_RESULT, grid), exist_ok=True)   # the folder of this grid, BEFORE its first figure
    for mode, r in results.items():                               # level 1
        if grid == "solver":
            v = r["vars"]
        else:
            v = solver_grid_variables(m, r["sol"], r["omega2"], L_VALUE, x_grid=m["x"])
            in_window = (v["x"] >= XLIM[0]) & (v["x"] <= XLIM[1])
            v, _, _ = maybe_smooth(v, mode, "model", in_window)
            r["vars_model"] = v                                   # kept for the deltas of STEP 8 on the model grid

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
        for Am in AM_LIST:                                        # level 2
            for variant, excl, with_G1p in VARIANTS:              # level 3: all, excluded_terms, all_Gamma1p, excluded_terms_Gamma1p
                for eq in EQUATIONS:                              # level 4
                    outdir = os.path.join(DIR_RESULT, grid, f"Am_{Am:g}", variant, f"Mode_{mode}", eq)
                    os.makedirs(outdir, exist_ok=True)
                    packs[(grid, variant, Am, mode, eq)] = run_one(eq, mode, Am, v, outdir, grid, variant=variant,
                                                                   exclude=excl, with_Gamma1p=with_G1p)

                # ---- level 4: figures PER VARIANT (the 3 equations already done) ----
                if PLOTS and len(EQUATIONS) == 3:
                    mode_dir = os.path.dirname(outdir)            # .../Mode_<mode>
                    def path_variant(what, window, eq="3eq"):
                        """Path of a figure of this variant (make_name): the 3 equations together ("3eq") go in the
                        folder of the mode, one equation in the folder of that equation."""
                        if eq == "3eq":
                            folder = mode_dir
                        else:
                            folder = os.path.join(mode_dir, eq)
                        return os.path.join(folder, make_name(what, NAME_MODEL, Am, variant, grid, mode, window, eq) + ".png")

                    # titles: the 3 equations together -> the excluded terms of the 3 (union)
                    excluded_3eq = []
                    for e in EQUATIONS:
                        excluded_3eq = excluded_3eq + packs[(grid, variant, Am, mode, e)]["excluded"]
                    all_eqs = ", ".join(EQUATIONS)                 # "Continuity, Momentum, Energy"

                    def title_3eq(what, xlim):
                        """Title of the figures with the 3 equations of this variant (make_title)."""
                        return make_title(what, MODEL_LABEL, Am, variant, excluded_3eq, mode, r["omega2"], all_eqs,
                                          xlim=drawn_range(xlim, v["x"]), grid=grid)

                    # (a) the usual ones: all the NL terms, and the NL/L ratio of the 3 equations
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
                                      

                    # (b) FIG_terms per equation -> folder of the equation
                    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]   # same palette as plot_terms_log
                    for e in EQUATIONS:
                        pack = packs[(grid, variant, Am, mode, e)]
                        texts = legend_labels(list(pack["terms"]), pack["order"], pack["labels"])   # " (2nd order)": both orders here
                        curves = []
                        for i, term in enumerate(pack["terms"]):
                            linestyle = "--" if pack["order"][term] == ORDER_2 else "-"
                            curves.append((_log10_or_nan(pack["terms"][term]),
                                           cycle[i % len(cycle)], linestyle, texts[term]))
                        plot_two_panel(curves, v["x"],
                                       path_variant("Terms", "fullzoom", eq=e),   # full star + zoom below, in one figure
                                       zones=conv_zones, yscale="linear", ylabel=r"$\log_{10}|T_i|$",
                                       title=make_title("Terms", MODEL_LABEL, Am, variant, pack["excluded"], mode,
                                                        pack["omega2"], e, xlim=drawn_range(None, v["x"]), grid=grid),
                                       robust_ylim=True)

                    # (c) FIG_all_NL: 2nd-order terms of the 3 equations (dimensionless) -> folder of the mode
                    curves = []
                    for e in EQUATIONS:
                        pack = packs[(grid, variant, Am, mode, e)]
                        keys_nl = [term for term in pack["terms"] if pack["order"][term] == ORDER_2]
                        for i, term in enumerate(keys_nl):
                            curves.append((_log10_or_nan(pack["terms"][term]), family_color(e.lower(), i, len(keys_nl)),
                                           LINESTYLE_BY_FAMILY[e.lower()], pack["labels"].get(term, term)))   # only NL: no "(2nd order)"
                    plot_two_panel(curves, v["x"],
                                   path_variant("NLterms", "fullzoom"),   # full star + zoom below, in one figure
                                   zones=conv_zones, yscale="linear", ylabel=r"$\log_{10}|T_i|$",
                                   title=title_3eq("Nonlinear terms", None), robust_ylim=True)

                    # (d) EVERY term of the 3 equations (one row each), whole star + zoom, formulas in the legend
                    families_3eq = {}
                    for e in EQUATIONS:
                        pack = packs[(grid, variant, Am, mode, e)]
                        families_3eq[e] = (pack["terms"], pack["order"], pack["labels"])
                    plot_terms_3eq(families_3eq, v["x"], path_variant("Terms", "fullzoom"),
                                   zones=conv_zones, title=title_3eq("Terms", None))

                    # (e) local ratio of the 3 equations + Gamma1, CZs shaded and ionization zones hatched
                    plot_ratio_gamma1(ratios, v["x"], v["Gamma10"], path_variant("LocalRatio_Gamma1", "fullzoom"),
                                      zones_conv=conv_zones, zones_ion=ion_zones,
                                      title=title_3eq(r"Local ratio and $\Gamma_1$", None))

            # ---- level 3: FIG_NLratio, all + excluded_terms together, once with Gamma1' = 0 and once with Gamma1' ----
            if PLOTS and len(EQUATIONS) == 3:
                for variant_all, variant_excluded in (("all", "excluded_terms"), ("all_Gamma1p", "excluded_terms_Gamma1p")):
                    if variant_all not in VARIANT_NAMES or variant_excluded not in VARIANT_NAMES:
                        continue                                   # this pair is not in config.VARIANTS: no figure
                    curves = []
                    excluded_3eq = []                              # the excluded terms of the 3 equations (title)
                    for e in EQUATIONS:
                        excluded_3eq = excluded_3eq + packs[(grid, variant_excluded, Am, mode, e)]["excluded"]
                        ratio_all = packs[(grid, variant_all, Am, mode, e)]["ratio"]
                        curves.append((np.where(ratio_all > 0, ratio_all, np.nan), EQ_COLORS[e], "-", f"{e} (all)"))
                        ratio_excluded = packs[(grid, variant_excluded, Am, mode, e)]["ratio"]
                        if not np.allclose(ratio_excluded, ratio_all, equal_nan=True):   # Momentum: nothing excluded
                            curves.append((np.where(ratio_excluded > 0, ratio_excluded, np.nan), EQ_COLORS[e], "--",
                                           rf"{e} (no $\partial\hat\rho'/\partial\hat r$)"))
                    plot_two_panel(curves, v["x"],
                                   os.path.join(DIR_RESULT, grid, f"Am_{Am:g}",           # both variants of the pair in one figure
                                                make_name("LocalRatio", NAME_MODEL, Am, f"{variant_all}_vs_{variant_excluded}",
                                                          grid, mode, "fullzoom", "3eq") + ".png"),
                                   zones=conv_zones, hline=1,
                                   ylabel=r"$\Sigma|T_{2nd}|/\Sigma|T_{1st}|$",
                                   title=make_title("Local ratio", MODEL_LABEL, Am,
                                                    f"{variant_title(variant_all)} vs {variant_title(variant_excluded, excluded_3eq)}",
                                                    mode=mode, omega2=r["omega2"], eq=", ".join(EQUATIONS),
                                                    xlim=drawn_range(None, v["x"]), grid=grid))

    # ---- level 1, after ALL the modes of this grid: the local ratio of every mode together, per Am and variant ----
    if PLOTS:
        for Am in AM_LIST:
            for variant in VARIANT_NAMES:
                ratios_by_mode = {}                                # {mode: (x, {equation: R(x)})}: each mode with its own x
                for mode in results:
                    ratios_of_mode = {}
                    for e in EQUATIONS:
                        ratios_of_mode[e] = packs[(grid, variant, Am, mode, e)]["ratio"]
                    ratios_by_mode[mode] = (packs[(grid, variant, Am, mode, EQUATIONS[0])]["x"], ratios_of_mode)
                excluded_3eq = []                                  # the excluded terms of the 3 equations (title), the same for every mode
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
# STEP 7: check of the hypothesis Gamma1' = 0 (Energy equation)
#   Compares Energy WITHOUT Gamma1' (variant "all", Gamma1 frozen) against the 2 Gamma1' terms computed
#   by the independent module gamma1_prime.py, and checks that those are the SAME as the Gamma1' terms
#   of variant "all_Gamma1p" of the pipeline. Needs both variants and the Energy equation.
#   Both grids (solver and model) and every region (WS, CZ_*, NCZ_*, ION = all the ionization zones together,
#   ION_1, ION_2... = each one alone) since 07-11-2026; the consistency check is saved in gamma1p_consistency.txt.
# ----------------------------------------------------------------
banner("STEP 7: Gamma1' = 0 check")
if not ("all" in VARIANT_NAMES and "all_Gamma1p" in VARIANT_NAMES and "Energy" in EQUATIONS):
    print("  STEP 7 skipped: it needs the variants 'all' and 'all_Gamma1p' (config.VARIANTS) and 'Energy' in EQUATIONS")
else:
    consistency_lines = ["Gamma1' terms: pipeline (variant all_Gamma1p) vs gamma1_prime.py (path p), max rel diff (OK if < 1e-12)",
                         f"  {'grid':8s}{'mode':6s}{'Am':>8s}  {'status':6s}{'max rel diff':>14s}"]
    for grid in ("solver", "model"):                                      # both grids (decision 07-11-2026)
        for mode, r in results.items():
            if grid == "solver":
                v = r["vars"]                                            # variables of this mode on the solver grid
            else:
                v = r["vars_model"]                                      # the same on the model grid (STEP 6)
            # the regions of the check: every region of the analysis + the ionization zones (all together and one by one)
            check_regions = region_masks(v["x"], conv_zones, nonconv_zones, XLIM)   # WS, CZ_all, CZ_n, NCZ_all, NCZ_n
            in_ionization = np.zeros(v["x"].size, dtype=bool)                # True inside any ionization zone
            ion_zones_text = []                                                  # "ION_1 = He II, x in [a, b]" for the file headers
            for zone_number, zone in enumerate(ion_zones, 1):
                in_zone = (v["x"] >= zone["x_start"]) & (v["x"] <= zone["x_end"])
                check_regions[f"ION_{zone_number}"] = in_zone & check_regions["WS"]
                in_ionization = in_ionization | in_zone
                ion_zones_text.append(f"ION_{zone_number} = {zone['species']}, x in [{zone['x_start']:.4f}, {zone['x_end']:.4f}]")
            check_regions["ION"] = in_ionization & check_regions["WS"]       # every ionization zone together
            regions_header = "Ionization zones: " + ("; ".join(ion_zones_text) if ion_zones_text else "none")

            # --- noise of dGamma10_dr: the ONLY numerical ingredient of Gamma1' (does not depend on Am) ---
            lines = [f"Noise of dGamma10/dr (local_noise, scale = max|dGamma10/dr|; NOISE_MAX = {NOISE_MAX}) — mode {mode}, {grid} grid",
                     regions_header]
            for region, mask in check_regions.items():
                if mask.sum() < MIN_NODES:                                   # too few nodes: no statement
                    lines.append(f"  {region:8s}: only {int(mask.sum())} nodes -> not measured")
                    continue
                dGamma1_region = v["dGamma10_dr"][mask]
                noise_dGamma1 = local_noise(dGamma1_region, scale=np.max(np.abs(dGamma1_region)))   # scale = max|y|: the MAD collapses for this curve (see local_noise)
                flag = "  <-- NOISY: Gamma1' terms inherit this noise" if noise_dGamma1 > NOISE_MAX else ""
                lines.append(f"  {region:8s}: {noise_dGamma1:.4e}  ({int(mask.sum())} nodes){flag}")
            text = "\n".join(lines)
            print(text)
            with open(os.path.join(DIR_RESULT, grid, f"dgamma1_dr_noise_{mode}.txt"), "w", encoding="utf-8") as f:
                f.write(text + "\n")

            for Am in AM_LIST:
                pack_frozen = packs[(grid, "all", Am, mode, "Energy")]           # dimensionless Energy terms, Gamma1' = 0
                energy_terms_frozen = drop(pack_frozen["terms"], Gamma1p_KEYS)   # Energy WITHOUT Gamma1': the frozen reference
                energy_order_frozen = drop(pack_frozen["order"], Gamma1p_KEYS)
                energy_labels_frozen = drop(pack_frozen["labels"], Gamma1p_KEYS)
                mode_dir = os.path.join(DIR_RESULT, grid, f"Am_{Am:g}", "all", f"Mode_{mode}")
                outdir = os.path.join(mode_dir, "Energy")
                tag = f"{mode}_Am_{Am:g}"
                run_gamma1_check(m, v, energy_terms_frozen, energy_order_frozen, check_regions, Am, outdir, tag=tag,
                                 zones_ion=ion_zones)

                # --- the 2 new terms with the reference path "p" (independent module gamma1_prime.py) ---
                Gamma1p = gamma1_prime(m, v)["p"]
                _, Gamma1p_terms = terms_gamma1_prime(v, Gamma1p, Am)            # keep only the dimensionless ones

                # --- consistency: the Gamma1' terms of variant all_Gamma1p must be the SAME as the independent ones ---
                pack_Gamma1p = packs[(grid, "all_Gamma1p", Am, mode, "Energy")]   # Energy WITH the 2 Gamma1' terms
                deviations = []                                   # one relative deviation per Gamma1' term
                for term in Gamma1p_KEYS:
                    deviations.append(np.nanmax(np.abs(pack_Gamma1p["terms"][term] - Gamma1p_terms[term]))
                                      / np.nanmax(np.abs(Gamma1p_terms[term])))
                max_deviation = np.max(deviations)                # np.max (not max): a nan gives nan, never 0
                status = "OK" if max_deviation < 1e-12 else "FAIL"    # nan < 1e-12 is False -> FAIL
                print(f"[{status}] Gamma1' terms ({grid} grid): pipeline (all_Gamma1p) vs gamma1_prime.py (path p), "
                      f"max rel diff = {max_deviation:.4e} (< 1e-12)")
                consistency_lines.append(f"  {grid:8s}{mode:6s}{Am:>8g}  {status:6s}{max_deviation:>14.4e}")

                # --- (a) orders of magnitude: Energy terms + new terms, in every region -> txt ---
                all_energy_terms = dict(energy_terms_frozen, **Gamma1p_terms)   # frozen Energy + the 2 Gamma1' terms
                # Python note: dict(a, **b) is a new dict with the entries of a and then those of b
                lines = [regions_header, ""]
                for region, mask in check_regions.items():
                    if not mask.any():                                   # a zone outside the window (e.g. NCZ above X_CUT_SUP)
                        lines += [f"{region}: 0 nodes in the working window -> not measured", ""]   # said, not skipped silently
                        continue
                    orders = compute_orders(all_energy_terms, mask)
                    lines.append(f"Orders of magnitude log10|T| — {tag} — {grid} grid — {region} ({int(mask.sum())} nodes)  [Gamma1' path p]")
                    lines.append(f"  {'term':12s}{'mean':>10s}{'p5':>10s}{'p50':>10s}{'p95':>10s}{'max':>10s}")
                    for term, stats in orders.items():
                        lines.append(f"  {term:12s}{stats['mean']:10.4f}{stats['p5']:10.4f}{stats['p50']:10.4f}"
                                     f"{stats['p95']:10.4f}{stats['max']:10.4f}")
                    lines.append("")
                text = "\n".join(lines)
                print(text)
                with open(os.path.join(outdir, f"Gamma1p_{tag}_orders.txt"), "w", encoding="utf-8") as f:
                    f.write(text)

                if PLOTS:
                    # --- (b) All NL terms: WITHOUT Gamma1' and WITH Gamma1' (2 new terms) ---
                    families = {}
                    for e in EQUATIONS:
                        pack = packs[(grid, "all", Am, mode, e)]
                        families[e.lower()] = (drop(pack["terms"], Gamma1p_KEYS), drop(pack["order"], Gamma1p_KEYS),
                                               drop(pack["labels"], Gamma1p_KEYS))      # drop only acts on Energy
                    families_Gamma1p = dict(families)                                     # copy: families stays without Gamma1'
                    energy_terms, energy_order, energy_labels = families["energy"]       # Energy WITHOUT Gamma1'
                    energy_terms = dict(energy_terms)                                     # copies: families["energy"] is not touched
                    energy_order = dict(energy_order)
                    energy_labels = dict(energy_labels)
                    energy_terms.update(Gamma1p_terms)                                    # + the 2 Gamma1' terms, at the end
                    energy_order.update({term: ORDER_2 for term in Gamma1p_terms})        # both are 2nd order
                    energy_labels.update(Gamma1p_LABELS)
                    families_Gamma1p["energy"] = (energy_terms, energy_order, energy_labels)   # Gamma1' terms = energy family
                    all_eqs = ", ".join(EQUATIONS)
                    for families_to_plot, variant_shown in ((families, "all"), (families_Gamma1p, "all_Gamma1p")):   # without / with Gamma1'
                        for win, xlim in X_WINDOWS.items():                                     # full, zoom, env
                            plot_all_nonlinear_terms(families_to_plot, v["x"], r["omega2"],
                                                     os.path.join(mode_dir, make_name("Gamma1p_check_NLterms", NAME_MODEL, Am, variant_shown,
                                                                                      grid, mode, win, "3eq") + ".png"),
                                                     zones=conv_zones, xlim=xlim,
                                                     title=make_title("Nonlinear terms", MODEL_LABEL, Am, variant_shown,
                                                                      mode=mode, omega2=r["omega2"], eq=all_eqs,
                                                                      xlim=drawn_range(xlim, v["x"]), grid=grid))

                    # --- (c) ALL Energy terms (1st + 2nd order): WITHOUT and WITH the 2 Gamma1' terms ---
                    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]         # same palette as FIG_terms
                    texts = legend_labels(list(energy_terms_frozen), energy_order_frozen, energy_labels_frozen)   # both orders: " (2nd order)"
                    curves = []
                    for i, term in enumerate(energy_terms_frozen):                     # the 10 usual Energy terms
                        linestyle = "--" if energy_order_frozen[term] == ORDER_2 else "-"
                        curves.append((_log10_or_nan(energy_terms_frozen[term]), cycle[i % len(cycle)], linestyle,
                                       texts[term]))
                    curves_Gamma1p = list(curves)                                      # copy: curves stays without Gamma1'
                    for term, colour in zip(Gamma1p_KEYS, ("tab:green", "darkgreen")):
                        curves_Gamma1p.append((_log10_or_nan(Gamma1p_terms[term]), colour, ":",
                                               Gamma1p_LABELS[term] + " (2nd order)"))  # both orders in this figure
                    for curve_list, variant_shown in ((curves, "all"), (curves_Gamma1p, "all_Gamma1p")):   # without / with Gamma1'
                        plot_two_panel(curve_list, v["x"],
                                       os.path.join(outdir, make_name("Gamma1p_check_Terms", NAME_MODEL, Am, variant_shown,
                                                                      grid, mode, "fullzoom", "Energy") + ".png"),
                                       zones=conv_zones, yscale="linear", ylabel=r"$\log_{10}|T_i|$",
                                       title=make_title("Terms", MODEL_LABEL, Am, variant_shown, mode=mode,
                                                        omega2=r["omega2"], eq="Energy",
                                                        xlim=drawn_range(None, v["x"]), grid=grid),
                                       robust_ylim=True)

    # the consistency check of every grid, mode and Am, in one file (before 07-11-2026 it was only printed)
    with open(os.path.join(DIR_RESULT, "gamma1p_consistency.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(consistency_lines) + "\n")


# ----------------------------------------------------------------
# STEP 8: NL corrections (see delta_eigenfunctions.py).
#   (1) Momentum projection + floor and (2) Momentum Newton: only the NL terms of Momentum, the SAME in
#       every variant (Momentum has no d(rho')/dr nor Gamma1' terms): computed once, with variant "all".
#   For EVERY variant of config.VARIANTS, with the 3 equations:
#   (3) projection on the solver grid, (3m) the same on the model grid (it must agree with (3): a
#       grid-independence test of delta omega2), (4) Newton (solver grid only: it solves on sol.x).
#   Window: XLIM, the same as the whole analysis (decision 06-10-2026; see the header of
#   delta_eigenfunctions.py: delta omega2 depends on x_cut_sup, quote it with the window).
# ----------------------------------------------------------------
banner("STEP 8: delta omega2 (NL corrections)")
lines_d = []
rows_d = []

has_the_three = "Continuity" in EQUATIONS and "Momentum" in EQUATIONS and "Energy" in EQUATIONS
if not has_the_three:
    print("STEP 8 skipped: it needs Continuity, Momentum and Energy in EQUATIONS")
else:
    for mode, r in results.items():
        omega2_mode = r["omega2"]
        for Am in AM_LIST:
            t = packs[("solver", "all", Am, mode, "Momentum")]["terms"]

            # (1) projection, Momentum only, + floor
            delta_momentum = delta_omega2_motion(r["vars"], t, window=XLIM)                       # <- window
            linear_forces = -(t["TermMIVd"] + t["TermMVd"] + t["TermMVId"])     # the LINEAR forces of Momentum (pressure + gravity)
            omega2_floor = -delta_omega2_motion(r["vars"], {"TermMIId": linear_forces}, window=XLIM, full_inertia=False)   # the linear forces as the only "NL" term (missing ones count as 0)
            floor = omega2_floor / omega2_mode - 1                                # the numerical floor: it must be ~0
            dnu = delta_nu_uHz(delta_momentum, omega2_mode, m["sigmadyn"])
            P0 = 2 * np.pi / (np.sqrt(omega2_mode) * m["sigmadyn"]) / 86400          # uncorrected period, days
            P1 = 2 * np.pi / (np.sqrt(omega2_mode + delta_momentum) * m["sigmadyn"]) / 86400      # period with omega2 + delta (upper bound), days
            lines_d.append(f"{mode:>3s} Am={Am:g}: omega2={omega2_mode:.6f}  omega2+delta={omega2_mode + delta_momentum:.6f}  "
                           f"P={P0:.6f}->{P1:.6f} d  (upper bound of the NL effect, NOT a corrected period)")
            lines_d.append(f"    (1) projection: delta_omega2={delta_momentum:.3e}  delta/omega2={delta_momentum / omega2_mode:.3e}  dnu={dnu:+.4f} uHz"
                            f"  |  floor: deviation={floor:.1e}  signal/floor={abs(delta_momentum / omega2_mode / floor):.1f}")

            # (2) Newton, Momentum only
            newton_momentum = newton_step_motion(m, r["sol"], r["vars"], t, window=XLIM)                       # <- window
            parts_dy = []
            for i in range(4):
                rel = np.max(np.abs(newton_momentum["delta_y"][i])) / np.max(np.abs(r["sol"].y[i]))
                parts_dy.append(f"dy{i + 1}={rel:.1e}")
            dy_rel = "  ".join(parts_dy)
            lines_d.append(f"    (2) Newton:     delta_omega2={newton_momentum['delta_omega2']:.3e}  diff vs (1)={abs(newton_momentum['delta_omega2'] / delta_momentum - 1):.1e}"
                           f"  success={newton_momentum['success']}  |  {dy_rel}")
            np.savetxt(os.path.join(DIR_RESULT, f"delta_y_{mode}_Am_{Am:g}.txt"), np.column_stack([r["sol"].x, newton_momentum["delta_y"].T]),
                       header="x dy1 dy2 dy3 dy4   Newton, source = NL terms of Momentum", fmt="%.8e")
            if PLOTS:
                for win, xlim in X_WINDOWS.items():
                    plot_delta_y(r["sol"], newton_momentum["delta_y"], omega2_mode, newton_momentum["delta_omega2"],
                                 os.path.join(DIR_RESULT, make_name("deltay", NAME_MODEL, Am, None, "solver", mode, win,
                                                           "Momentum") + ".png"), zones=conv_zones, xlim=xlim,
                                 title=make_title(rf"$\delta y$ (Newton), $\delta\omega^2$ = {newton_momentum['delta_omega2']:.3e}",
                                                  MODEL_LABEL, Am, mode=mode, omega2=omega2_mode, eq="Momentum",
                                                  xlim=drawn_range(xlim, r["sol"].x), grid="solver"))

            # (3), (3m), (4): the three equations, for every variant
            for variant, _, _ in VARIANTS:
                terms_C = packs[("solver", variant, Am, mode, "Continuity")]["terms"]   # solver grid
                terms_M = packs[("solver", variant, Am, mode, "Momentum")]["terms"]
                terms_E = packs[("solver", variant, Am, mode, "Energy")]["terms"]
                model_terms_C = packs[("model", variant, Am, mode, "Continuity")]["terms"]    # model grid
                model_terms_M = packs[("model", variant, Am, mode, "Momentum")]["terms"]
                model_terms_E = packs[("model", variant, Am, mode, "Energy")]["terms"]

                # (3) projection with the three equations, solver grid
                delta_solver = delta_omega2_all(r["vars"], terms_C, terms_M, terms_E, window=XLIM)                          # <- window
                lines_d.append(f"    [{variant}] (3)  solver grid: total={delta_solver['total']:.3e}  motion={delta_solver['motion']:.3e}  "
                               f"pressure={delta_solver['pressure']:.3e}  gravity={delta_solver['gravity']:.3e}  density={delta_solver['density']:.3e}")
                

                # (3m) the same on the model grid: it must agree with (3)
                delta_model = delta_omega2_all(r["vars_model"], model_terms_C, model_terms_M, model_terms_E, window=XLIM)                    # <- window
                lines_d.append(f"    [{variant}] (3m) model grid:  total={delta_model['total']:.3e}  diff vs (3)={abs(delta_model['total'] / delta_solver['total'] - 1):.1e}")

                # (4) Newton with the three equations (the final delta y), solver grid
                newton_all = newton_step_all(m, r["sol"], r["vars"], terms_C, terms_M, terms_E, window=XLIM)              # <- window
                lines_d.append(f"    [{variant}] (4)  Newton:      delta_omega2={newton_all['delta_omega2']:.3e}  "
                               f"diff vs (3)={abs(newton_all['delta_omega2'] / delta_solver['total'] - 1):.1e}  success={newton_all['success']}")
                np.savetxt(os.path.join(DIR_RESULT, f"delta_y_3eq_{mode}_Am_{Am:g}_{variant}.txt"),
                           np.column_stack([r["sol"].x, newton_all["delta_y"].T]),
                           header=f"x dy1 dy2 dy3 dy4   Newton, source = NL terms of the 3 equations, variant {variant}",
                           fmt="%.8e")
                if PLOTS:
                    excluded_3eq = []                              # the excluded terms of the 3 equations (title)
                    for e in ("Continuity", "Momentum", "Energy"):
                        excluded_3eq = excluded_3eq + packs[("solver", variant, Am, mode, e)]["excluded"]
                    for win, xlim in X_WINDOWS.items():
                        plot_delta_y(r["sol"], newton_all["delta_y"], omega2_mode, newton_all["delta_omega2"],
                                     os.path.join(DIR_RESULT, make_name("deltay", NAME_MODEL, Am, variant, "solver", mode, win,
                                                               "3eq") + ".png"),
                                     zones=conv_zones, xlim=xlim,
                                     title=make_title(rf"$\delta y$ (Newton), $\delta\omega^2$ = {newton_all['delta_omega2']:.3e}",
                                                      MODEL_LABEL, Am, variant, excluded_3eq, mode, omega2_mode,
                                                      "Continuity, Momentum, Energy", xlim=drawn_range(xlim, r["sol"].x),
                                                      grid="solver"))

                # omega2 + delta (upper bound) and detectability (solver grid, three equations)
                dnu_all = delta_nu_uHz(delta_solver["total"], omega2_mode, m["sigmadyn"])
                lines_d.append(f"    [{variant}] omega2+delta = {omega2_mode + delta_solver['total']:.6f}   "
                               f"dnu = {dnu_all:+.4f} uHz  (upper bound)")
                lines_d.append(detectability(dnu_all, k=2.5))

                # table: one row per (grid, variant, mode, Am). The model grid has no Newton -> nan
                for grid_of_row, delta_result, newton in (("solver", delta_solver, newton_all["delta_omega2"]), ("model", delta_model, np.nan)):
                    rows_d.append(dict(model=NAME_MODEL, grid=grid_of_row, variant=variant, mode=mode, Am=Am, omega2=omega2_mode,
                                       motion=delta_result["motion"], density=delta_result["density"], pressure=delta_result["pressure"],
                                       gravity=delta_result["gravity"], total=delta_result["total"], newton=newton, rel=delta_result["total"] / omega2_mode,
                                       dnu_uHz=delta_nu_uHz(delta_result["total"], omega2_mode, m["sigmadyn"])))

if lines_d:
    print("\n".join(lines_d))
    with open(os.path.join(DIR_RESULT, "delta_omega2.txt"), "w", encoding="utf-8") as f:
        f.write(f"NL corrections (convention |e^{{i sigma t}}| = 1: an upper bound). Window x in [{XLIM[0]:g}, {XLIM[1]:g}] "   # <- f-string
                "(XLIM, the same as the whole analysis), full inertia.\n"
                "(1)(2): only the NL terms of Momentum (the same in every variant). floor = projection of the linear\n"
                "terms, it must give back omega2. (3)(4): the three equations, for every variant; (3m) = (3) on the\n"
                "model grid. Newton must agree with its projection: (2) with (1), (4) with (3); (3m) must agree with (3).\n"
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
# STEP 9: grid independence (solver vs model) and exclusion identity (all vs excluded_terms)
# ----------------------------------------------------------------
banner("STEP 9: Grid independence (solver vs model) and exclusion identity")
grid_tests = []
excl_tests = []
for (grid, variant, Am, mode, eq), pack in packs.items():
    if grid == "solver":                                                 # every variant: also 'all' and 'all_Gamma1p', with the d(rho')/dr terms (CVd, EIXd)
        test = check_grid_independence(pack, packs[("model", variant, Am, mode, eq)])
        test["ctx"] = f"{variant} {mode} {eq} Am={Am:g}"
        report(test, test["ctx"])
        grid_tests.append(test)
    if variant in ("all", "all_Gamma1p"):                                 # each 'all' against its 'excluded_terms'
        partner_variant = variant.replace("all", "excluded_terms")       # "all" -> "excluded_terms", "all_Gamma1p" -> "excluded_terms_Gamma1p"
        if partner_variant not in VARIANT_NAMES:
            continue                                                      # its partner is not in config.VARIANTS
        masks_ws = region_masks(pack["x"], conv_zones, nonconv_zones, XLIM)["WS"]
        test = check_exclusion_identity(pack, packs[(grid, partner_variant, Am, mode, eq)], TERMS_EXCLUDE, masks_ws)
        test["ctx"] = f"{grid} {variant} {mode} {eq} Am={Am:g}"
        report(test, test["ctx"])
        excl_tests.append(test)

# ----------------------------------------------------------------
# STEP 10: noisy terms: a suggestion of TERMS_EXCLUDE for the next run
# ----------------------------------------------------------------
banner("STEP 10: Noisy terms (suggestion of TERMS_EXCLUDE)")
if "all" not in VARIANT_NAMES:
    print("  STEP 10 skipped: it needs the variant 'all' (every term) in config.VARIANTS")
else:
    worst_osc = {}                                                    # term -> (osc, x, mode, eq): the worst over modes and equations
    for mode in results:
        for eq in EQUATIONS:
            pack = packs[("solver", "all", AM_LIST[0], mode, eq)]    # 'all' has every term; osc does not depend on Am
            in_window_pack = (pack["x"] >= XLIM[0]) & (pack["x"] <= XLIM[1])   # same analysis window as the rest of the run
            for term, osc, x_osc in noisy_terms(pack["terms"], pack["x"], in_window_pack):
                if term not in worst_osc or osc > worst_osc[term][0]:
                    worst_osc[term] = (osc, x_osc, mode, eq)

    noisy = sorted(term for term in worst_osc if worst_osc[term][0] > OSC_TERM_MAX)
    suggested = set(noisy) | {term[:-1] for term in noisy if term.endswith("d")}   # dimensionless (...d) + dimensional names


    def as_python_set(terms):
        """Text of a set of term names, ready to paste in config.py. The empty set is "set()": "{}" is an empty DICT."""
        if not terms:
            return "set()"
        return "{" + ", ".join(f'"{term}"' for term in sorted(terms)) + "}"


    lines = [f"Noisy terms: worst box-oscillation (osc, same meter as cut_report) in x in [{XLIM[0]:.3g}, {XLIM[1]:.3g}]",
             f"solver grid, variant 'all', threshold osc > {OSC_TERM_MAX}",
             f"  {'term':<12}{'osc':>6}{'x':>8}  {'mode':<5}equation"]
    for term, (osc, x_osc, mode, eq) in sorted(worst_osc.items(), key=lambda item: -item[1][0]):   # noisiest first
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
    # Python note: in "for term, (osc, x_osc, mode, eq) in ...", each value is a tuple of 4 that is
    #   unpacked directly into 4 names (the parentheses say: this second item has 4 parts)

# ----------------------------------------------------------------
# STEP 11: summary of the run
# ----------------------------------------------------------------
banner("STEP 11: Summary")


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
    # ---------- identifying header: what run, what star, what settings ----------
    # .get(..., nan): a loader that does not give Teff, XC or L (e.g. GYRE, PPMstar) prints nan, it does not stop the run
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

    consistency_path = os.path.join(DIR_RESULT, "gamma1p_consistency.txt")   
    if os.path.exists(consistency_path):                                     # no file if STEP 7 did not run
        f.write("\nGAMMA1' CONSISTENCY (STEP 7)\n")
        with open(consistency_path, encoding="utf-8") as consistency_file:   # another name: f is summary.txt
            f.write(consistency_file.read())

    section(f, "PER-RUN TABLE (readable)")          # the readable one DOES go into the summary
    f.write(summary_long(packs))

# the machine-readable table in its own file (collect_grid.py reads it)
with open(os.path.join(DIR_RESULT, "per_run_table.tsv"), "w", encoding="utf-8") as ftsv:
    ftsv.write(summary_table(packs))

print(f"summary  -> {os.path.join(DIR_RESULT, 'summary.txt')}")
print(f"per-run  -> {os.path.join(DIR_RESULT, 'per_run_table.tsv')}")
# the variants side by side: every term, every region, one column per variant (tables/)
tables_dir = os.path.join(DIR_RESULT, "tables")
os.makedirs(tables_dir, exist_ok=True)
regions_text = f"Regions (x = r/R, inside the window XLIM = [{XLIM[0]:g}, {XLIM[1]:g}]; WS = the whole window):\n"
for region, parts in region_windows(conv_zones, nonconv_zones, XLIM).items():
    regions_text += f"  {region:8s} " + "  ".join(f"[{x_start:.4f}, {x_end:.4f}]" for x_start, x_end in parts) + "\n"
for metric in ("IB", "PP", "OoM"):
    with open(os.path.join(tables_dir, f"variants_{metric}.txt"), "w", encoding="utf-8") as f:   # variants_IB.txt ...
        f.write(f"RUN {NAME_MODEL} ({MODEL_CODE})\n" + regions_text + "\n" + variants_table(packs, VARIANT_NAMES, metric))
with open(os.path.join(tables_dir, "variants_all.tsv"), "w", encoding="utf-8") as f:
    f.write(variants_tsv(packs, VARIANT_NAMES))
print(f"variants -> {tables_dir}")

# the dominant and the second term of every region, every mode and variant side by side (summary_modes_variants/)
summary_dir = os.path.join(DIR_RESULT, "summary_modes_variants")
os.makedirs(summary_dir, exist_ok=True)
for metric in ("IB", "PP", "OoM"):
    with open(os.path.join(summary_dir, f"{metric}_modes_variants.txt"), "w", encoding="utf-8") as f:   # IB_modes_variants.txt ...
        f.write(f"RUN {NAME_MODEL} ({MODEL_CODE})\n" + regions_text + "\n" + modes_variants_table(packs, VARIANT_NAMES, metric))
print(f"modes and variants -> {summary_dir}")

# quicklook: ONE PDF to look at the whole run (texts first, then the key figures). Built from what this run
#   already wrote: nothing is computed again. A figure that was not made (PLOTS = False) is skipped.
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
for title, file_path in (("Gamma1' consistency (STEP 7)", os.path.join(DIR_RESULT, "gamma1p_consistency.txt")),
                         ("Zones (STEP 2)", os.path.join(DIR_RESULT, f"CZ_{NAME_MODEL}.txt")),
                         ("IB: dominant and second term", os.path.join(summary_dir, "IB_modes_variants.txt")),
                         ("PP: dominant and second term", os.path.join(summary_dir, "PP_modes_variants.txt")),
                         ("OoM: dominant and second term", os.path.join(summary_dir, "OoM_modes_variants.txt"))):
    if os.path.exists(file_path):                                  # e.g. no gamma1p_consistency.txt if STEP 7 was skipped
        with open(file_path, encoding="utf-8") as f:
            text_pages.append((title, f.read()))
Am_quicklook = AM_LIST[0]                                          # the figures of the first Am, solver grid, variant all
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