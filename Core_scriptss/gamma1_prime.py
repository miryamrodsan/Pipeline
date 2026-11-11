"""
gamma1_prime.py

Purpose:
    INDEPENDENT check of the Gamma1' terms of the energy equation (and of the hypothesis Gamma1' = 0).
    Since 30-09-2026 the two Gamma1' terms are part of the pipeline: equations_functions.terms_energy
    adds them in the *_Gamma1p variants of config.VARIANTS (with_Gamma1p=True), with Gamma1' =
    variables["Gamma1p"] from grid_functions.solver_grid_variables (path "p"). This module recomputes
    them on its own, by two paths (p and rho), and gives: the exact identity, the slope bound, the nodes
    where the 2nd-order expansion breaks, and statistics per region.
    run_model STEP 7 (called STEP 5d before 07-10-2026) calls it with the Energy terms of variant "all"
    (WITHOUT Gamma1') and checks that the Gamma1' terms of variant "all_Gamma1p" equal the ones computed
    here (max rel. diff < 1e-12).

Author:
    Miriam <surname>

Created:
    <YYYY-MM-DD>

Input:
    In memory: the model dict, the dict of solver_grid_variables, the dimensionless Energy terms of variant
    "all" and their order labels, the region masks, Am, and (optional) the ionization zones.

Output:
    run_gamma1_check writes, in outdir:
        Gamma1p_<tag>_report.txt         the report printed on screen
        Gamma1p_<tag>_dimensional.txt    r, x, dG1_dr and, for each path: G1p, TermEXI, TermEXII (cgs)
        Gamma1p_<tag>_dimensionless.txt  the same with TermEXId, TermEXIId
    and returns dict(G1p, stats, identity, paths_diff, text).

How to run:
    Not run by itself: import it.
        from gamma1_prime import run_gamma1_check
        result = run_gamma1_check(model, v, energy_terms, order, masks, Am=0.002, outdir="results",
                                  tag="F", zones_ion=ion_zones)
    run_model.py calls it in STEP 7. Exact tests: test_gamma1_prime.py.

Physics:
    If Gamma1 is not frozen, Gamma1 = Gamma10 + Am*Y00*Gamma1'*e^{i sigma t}, and the energy
    equation gains two 2nd-order terms (same sign convention as TermEVI / TermEVIII):
      TermEXI   = -Am Y00 Gamma1' p0 rho'                TermEXId  = -Am Y00 Gamma1' p0_norm rhop_norm
      TermEXII  = -Am Y00 Gamma1' p0 xi_r drho0/dr       TermEXIId = -Am Y00 Gamma1' p0_norm xir_norm drho0_dr_norm
    Gamma1' is EULERIAN (at fixed r, like every other primed quantity), has the same normalization as
    rho' (y1 = 1 at the last node of the grid), is dimensionless, and is the SAME number in cgs and in
    dimensionless units. Only its 1st order is needed: it multiplies D rho/Dt, which is already 1st order.
    For the same reason Gamma1' never appears in LINEAR theory (Gamma1' * D rho/Dt is 2nd order).

How Gamma1' is estimated (the models do not give (dGamma1/dlnp)_s from the EOS):
    adiabatic oscillation -> delta Gamma1 = (dGamma1/dlnp)_s * delta p / p0     (Lagrangian)
    Eulerian              -> Gamma1'      = delta Gamma1 - xi_r * dGamma10/dr   (this part is exact, Unno 13.19-13.22)
    Replacing (dGamma1/dlnp)_s by the slope of the equilibrium profile dGamma10/dlnp0, xi_r cancels:
        path "p"   (REFERENCE):  Gamma1' = p'   * (dGamma10/dr) / (dp0/dr)
        path "rho" (check only): Gamma1' = rho' * (dGamma10/dr) / (drho0/dr)   (blows up where drho0/dr ~ 0)
    VALIDITY: along the profile, dGamma10/dr = (dGamma1/dlnp)_s dlnp0/dr + (dGamma1/ds)_p ds0/dr
    + (composition term) dX/dr, so the profile slope equals the thermodynamic derivative only where the
    equilibrium is ISENTROPIC (ds0/dr = 0, N2 = 0) with UNIFORM composition. In the superadiabatic
    surface H/He ionization layers this is not true and the estimate can be off by ~100% (independent
    review, Saha EOS test): treat Gamma1' as an ORDER-OF-MAGNITUDE estimate there.
    The difference between the two paths is NOT an error bar. K = |delta p|/|p'| (reported) is the
    factor by which an error in the thermodynamic derivative is amplified in Gamma1'.
    Exact alternative: the EOS derivatives,
        (dGamma1/dlnp)_s = (dGamma1/dlnrho)_T / Gamma1 + (dGamma1/dlnT)_rho * nabla_ad   (e.g. MESA eos).

Exact relations (used as tests; path p):
    (TermEXI + TermEXII) = (Am * Y00 * Gamma1' / Gamma10) * (TermEVI + TermEVIII)
    Each new term over its 2nd-order partner (EXI/EVII and EXII/EX) is Gamma1' p0 / (Gamma10 p'), and with
    the path-p Gamma1' also p' cancels: Am, Y00, rho', xi_r and p' all drop out, so
        (|TermEXI| + |TermEXII|) / (|TermEVII| + |TermEX|) = |dlnGamma10/dlnp0|
    -> new/NL <= |dlnGamma10/dlnp0|: the weight of Gamma1' against those NL terms is set ONLY by the
       slope of the Gamma1 profile of the equilibrium model (not by Am, not by the eigenfunction).
       ~0 where Gamma1 ~ 5/3; ~0.1-0.5 in ionization zones. A value > 1 is physically implausible:
       it is flagged as numerical noise.

Metrics (compare_gamma1_prime), node by node, then per region:
    new/L  = (|EXId|+|EXIId|) / sum|1st-order terms|       new/NL = (|EXId|+|EXIId|) / sum|2nd-order terms|
    Only nodes where the 2nd-order expansion is valid are used: Am*Y00*max(|p'|/p0, |rho'|/rho0,
    |xi_r dp0/dr|/p0) <= BREAK. Nodes above are counted (n_break) but excluded: there no
    2nd-order statement holds, with or without Gamma1'. Median, p95 and max (with its x) are given.

Main functions:
    safe_div              division that returns nan where the denominator is ~0 (LOCAL scale)
    gamma1_prime          Gamma1' by both paths (+ dGamma10/dr)
    terms_gamma1_prime    the two new terms, dimensional and dimensionless
    compare_gamma1_prime  ratios per region + identity check
    worst_region          region with the largest finite median new/NL (with >= MIN_NODES nodes)
    run_gamma1_check      everything for one (mode, Am): print + txt files

Depends on:
    os, numpy, scipy.interpolate (PchipInterpolator), config (ORDER_1, ORDER_2).

Used by (imports):
    run_model.py          run_gamma1_check, gamma1_prime, terms_gamma1_prime, MIN_NODES   (STEP 7)
    run_gamma1_grid.py    run_gamma1_check, STAT_KEYS
    run_gamma1_models.py  worst_region, BREAK
    test_gamma1_prime.py  gamma1_prime, terms_gamma1_prime, compare_gamma1_prime, worst_region, ...
    The returned keys ("dG1_dr", "p", "rho"), STAT_KEYS and the txt column names are a contract with
    these scripts: do not rename them.

History:
    2026-09-30  the Gamma1' terms move to the pipeline; this module stays as the independent check.
    2026-10-05  core-module review: self-explanatory names, Python notes, ValueError instead of assert,
                GAMMA1_PRIME comments replaced by the *_Gamma1p variants, the slope bound explained.
                Keys of the returned dicts, column names of the txt files and the report text unchanged.
                Checked old vs new on synthetic data (every array, stat, identity, report text and the
                3 txt files identical) and with test_gamma1_prime.py before/after.
    2026-10-08  the 05-10 version restored: on 06-10 the old version had been copied back over it.
                "STEP 5d" -> "STEP 7" (run_model steps renumbered on 07-10). Same results as before.
    2026-10-12  run_gamma1_check: ionization zones read with x_start / x_end (keys renamed in
                equilibrium_functions).
    2026-10-13  review: physics re-derived (path p, identity, slope bound): no change. Depends on: config;
                BREAK documented as a practical choice; To do.
    2026-10-14  worst-node search and worst_region written as plain loops (same result); their Python notes
                updated; Unno 13.19-13.22 (as in the paper, Appendix B).
    2026-11-08  review: Author, Created, Input, Output, How to run; os in Depends on. Physics re-derived
                (path p, validity, EOS alternative, identity, slope bound) and dGamma10/dr checked to use the
                same PCHIP in r as grid_functions: no change.

To do:
    - BREAK = 0.1 and MIN_NODES = 10 are practical choices: show that the statistics of new/NL do not
      change with BREAK = 0.05 or 0.2 (for the thesis).
    - Y00 is written here AND in equations_functions (Y_0_0): if the Y00 question of equations_functions
      is answered with reading (a) (no Y00), change BOTH, or write Y00 once and import it. With only one
      changed, the STEP 7 check (< 1e-12) fails.
    - Delete the old commented-out worst_region (replaced on 14-10-2026).

Last check: 08-11-2026
"""
import os                                         # output folder and file names
import numpy as np                                # arrays and maths
from scipy.interpolate import PchipInterpolator   # the same interpolator as grid_functions (for dGamma10/dr)
from config import ORDER_1, ORDER_2                # order labels (the same ones equations_functions puts in "order")

Y00 = 1 / np.sqrt(4 * np.pi)       # spherical harmonic l = 0 (the same as in equations_functions)
PATHS = ("p", "rho")               # the two estimates of Gamma1'; "p" is the reference (dp0/dr is never 0)
BREAK = 0.1                        # Am*Y00*|relative perturbation| above this -> expansion broken, node excluded
                                   # (practical choice: a 10 % relative perturbation; see To do)
MIN_NODES = 10                     # a region needs at least this many valid nodes to have statistics
STAT_KEYS = ["n", "n_break", "L_med", "L_p95", "L_max", "x_Lmax", "NL_med", "NL_p95", "NL_max",
             "x_NLmax", "G_med", "G_max", "slope_max", "K_med"]     # the statistics of each region (see compare_gamma1_prime)


# ---------------------------------------------------------------
def safe_div(numerator, denominator, scale, eps=1e-10):
    """
    numerator/denominator, with nan at the nodes where |denominator| < eps*scale (never divide by ~0).

    scale = the LOCAL natural size of the denominator at each node (e.g. p0/r for dp0/dr),
    NOT the global max|denominator|: in a centrally condensed star (Cepheid) dp0/dr in the envelope
    is > 1e10 times smaller than in the core, and a global threshold wiped out the envelope.
    """
    nodes_ok = np.abs(denominator) > eps * scale              # True where the division is safe
    result = np.full(numerator.shape, np.nan)                 # start with nan everywhere
    result[nodes_ok] = numerator[nodes_ok] / denominator[nodes_ok]   # divide only where it is safe
    # Python note: np.full(shape, value) makes an array filled with value; then a[mask] = ... only
    #   overwrites the positions where mask is True, so the other ones keep their nan
    return result
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def gamma1_prime(model, variables):
    """
    Gamma1' on the grid of `variables` by both paths.

    Parameters
    ----------
    model : dict
        Model dict from load_model.
    variables : dict
        Output of grid_functions.solver_grid_variables.

    Returns
    -------
    dict(dG1_dr = dGamma10/dr, p = Gamma1' by path p, rho = Gamma1' by path rho)
    """
    # the same interpolator as grid_functions -> dGamma10/dr consistent with variables["Gamma10"]
    dGamma10_dr = PchipInterpolator(model["rstar"], model["Gamma10"]).derivative()(variables["r"])
    Gamma1p_path_p = safe_div(variables["pp"] * dGamma10_dr, variables["dp0_dr"],
                              variables["p0"] / variables["r"])          # local scale of dp0/dr: p0/r
    Gamma1p_path_rho = safe_div(variables["rhop"] * dGamma10_dr, variables["drho0_dr"],
                                variables["rho0"] / variables["r"])      # local scale of drho0/dr: rho0/r
    return dict(dG1_dr=dGamma10_dr, p=Gamma1p_path_p, rho=Gamma1p_path_rho)
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def terms_gamma1_prime(variables, Gamma1p, Am):
    """
    The two new terms of the energy equation for a given Gamma1' array (see the module docstring):
        TermEXI  = -Am Y00 Gamma1' p0 rho'               TermEXII  = -Am Y00 Gamma1' p0 xi_r drho0/dr
    and the same with the dimensionless variables (_norm): TermEXId, TermEXIId.

    Parameters
    ----------
    variables : dict
        Output of grid_functions.solver_grid_variables (uses p0, rhop, xir, drho0_dr and their _norm).
    Gamma1p : np.ndarray
        Gamma1' on the same grid (one path of gamma1_prime). Dimensionless: the same array is used
        for the dimensional and the dimensionless terms.
    Am : float
        Amplitude (see the Y00 note of equations_functions).

    Returns
    -------
    (dimensional, dimensionless) : two dicts
        {"TermEXI", "TermEXII"} (cgs) and {"TermEXId", "TermEXIId"} (dimensionless).
    """
    common_factor = -Am * Y00 * Gamma1p                       # -Am Y00 Gamma1': the factor shared by both terms
    dimensional = {"TermEXI":  common_factor * variables["p0"] * variables["rhop"],
                   "TermEXII": common_factor * variables["p0"] * variables["xir"] * variables["drho0_dr"]}
    dimensionless = {"TermEXId":  common_factor * variables["p0_norm"] * variables["rhop_norm"],
                     "TermEXIId": common_factor * variables["p0_norm"] * variables["xir_norm"] * variables["drho0_dr_norm"]}
    return dimensional, dimensionless
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def compare_gamma1_prime(new_terms, energy_terms, order, variables, Gamma1p, dGamma10_dr, Am, masks):
    """
    Ratios of the new terms against the Energy terms, per region, and the identity check.

    Parameters
    ----------
    new_terms : dict
        Dimensionless new terms (terms_gamma1_prime).
    energy_terms, order : dict
        Dimensionless Energy terms and their order labels (pack["terms"], pack["order"] of run_one,
        variant "all": WITHOUT Gamma1').
    variables : dict
        Output of solver_grid_variables.
    Gamma1p, dGamma10_dr : np.ndarray
        Gamma1' of one path and dGamma10/dr (from gamma1_prime).
    Am : float
        Amplitude.
    masks : dict
        {region name: node mask} (equilibrium_functions.region_masks).

    Returns
    -------
    (stats, identity, worst_node)
        stats = {region: {STAT_KEYS...}} computed on the valid nodes of each region
        identity = max|lhs - rhs| / max|lhs| of the identity (must be < 1e-10)
        worst_node = text with the node where the identity deviates most (diagnostic)
    """
    # --- the inputs must be what we expect (a clear message instead of a wrong result) ---
    order_labels_found = set(order[name] for name in energy_terms)
    # Python note: set(...) keeps each value once, so this is the list of DIFFERENT labels found;
    #   a <= b for sets means "every element of a is in b"
    if not order_labels_found <= {ORDER_1, ORDER_2}:
        raise ValueError(f"unexpected order labels: {order_labels_found}")
    for name in ("TermEVId", "TermEVIIId", "TermEVIId", "TermEXd"):
        if name not in energy_terms:
            raise ValueError(f"{name} missing in the Energy terms")

    # --- sizes node by node ---
    size_of_new_terms = np.abs(new_terms["TermEXId"]) + np.abs(new_terms["TermEXIId"])
    sum_of_linear_terms = 0                                        # sum of |1st-order terms|
    for name in energy_terms:
        if order[name] == ORDER_1:
            sum_of_linear_terms = sum_of_linear_terms + np.abs(energy_terms[name])
    sum_of_nonlinear_terms = 0                                     # sum of |2nd-order terms|
    for name in energy_terms:
        if order[name] == ORDER_2:
            sum_of_nonlinear_terms = sum_of_nonlinear_terms + np.abs(energy_terms[name])
    Gamma1p_over_Gamma10 = np.abs(Gamma1p) / variables["Gamma10"]                                  # |Gamma1'| / Gamma10
    slope_dlnGamma10_dlnp0 = np.abs(dGamma10_dr * variables["p0"] / (variables["Gamma10"] * variables["dp0_dr"]))   # |dlnGamma10/dlnp0|: the bound
    delta_p_lagrangian = variables["pp"] + variables["xir"] * variables["dp0_dr"]               # delta p = p' + xi_r dp0/dr
    with np.errstate(divide="ignore", invalid="ignore"):
        # Python note: "with np.errstate(...)" silences numpy's warnings for 0/0 or x/0 ONLY inside this
        #   block: those nodes become nan or inf, and are removed below with np.isfinite
        error_amplification_K = np.abs(delta_p_lagrangian) / np.abs(variables["pp"])            # K = |delta p| / |p'|
        new_over_linear = size_of_new_terms / sum_of_linear_terms                                # new / L
        new_over_nonlinear = size_of_new_terms / sum_of_nonlinear_terms                          # new / NL

    # --- size of the PHYSICAL perturbation: the 2nd-order expansion needs it << 1 ---
    relative_pp = np.abs(variables["pp"] / variables["p0"])                        # |p'| / p0
    relative_rhop = np.abs(variables["rhop"] / variables["rho0"])                  # |rho'| / rho0
    relative_displacement = np.abs(variables["xir"] * variables["dp0_dr"] / variables["p0"])   # |xi_r dp0/dr| / p0
    largest_relative_perturbation = np.maximum(np.maximum(relative_pp, relative_rhop), relative_displacement)
    # Python note: np.maximum(a, b) is the larger of a and b NODE BY NODE (np.max would give one single number)
    physical_perturbation_size = Am * Y00 * largest_relative_perturbation
    finite = np.isfinite(new_over_linear) & np.isfinite(new_over_nonlinear) & np.isfinite(Gamma1p_over_Gamma10)
    valid = finite & (physical_perturbation_size <= BREAK)          # nodes where a 2nd-order statement holds

    # --- identity: new terms = (Am Y00 Gamma1'/Gamma10) * (linear Gamma1 terms), against the global scale ---
    lhs = new_terms["TermEXId"] + new_terms["TermEXIId"]
    rhs = Am * Y00 * Gamma1p / variables["Gamma10"] * (energy_terms["TermEVId"] + energy_terms["TermEVIIId"])
    nodes_finite = np.isfinite(lhs) & np.isfinite(rhs)
    if nodes_finite.any():
        error = np.abs(lhs - rhs)
        identity = np.max(error[nodes_finite]) / np.max(np.abs(lhs[nodes_finite]))
        worst_index = None
        for node in range(len(error)):
            if nodes_finite[node] and (worst_index is None or error[node] > error[worst_index]):
                worst_index = node
        # the node with the largest error among the finite ones: walk the whole grid and keep the worst so far
        # (worst_index is None until the first finite node is found)
        worst_node = (f"worst node x={variables['x'][worst_index]:.5f}: lhs={lhs[worst_index]:.3e} rhs={rhs[worst_index]:.3e} "
                      f"rho'={variables['rhop_norm'][worst_index]:.3e} "
                      f"xi*drho0={variables['xir_norm'][worst_index] * variables['drho0_dr_norm'][worst_index]:.3e}")
    else:
        identity = np.nan
        worst_node = "no finite node"

    # --- statistics per region, on the valid nodes ---
    stats = {}
    for region_name, region_mask in masks.items():
        valid_in_region = region_mask & valid
        region_stats = dict(n=int(valid_in_region.sum()),
                            n_break=int((region_mask & finite & (physical_perturbation_size > BREAK)).sum()))
        # Python note: .sum() of a True/False array counts the True values
        if region_stats["n"] < MIN_NODES:                    # too few valid nodes: no statistics
            for key in STAT_KEYS[2:]:                        # every key except n and n_break
                region_stats[key] = np.nan
        else:
            x_valid = variables["x"][valid_in_region]
            region_stats.update(
                L_med=np.median(new_over_linear[valid_in_region]),
                L_p95=np.percentile(new_over_linear[valid_in_region], 95),
                L_max=np.max(new_over_linear[valid_in_region]),
                x_Lmax=x_valid[np.argmax(new_over_linear[valid_in_region])],
                NL_med=np.median(new_over_nonlinear[valid_in_region]),
                NL_p95=np.percentile(new_over_nonlinear[valid_in_region], 95),
                NL_max=np.max(new_over_nonlinear[valid_in_region]),
                x_NLmax=x_valid[np.argmax(new_over_nonlinear[valid_in_region])],
                G_med=np.median(Gamma1p_over_Gamma10[valid_in_region]),
                G_max=np.max(Gamma1p_over_Gamma10[valid_in_region]),
                slope_max=np.max(slope_dlnGamma10_dlnp0[valid_in_region]),
                K_med=np.nanmedian(error_amplification_K[valid_in_region]))
        stats[region_name] = region_stats
    return stats, identity, worst_node
# ---------------------------------------------------------------



# ---------------------------------------------------------------
#def worst_region(stats):
#    """Region with the largest FINITE median new/NL (regions without statistics are skipped). None if none."""
#    regions_with_stats = [name for name in stats if np.isfinite(stats[name]["NL_med"])]
#    if not regions_with_stats:
#        return None
#    # walk the regions and keep the one with the largest median new/NL found so far
#    worst, worst_value = None, -np.inf
#    for name in regions_with_stats:
#        if stats[name]["NL_med"] > worst_value:
#            worst, worst_value = name, stats[name]["NL_med"]
#    return worst
# ---------------------------------------------------------------

def worst_region(stats):
    """Region with the largest FINITE median new/NL (regions without statistics are skipped). None if none."""
    worst = None                                             # no region chosen yet
    for name in stats:
        if np.isfinite(stats[name]["NL_med"]):               # skip the regions without statistics (nan)
            if worst is None or stats[name]["NL_med"] > stats[worst]["NL_med"]:
                worst = name                                 # the largest median new/NL so far
    return worst
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def run_gamma1_check(model, variables, energy_terms, order, masks, Am, outdir, tag, zones_ion=()):
    """
    Whole check for one (mode, Am): both paths, report on screen and three txt files.

    Parameters
    ----------
    model, variables : dict
        load_model dict and solver_grid_variables dict.
    energy_terms, order : dict
        Dimensionless Energy terms of variant "all" (WITHOUT Gamma1') and their order labels.
    masks : dict
        region_masks(...) (must contain "WS").
    Am : float
        Amplitude.
    outdir, tag : str
        Output folder and name tag of the files.
    zones_ion : list of dict, optional
        Output of ionization_zones -> adds the region "ION" (where Gamma1 changes most).

    Returns
    -------
    dict(G1p, stats={path: {region: {...}}}, identity={path: value},
         paths_diff = median rel. diff rho vs p in WS, text = the report)
    Files: Gamma1p_<tag>_report.txt, _dimensional.txt, _dimensionless.txt in outdir.
    """
    os.makedirs(outdir, exist_ok=True)
    x = variables["x"]
    masks = dict(masks)                                      # a copy: do not modify the caller's dict
    if len(zones_ion) > 0:
        ionization_mask = np.zeros(x.size, dtype=bool)       # start with no node, then add each zone
        for zone in zones_ion:
            ionization_mask = ionization_mask | ((x >= zone["x_start"]) & (x <= zone["x_end"]))
            # Python note: | is "or" node by node for True/False arrays (like & is "and")
        masks["ION"] = ionization_mask & masks["WS"]

    Gamma1p_by_path = gamma1_prime(model, variables)         # {"dG1_dr": ..., "p": ..., "rho": ...}
    working_window = masks["WS"]
    lines = [f"Gamma1' check — {tag}  (Am = {Am:g})   [valid nodes: A*Y00*|pert| <= {BREAK}]", "─" * 124]
    columns_dimensional = [variables["r"], x, Gamma1p_by_path["dG1_dr"]]
    columns_dimensionless = [variables["r"], x, Gamma1p_by_path["dG1_dr"]]
    names_dimensional = "r x dG1_dr"
    names_dimensionless = "r x dG1_dr"
    all_stats = {}
    identities = {}

    for path in PATHS:
        dimensional, dimensionless = terms_gamma1_prime(variables, Gamma1p_by_path[path], Am)
        stats, identity, worst_node = compare_gamma1_prime(dimensionless, energy_terms, order, variables,
                                                           Gamma1p_by_path[path], Gamma1p_by_path["dG1_dr"], Am, masks)
        all_stats[path] = stats
        identities[path] = identity
        if path == "p":
            role = "REFERENCE"
        else:
            role = "check only: unreliable where drho0/dr ~ 0 (density inversion)"
        lines.append(f"path {path} ({role})")
        lines.append(f"  identity check (must be < 1e-10) = {identity:.1e}")
        if not identity < 1e-10:                             # written so that a nan identity also fails
            lines.append(f"  !! identity FAILS -> {worst_node}")
        lines.append(f"  {'region':<8s}{'n':>6s}{'n_brk':>6s}  {'new/L med':>9s} {'p95':>8s} {'max':>8s} {'at x':>8s}  "
                     f"{'new/NL med':>10s} {'p95':>8s} {'max':>8s} {'at x':>8s}  {'|G1p|/G10':>9s} "
                     f"{'max|dlnG/dlnp|':>14s} {'K med':>7s}")
        for region_name, region_stats in stats.items():
            lines.append(f"  {region_name:<8s}{region_stats['n']:>6d}{region_stats['n_break']:>6d}  "
                         f"{region_stats['L_med']:>9.2e} {region_stats['L_p95']:>8.1e} "
                         f"{region_stats['L_max']:>8.1e} {region_stats['x_Lmax']:>8.5f}  "
                         f"{region_stats['NL_med']:>10.2e} {region_stats['NL_p95']:>8.1e} "
                         f"{region_stats['NL_max']:>8.1e} {region_stats['x_NLmax']:>8.5f}  "
                         f"{region_stats['G_med']:>9.1e} {region_stats['slope_max']:>14.2e} "
                         f"{region_stats['K_med']:>7.1e}")
        worst = worst_region(stats)
        if worst is None:
            lines.append("  worst region: none with enough valid nodes")
        else:
            lines.append(f"  worst region = {worst}: median new/NL = {stats[worst]['NL_med']:.2e}, p95 = {stats[worst]['NL_p95']:.2e}")
        largest_slope = 0.0
        for region_stats in stats.values():
            if np.isfinite(region_stats["slope_max"]) and region_stats["slope_max"] > largest_slope:
                largest_slope = region_stats["slope_max"]
        if path == "p" and largest_slope > 1:
            # the bound |dlnGamma10/dlnp0| should be ~0.1-0.5 at most (see the module docstring)
            lines.append("  !! max|dlnGamma10/dlnp0| > 1 somewhere: physically implausible -> check the Gamma1 "
                         "profile / its derivative there (numerical noise?)")
        columns_dimensional += [Gamma1p_by_path[path], dimensional["TermEXI"], dimensional["TermEXII"]]
        columns_dimensionless += [Gamma1p_by_path[path], dimensionless["TermEXId"], dimensionless["TermEXIId"]]
        names_dimensional += f" G1p_{path} TermEXI_{path} TermEXII_{path}"
        names_dimensionless += f" G1p_{path} TermEXId_{path} TermEXIId_{path}"

    # how much the two estimates differ (0 where N^2 = 0). NOT an error bar (see module docstring)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative_difference_of_paths = (np.abs(Gamma1p_by_path["rho"] - Gamma1p_by_path["p"])
                                        / (np.abs(Gamma1p_by_path["rho"]) + np.abs(Gamma1p_by_path["p"])))
    lines.append(f"paths rho vs p (WS): median rel. diff = {np.nanmedian(relative_difference_of_paths[working_window]):.1e}")
    lines.append("─" * 124)
    report_text = "\n".join(lines)
    print(report_text)

    file_base = os.path.join(outdir, f"Gamma1p_{tag}")
    with open(file_base + "_report.txt", "w", encoding="utf-8") as report_file:
        report_file.write(report_text + "\n")
    np.savetxt(file_base + "_dimensional.txt", np.column_stack(columns_dimensional), header=names_dimensional, fmt="%.8e")
    np.savetxt(file_base + "_dimensionless.txt", np.column_stack(columns_dimensionless), header=names_dimensionless, fmt="%.8e")
    return dict(G1p=Gamma1p_by_path, stats=all_stats, identity=identities,
                paths_diff=float(np.nanmedian(relative_difference_of_paths[working_window])), text=report_text)
# ---------------------------------------------------------------
