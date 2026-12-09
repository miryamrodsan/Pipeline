"""
robustness_functions.py

Purpose:
    The basic health checks of the pipeline. 

Input:
    The modes (find_modes), the model dict, the dict v of
    solver_grid_variables, and the "packs" of each run (terms, order, ratio, summary).

Output:
    No files. Every check returns the make_test dict; report() prints it in one line.

How to run:
    Not run by itself: import it.
        from robustness_functions import check_orthogonality, report
        report(check_orthogonality(modes, model), context="CESAM_I")
    run_model.py calls the checks in STEPS 3, 4, 5 and 9 (see the table below).

Checks (the question each one answers; threshold; the STEP of run_model that calls it):
    modes   check_node_count          mode kH has exactly k nodes?                  exact        STEP 3
            check_orthogonality       the modes are distinct eigenmodes?            < 0.05       STEP 3
            check_period_ratio        P(1H)/P(F) in the HADS range?                 [0.74, 0.80] STEP 3 (INFO if not HADS)
            check_surface_limit       A*, Vg >> omega2, 1 at x_last (Unno 18.48)?   INFO         STEP 3
    grid    check_solver_grid         HSE, drho0/dr, rho' P vs U, dPhi'/dr hold?    < 5e-3       STEP 4
            compare_rhop_paths        which rho' path is less noisy?                INFO         STEP 4
    terms   check_linear_residual     sum of the 1st-order terms ~ 0?               < 1e-3       STEP 5
            check_exclusion_identity  removing terms changes only their |T|?        < 1e-9       STEP 9
            check_grid_independence   integrated results the same on both grids?    < 0.05       STEP 9
    noise   noise_level               typical relative noise of a curve (decides the SMOOTHING)
            local_noise               worst local noise (sees a curve noisy in one zone only)
    util    make_test, report


Depends on:
    numpy, scipy (PchipInterpolator), solver_bvp_functions (count_nodes),
    config (X_MIN_NODE, ORDER_1, ORDER_2), analysis_functions (sum_by_order).

Used by:
    run_model.py

Last check: 08-12-2026
"""
import numpy as np                                        
from scipy.interpolate import PchipInterpolator           
from solver_bvp_functions import count_nodes              
from config import X_MIN_NODE, ORDER_1, ORDER_2           
from analysis_functions import sum_by_order               

IDENTITY_X_MIN, IDENTITY_X_MAX = 0.02, 0.98               
                                                          


# ----------------------------------------------------------------
# util
# ----------------------------------------------------------------
def make_test(name, value, threshold, detail, passed="auto"):
    if passed == "auto":
        passed = bool(value < threshold)
    return dict(name=name, passed=passed, value=value, threshold=threshold, detail=detail)


def report(test, context=""):
    """Print one test in one line: [OK/FAIL/INFO] context name value detail."""
    if test["passed"] is None:
        tag = "INFO"
    elif test["passed"]:
        tag = "OK  "
    else:
        tag = "FAIL"
    if isinstance(test["value"], float):
        value_text = f"{test['value']:.3e}"
    else:
        value_text = test["value"]
    print(f"[{tag}] {context:32s} {test['name']:22s} {value_text}  {test['detail']}")


# ----------------------------------------------------------------
# modes
# ----------------------------------------------------------------
def check_node_count(results, x_min=X_MIN_NODE):
    """
    Mode kH must have k radial nodes in xi_r (independent count on the continuous solution).
    """
    misclassified = {}                                    
    for mode, r in results.items():
        nodes_found, _ = count_nodes(r["sol"], x_min)
        if mode == "F":
            nodes_expected = 0
        else:
            nodes_expected = int(mode.rstrip("H"))       
        if nodes_found != nodes_expected:
            misclassified[mode] = (nodes_found, nodes_expected)
    if misclassified:
        detail = f"misclassified modes: {misclassified}"
    else:
        detail = "misclassified modes: none"
    return make_test("node count", misclassified, None, detail, passed=not misclassified)


def overlap_matrix(results, m, n_q=40001):
    """
    Normalized overlap between modes: C_ij = <xi_i, xi_j> / sqrt(<i,i> <j,j>), with weight rho r^2
    (the inner product of the adiabatic radial problem), on a uniform grid of n_q points in
    [0, x_end], x_end = min(1, last node of the model and of every solution)

    Returns
    -------
    modes : list of str
        The mode names, in the order of the rows / columns of C.
    C : np.ndarray
        The normalized overlap matrix.
    """
    modes = list(results)
    last_nodes = [m["x"][-1]] + [results[mode]["sol"].x[-1] for mode in modes]
    x_end = min(1.0, min(last_nodes))
    xq = np.linspace(0.0, x_end, n_q)
    rho = PchipInterpolator(m["x"], m["rho0"], extrapolate=False)(xq)
    rho[xq < m["x"][0]] = m["rho0"][0]                   

    xi = {}                                              
    for mode in modes:
        x = results[mode]["sol"].x
        y1 = results[mode]["sol"].y[0]
        y1q = PchipInterpolator(x, y1, extrapolate=False)(xq)
        y1q[xq < x[0]] = y1[np.searchsorted(x, 0.01)]    
        xi[mode] = xq * y1q

    n_modes = len(modes)
    M = np.zeros((n_modes, n_modes))
    for i, mode_i in enumerate(modes):
        for j, mode_j in enumerate(modes):
            M[i, j] = np.trapezoid(rho * xi[mode_i] * xi[mode_j] * xq**2, xq)   
    norm = np.sqrt(np.diag(M))
    return modes, M / np.outer(norm, norm)


def check_orthogonality(results, m, threshold=5e-2):
    """
    Largest |C_ij| off the diagonal < threshold, and stable when the quadrature is refined (if it
    changed with n_q it would be a numerical error, not a property of the modes).
    """
    modes, C = overlap_matrix(results, m)
    off_diagonal = np.abs(C - np.eye(len(modes)))
    i, j = np.unravel_index(off_diagonal.argmax(), off_diagonal.shape)   

    worst_by_quadrature = []                              
    for n_q in (5001, 20001, 80001):
        C_n = overlap_matrix(results, m, n_q)[1]
        worst_by_quadrature.append(f"{np.abs(C_n - np.eye(len(modes))).max():.2e}")
    detail = f"worst pair ({modes[i]},{modes[j]}); vs n_q: " + " ".join(worst_by_quadrature)
    return make_test("orthogonality", float(off_diagonal.max()), threshold, detail)


def check_period_ratio(results, m, expected=(0.756, 0.787), tol=(0.740, 0.800), enforce=True):
    """
    P(1H)/P(F) 
    """
    ratio = np.sqrt(results["F"]["omega2"] / results["1H"]["omega2"])   # P ~ 1/omega -> P1/P0 = sqrt(omega2_F / omega2_1H)
    inside = tol[0] <= ratio <= tol[1]
    if enforce:
        passed = bool(inside)
    else:
        passed = None
    return make_test("P(1H)/P(F)", float(ratio), tol, f"observed in HADS: {expected[0]}-{expected[1]}", passed=passed)


# ----------------------------------------------------------------
# grid
# ----------------------------------------------------------------
def check_solver_grid(m, v, tol=5e-3):
    x = v["x"]
    r = v["r"]
    inside = (x > IDENTITY_X_MIN) & (x < IDENTITY_X_MAX)

    def rel(a, b):
        """Symmetric relative difference."""
        return np.abs(a - b) / (np.abs(a) + np.abs(b) + 1e-300)

    def dnum(profile):
        """Numerical d/dr of the model profile `profile` (PCHIP), evaluated at the solver radii."""
        return PchipInterpolator(m["rstar"], m[profile]).derivative()(r)

    dphip_dr_from_y3 = v["dg0_dr"] * r * v["y3"] + v["g0"] * v["y3"] + v["g0"] * r * v["dy3_dr"]  


    omega2 = v["_meta"]["omega2"]
    l_times_l_plus_1 = v["_meta"]["l"] * (v["_meta"]["l"] + 1)
    c1, Vg, U, As = v["c1"], v["Vg"], v["U"], v["As"]
    y1, y2, y3, y4 = v["y1"], v["y2"], v["y3"], v["y4"]
    equations = {
        "18.14": (r * v["dy1_dr"], [(Vg - 3) * y1, (l_times_l_plus_1 / (c1 * omega2) - Vg) * y2, Vg * y3]),
        "18.15": (r * v["dy2_dr"], [(c1 * omega2 - As) * y1, (As - U + 1) * y2, -As * y3]),
        "18.16": (r * v["dy3_dr"], [(1 - U) * y3, y4]),
        "18.17": (r * v["dy4_dr"], [U * As * y1, U * Vg * y2, (l_times_l_plus_1 - U * Vg) * y3, -U * y4]),
    }
    unno_residual = 0.0                                             
    for left, right_pieces in equations.values():
        size = np.abs(left) + np.sum(np.abs(right_pieces), axis=0) + 1e-300   # sum of |pieces|, as check_linear_residual
        unno_residual = max(unno_residual, float(np.max(np.abs(left - np.sum(right_pieces, axis=0)) / size)))
    checks = {
        "HSE": np.percentile(rel(v["dp0_dr"], dnum("p0"))[inside], 95),
        "drho0/dr": np.median(rel(v["drho0_dr"], dnum("rho0"))[inside]),
        "rho' P vs U": np.percentile(rel(v["rhop_poisson"], v["rhop_unno"])[inside], 95),
        "drho' P vs U": np.percentile(rel(v["drhop_dr_poisson"], v["drhop_dr_unno"])[inside], 95),
        "dPhi'/dr": np.percentile(rel(v["dphip_dr"], dphip_dr_from_y3)[inside], 95),
        "Unno 18.14-17": unno_residual,
    }
    i_centre = np.argmax(x >= 2 * x[0])                              
    central_layer = v["dxir_dr"][i_centre] / v["y1"][i_centre]       
    detail = (" ".join(f"{name}={value:.1e}" for name, value in checks.items())
              + f" | INFO central layer dxi_r/dr / (xi_r/r) at x = {x[i_centre]:.4f}: {central_layer:.3f}")
    return make_test("solver grid", float(max(checks.values())), tol, detail)


def compare_rhop_paths(v, xlim=None, factor=2.0):
    """
    Noise of d(rho')/dr by Unno and by Poisson
    """
    x = v["x"]
    if xlim:
        in_window = (x >= xlim[0]) & (x <= xlim[1])
    else:
        in_window = np.ones_like(x, bool)
    unno = v["drhop_dr_unno"][in_window]
    poisson = v["drhop_dr_poisson"][in_window]
    noise_unno = noise_level(unno)
    noise_poisson = noise_level(poisson)
    discrepancy = float(np.median(np.abs(unno - poisson) / (np.abs(unno) + np.abs(poisson) + 1e-300)))
    if noise_unno * factor <= noise_poisson:
        recommended = "Unno"
    elif noise_poisson * factor <= noise_unno:
        recommended = "Poisson"
    else:
        recommended = "either"
    detail = (f"grid={v['_meta']['grid']} noise Unno={noise_unno:.2e} Poisson={noise_poisson:.2e} "
              f"discrepancy={discrepancy:.2e}")
    return make_test("rho' path", recommended, factor, detail, passed=None)


# ----------------------------------------------------------------
# terms
# ----------------------------------------------------------------
def check_linear_residual(pack, mask, x=None, tol=1e-3):
    """
    Sum of the 1st-order terms ~ 0 (the linearized equation). value = largest relative residual
    inside mask. If x is given, detail says at which node the maximum is and what the terms are there.
    """
    if not np.any(mask):
        return make_test("linear residual", np.nan, tol, "no nodes in the mask", passed=None)
    linear = {}                                            
    for name, term in pack["terms"].items():
        if pack["order"][name] == ORDER_1:
            linear[name] = term
    rows = np.vstack(list(linear.values()))               
    residual = np.abs(rows.sum(axis=0)) / (np.abs(rows).sum(axis=0) + 1e-300)   
    i_worst = np.where(mask)[0][residual[mask].argmax()]   
    if x is None:
        detail = ""
    else:
        terms_there = " ".join(f"{name}={rows[j, i_worst]:+.2e}" for j, name in enumerate(linear))
        detail = f"x_worst={x[i_worst]:.6f} (node {i_worst}/{x.size}): " + terms_there
    return make_test("linear residual", float(residual[i_worst]), tol, detail)


def check_exclusion_identity(pack_all, pack_excluded, exclude, mask, tol=1e-9):
    terms = pack_all["terms"]
    for name in exclude:
        if name in terms and pack_all["order"][name] != ORDER_2:      
            return make_test("exclusion identity", np.nan, tol, f"{name} is not a 2nd-order term: identity not valid", passed=None)
    nonlinear_sum = sum_by_order(terms, pack_all["order"], ORDER_2, abs_mode=True)  
    excluded_sum = np.zeros_like(nonlinear_sum)                                     
    for name in terms:
        if name in exclude:
            excluded_sum = excluded_sum + np.abs(terms[name])
    d_predicted = np.divide(excluded_sum, nonlinear_sum, out=np.full_like(nonlinear_sum, np.nan),
                            where=nonlinear_sum > 0)                                  

    ratio_all = pack_all["ratio"]
    ratio_excluded = pack_excluded["ratio"]
    valid = mask & np.isfinite(ratio_all) & np.isfinite(ratio_excluded) & (ratio_all != 0)
    if not np.any(valid):
        return make_test("exclusion identity", np.nan, tol, "no valid nodes in the window", passed=None)
    d_measured = np.abs(ratio_all[valid] - ratio_excluded[valid]) / np.abs(ratio_all[valid])
    error = np.nanmax(np.abs(d_measured - d_predicted[valid]))
    detail = f"share of excluded terms in sum|NL|: median {np.median(d_measured):.3f}, max {d_measured.max():.3f}"
    return make_test("exclusion identity", float(error), tol, detail)


def check_grid_independence(pack_solver, pack_model, tol=0.05):
    s = pack_solver["summary"]
    mo = pack_model["summary"]

    budget_diff = {}                                     
    for key in s:
        if key.endswith("_ib_NL_pct") and key in mo and np.isfinite(s[key]) and np.isfinite(mo[key]):   
            budget_diff[key[:-10]] = abs(s[key] - mo[key]) / max(abs(s[key]), 1e-12)   
    nbn_diff = {}                                         
    for key in s:
        if key.endswith("_nbn_NL_pct") and key in mo and np.isfinite(s[key]) and np.isfinite(mo[key]):  
            nbn_diff[key[:-11]] = abs(s[key] - mo[key])    
    if not budget_diff:                                    
        return make_test("grid independence", np.nan, tol, "no region with a finite NL budget in BOTH grids", passed=None)
    worst = max(budget_diff.values())
    dx = abs(s["x_first_nl"] - mo["x_first_nl"])
    detail = (f"budget NL rel diff: {' '.join(f'{k}={v:.2e}' for k, v in budget_diff.items())}; "
              f"PP NL diff (% pts): {' '.join(f'{k}={v:.2f}' for k, v in nbn_diff.items())}; "
              f"NL/L=1 at x={s['x_first_nl']:.6f}/{mo['x_first_nl']:.6f} (Δ={dx:.1e})")
    return make_test("grid independence", float(worst), tol, detail)


# ----------------------------------------------------------------
# noise
# ----------------------------------------------------------------
def noise_level(y):
    """
    Relative noise of a curve: sigma_noise / scale.
    sigma_noise from the second differences (they cancel the smooth part) with the MAD (robust to
    spikes): 1.4826 makes the MAD comparable to a Gaussian sigma (Rousseeuw & Croux 1993), and
    sqrt(6) is the standard deviation factor of a second difference of white noise (1 + 4 + 1).
    DER_SNR idea (Stoehr et al. 2008). scale = 1.4826 MAD of the values.
    A median: it ignores noise present in less than half of the points .
    """
    y = np.asarray(y, float)
    d2 = y[:-2] - 2 * y[1:-1] + y[2:]                                   
    sigma = 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6) 
    scale = 1.4826 * np.median(np.abs(y - np.median(y))) + 1e-300      
    return float(sigma / scale)


def local_noise(y, box=25, step=12, scale=None):
    y = np.asarray(y, float)
    d2 = y[:-2] - 2 * y[1:-1] + y[2:]                                   
    if scale is None:
        scale = 1.4826 * np.median(np.abs(y - np.median(y))) + 1e-300  
    worst = 0.0
    for start in range(0, d2.size - box + 1, step):                    
        chunk = d2[start:start + box]
        sigma = 1.4826 * np.median(np.abs(chunk - np.median(chunk))) / np.sqrt(6)   
        worst = max(worst, sigma)
    return float(worst / scale)
#------------------------------------------------------------------------------------------

def check_surface_limit(results, m, l):
    """
    Validity of the outer mechanical boundary condition used by the solver (Unno et al. 1989, 2nd ed.).
    bc imposes y1 - y2 + y3 = 0 (18.49), the zero-boundary limit of (18.47), which needs (18.48):
        A*, Vg >> omega2, l(l+1)/omega2, 1
    Parameters
    """
    Vg_last = float(m["Vg"][-1])                              
    As_last = float(m["As"][-1])                               
    ratio_by_mode = {}                                         
    for mode, r in results.items():
        omega2 = r["omega2"]
        largest_right_side = max(omega2, l * (l + 1) / omega2, 1.0)  
        ratio_by_mode[mode] = min(Vg_last, As_last) / largest_right_side
    worst_ratio = min(ratio_by_mode.values())                 
    ratios_text = " ".join(f"{mode}={ratio:.1f}" for mode, ratio in ratio_by_mode.items())
    detail = (f"at x_last={m['x'][-1]:.6f}: Vg={Vg_last:.3e} A*={As_last:.3e} | "
              f"min(Vg, A*)/max(omega2, l(l+1)/omega2, 1): {ratios_text}")
    return make_test("surface limit 18.48", worst_ratio, None, detail, passed=None)
