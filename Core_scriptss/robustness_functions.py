"""
robustness_functions.py

Purpose:
    The basic health checks of the pipeline. Nothing the analysis needs is computed here: these
    functions only CHECK. Every check returns the same dict, built by make_test:
        dict(name, passed, value, threshold, detail)
    passed = True (OK), False (FAIL) or None (INFO: a number to look at or a suggestion, not a verdict).

Input:
    What run_model passes in memory: the modes (find_modes), the model dict, the dict v of
    solver_grid_variables, and the "packs" of each run (terms, order, ratio, summary).

Output:
    No files. Every check returns the make_test dict; report() prints it in one line.

How to run:
    Not run by itself: import it.
        from robustness_functions import check_orthogonality, report
        report(check_orthogonality(modes, model), context="CESAM_I")
    run_model.py calls the checks in STEPS 3, 4, 5 and 9 (see the table below). Exact tests: unit_tests.py.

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

    Two noise meters live in the project on purpose: noise_level / local_noise (here, MAD of the
    second differences: they decide the SMOOTHING) and osc (noise_cut.py, threshold config.OSC_TERM_MAX:
    it decides the CUT). Do not mix them.

    What these checks CANNOT see (use the dedicated scripts):
      - a wrong G (a 3.7e-4 mismatch passes check_solver_grid, tol 5e-3): check_G.py
      - A* inconsistencies at the core edge or in the ionization zones (check_solver_grid uses the
        MEDIAN for drho0/dr, which ignores a few bad points): check_Astar.py

Depends on:
    numpy, scipy (PchipInterpolator), solver_bvp_functions (count_nodes),
    config (X_MIN_NODE, ORDER_1, ORDER_2), analysis_functions (sum_by_order).

Used by:
    run_model.py, test_coherence.py, unit_tests.py (noise_level, local_noise, make_test,
    check_linear_residual, check_exclusion_identity). Update with: grep -ln "robustness_functions" *.py

History:
    2026-09-14  plain style; duplicates mode_inertia and spectrum_report removed (they live in
                analysis_functions).
    2026-09-24  reviewed: texts in English, notes on what each test can and cannot detect. New
                local_noise: noise_level uses the MEDIAN, which ignores noise present in less than
                half of the points, so it cannot see a term that is noisy only in one zone.
    2026-10-29  rewritten as the BASIC version (the full plan of 23 tests is in
                claude/robustness_tests_spec.md). make_test builds every result; check_am_scaling
                removed (unused: the plan replaces it by a per-term scaling test); overlap_matrix
                integrates up to x_end = min(1, last node of every grid) (it gave nan when a grid
                ended below x = 1; identical for grids that reach x = 1); check_grid_independence
                skips the regions with nan (a nan gave a silent FAIL); check_exclusion_identity and
                check_linear_residual return INFO on an empty mask (they crashed); the two lambdas
                of check_solver_grid are small functions; names (in_window, pack, ratio_all...);
                corte_worst -> noise_cut. SAME NUMBERS as before for every run that reaches x = 1
                and has no nan.
    2026-11-01  check_grid_independence: "key in mo" back (lost in the rewrite with np.isfinite): a thin zone
                with solver nodes and no model nodes gave KeyError 'NCZ_2_ib_NL_pct' (18 FAILED in the grid, M1.5 z0.0142).
    2026-11-08  review: check_grid_independence returns INFO (not a silent OK with value 0) when no region has a
                finite NL budget in both grids, as check_exclusion_identity / check_linear_residual on an empty
                mask; the commented-out lines of the 01-11 change removed; local_noise: what it returns for a
                curve shorter than one box; header (Author, Created, Input, Output, How to run, Used by).
    2026-11-08  check_solver_grid: + Unno 18.14-18.17 with the coefficients of v on the whole grid (the check of
                  18.14 of NL_terms_HADS_19_08_2026.py, extended) and the INFO of the central layer.
    2026-11-10  check_surface_limit: Unno (18.48) at the node where bc imposes (18.49), for every mode
                (INFO). The loaders check only Vg, on the nodes below x_last, and cannot see omega2.
    2026-11-11  check_solver_grid: + drho' P vs U (d(rho')/dr by Poisson and by Unno, 95th percentile). The first
                version used the keys "drhop_poisson" / "drhop_unno", which v does not have: KeyError in STEP 4 for
                every model of the grid launched after the change. Keys of v: "drhop_dr_poisson" / "drhop_dr_unno".


To do:
    - the full plan of claude/robustness_tests_spec.md: variational check (5), cache validity (15),
      boundary conditions (16), Poisson equation (21), adiabaticity (22), per-term Am scaling (9),
      pointwise grid independence (26), dimensional consistency (27), Newton vs projection (13),
      delta omega2 grid independence (14) and Am^2 scaling (31), pieces sum to total (32), run
      completeness (35).
    - check_period_ratio: the reference of the HADS range 0.756-0.787.

Last check: 11-11-2026
"""
import numpy as np                                        # arrays and maths
from scipy.interpolate import PchipInterpolator           # interpolation of profiles and eigenfunctions
from solver_bvp_functions import count_nodes              # node counter of xi_r
from config import X_MIN_NODE, ORDER_1, ORDER_2           # see config.py
from analysis_functions import sum_by_order               # sum of the terms of one order

IDENTITY_X_MIN, IDENTITY_X_MAX = 0.02, 0.98               # window of the identity checks (check_solver_grid):
                                                          # fixed on purpose, it is NOT the analysis window XLIM


# ----------------------------------------------------------------
# util
# ----------------------------------------------------------------
def make_test(name, value, threshold, detail, passed="auto"):
    """
    The dict that every check returns.

    passed = "auto" (default): the verdict is value < threshold (a number against a number).
    passed = None: an INFO, no verdict. passed = True / False: the verdict is decided by the caller
    (e.g. an exact comparison, or a range).
    """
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

    NOTE: for solve_bvp results this test always passes, because find_modes already accepted each
    mode with the same count_nodes and the same x_min. It is meaningful for modes that did not go
    through that filter (the cache, Dedalus).
    """
    misclassified = {}                                    # {mode: (nodes found, nodes expected)}
    for mode, r in results.items():
        nodes_found, _ = count_nodes(r["sol"], x_min)
        if mode == "F":
            nodes_expected = 0
        else:
            nodes_expected = int(mode.rstrip("H"))        # "2H" -> 2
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
    [0, x_end], x_end = min(1, last node of the model and of every solution): beyond the last node
    the interpolation gives nan. Orthogonal modes -> C ~ identity.

    Below the first node of each grid, y1 is taken constant (xi_r ~ r for l = 0), with its value at
    x = 0.01: this avoids the artificial central boundary layer created by the central BC for l = 0
    (see the To do of solver_bvp_functions.py).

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
    rho[xq < m["x"][0]] = m["rho0"][0]                    # below the first node of the model: rho constant

    xi = {}                                               # {mode: xi_r on xq}
    for mode in modes:
        x = results[mode]["sol"].x
        y1 = results[mode]["sol"].y[0]
        y1q = PchipInterpolator(x, y1, extrapolate=False)(xq)
        y1q[xq < x[0]] = y1[np.searchsorted(x, 0.01)]    # below the first node: y1 constant, its value at x = 0.01
        xi[mode] = xq * y1q

    n_modes = len(modes)
    M = np.zeros((n_modes, n_modes))
    for i, mode_i in enumerate(modes):
        for j, mode_j in enumerate(modes):
            M[i, j] = np.trapezoid(rho * xi[mode_i] * xi[mode_j] * xq**2, xq)   # integral of rho xi_i xi_j r^2 dr (units of R)
    norm = np.sqrt(np.diag(M))
    return modes, M / np.outer(norm, norm)


def check_orthogonality(results, m, threshold=5e-2):
    """
    Largest |C_ij| off the diagonal < threshold, and stable when the quadrature is refined (if it
    changed with n_q it would be a numerical error, not a property of the modes).
    """
    modes, C = overlap_matrix(results, m)
    off_diagonal = np.abs(C - np.eye(len(modes)))
    i, j = np.unravel_index(off_diagonal.argmax(), off_diagonal.shape)   # the worst pair of modes

    worst_by_quadrature = []                               # the same maximum with three quadratures
    for n_q in (5001, 20001, 80001):
        C_n = overlap_matrix(results, m, n_q)[1]
        worst_by_quadrature.append(f"{np.abs(C_n - np.eye(len(modes))).max():.2e}")
    detail = f"worst pair ({modes[i]},{modes[j]}); vs n_q: " + " ".join(worst_by_quadrature)
    return make_test("orthogonality", float(off_diagonal.max()), threshold, detail)


def check_period_ratio(results, m, expected=(0.756, 0.787), tol=(0.740, 0.800), enforce=True):
    """
    P(1H)/P(F) inside `tol` (observed range in HADS: `expected`; reference to add).
    enforce=False (not a HADS): the value is reported as INFO, never FAIL.
    run_model only calls it if 1H exists.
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
    """
    Consistency of the variables on the grid.
    In x in (IDENTITY_X_MIN, IDENTITY_X_MAX):
      HSE           -rho g vs numerical dP/dr (95th percentile)
      drho0/dr      via N2 vs numerical (MEDIAN, because it crosses zero)
      rho' P vs U   Poisson vs Unno (95th percentile)
      drho' P vs U  d(rho')/dr, Poisson vs Unno (95th percentile)
      dPhi'/dr      g y4 vs the derivative of g r y3 (95th percentile)
    On the WHOLE grid (the centre included: it is where the background is hardest to interpolate):
      Unno 18.14-17  the eigenfunction of the solver (y_k, dy_k/dr) put into the four equations written with
                     the coefficients c1, Vg, U, A* of v, i.e. the background of the TERMS: largest of
                     |x dy_k/dx - RHS_k| / (|x dy_k/dx| + sum of |pieces of RHS_k|). ~0 only if the solver
                     and the terms see the same star between model nodes (coefficient_consistency.py, 08-11-2026).
                     Recovered from NL_terms_HADS_19_08_2026.py, which checked only 18.14 and only in 0.02-0.98.
    value = the worst of the six; detail = the six, plus an INFO without verdict:
    """
    x = v["x"]
    r = v["r"]
    inside = (x > IDENTITY_X_MIN) & (x < IDENTITY_X_MAX)

    def rel(a, b):
        """Symmetric relative difference, safe where both are zero."""
        return np.abs(a - b) / (np.abs(a) + np.abs(b) + 1e-300)

    def dnum(profile):
        """Numerical d/dr of the model profile `profile` (PCHIP), evaluated at the solver radii."""
        return PchipInterpolator(m["rstar"], m[profile]).derivative()(r)

    dphip_dr_from_y3 = v["dg0_dr"] * r * v["y3"] + v["g0"] * v["y3"] + v["g0"] * r * v["dy3_dr"]   # d(g r y3)/dr, product rule

    # Unno 18.14-18.17: left side x dy_k/dx = r dy_k/dr; right side as a list of its pieces (coefficients of v)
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
    unno_residual = 0.0                                              # the worst node of the four equations
    for left, right_pieces in equations.values():
        size = np.abs(left) + np.sum(np.abs(right_pieces), axis=0) + 1e-300   # sum of |pieces|, as check_linear_residual
        unno_residual = max(unno_residual, float(np.max(np.abs(left - np.sum(right_pieces, axis=0)) / size)))
    # Python note: np.sum(list of arrays, axis=0) adds the arrays node by node

    checks = {
        "HSE": np.percentile(rel(v["dp0_dr"], dnum("p0"))[inside], 95),
        "drho0/dr": np.median(rel(v["drho0_dr"], dnum("rho0"))[inside]),
        "rho' P vs U": np.percentile(rel(v["rhop_poisson"], v["rhop_unno"])[inside], 95),
        "drho' P vs U": np.percentile(rel(v["drhop_dr_poisson"], v["drhop_dr_unno"])[inside], 95),
        "dPhi'/dr": np.percentile(rel(v["dphip_dr"], dphip_dr_from_y3)[inside], 95),
        "Unno 18.14-17": unno_residual,
    }
    i_centre = np.argmax(x >= 2 * x[0])                              # first node at x >= 2 x0 (np.argmax: first True)
    central_layer = v["dxir_dr"][i_centre] / v["y1"][i_centre]       # dxi_r/dr / (xi_r/r): 1 if the centre is regular
    detail = (" ".join(f"{name}={value:.1e}" for name, value in checks.items())
              + f" | INFO central layer dxi_r/dr / (xi_r/r) at x = {x[i_centre]:.4f}: {central_layer:.3f}")
    return make_test("solver grid", float(max(checks.values())), tol, detail)


def compare_rhop_paths(v, xlim=None, factor=2.0):
    """
    Noise of d(rho')/dr by Unno and by Poisson, and a recommendation: the less noisy one if it is so
    by a factor >= `factor`, otherwise "either". discrepancy = median relative difference between
    the two paths (it measures whether the eigenfunction satisfies the equations, independent of noise).
    run_model calls it without xlim: the whole grid.

    NOTE: the noise is measured over the whole window, but the weak points of each path are LOCAL:
    Unno depends on A* (core edge; ionization zones in CESAM, see check_Astar.py), Poisson on the
    second derivative of y4. A global number can hide a local problem.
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
    pack: dict(terms={name: array}, order={name: ORDER_1 / ORDER_2}).
    NOTE: for the Energy equation with RHOP_METHOD = "Unno" this residual is zero BY CONSTRUCTION
    (see terms_energy in equations_functions.py): only with "Poisson" it tests something.
    """
    if not np.any(mask):
        return make_test("linear residual", np.nan, tol, "no nodes in the mask", passed=None)
    linear = {}                                            # the 1st-order terms only
    for name, term in pack["terms"].items():
        if pack["order"][name] == ORDER_1:
            linear[name] = term
    rows = np.vstack(list(linear.values()))                # one row per 1st-order term
    residual = np.abs(rows.sum(axis=0)) / (np.abs(rows).sum(axis=0) + 1e-300)   # relative residual at each node
    i_worst = np.where(mask)[0][residual[mask].argmax()]   # node (index in x) of the worst residual
    if x is None:
        detail = ""
    else:
        terms_there = " ".join(f"{name}={rows[j, i_worst]:+.2e}" for j, name in enumerate(linear))
        detail = f"x_worst={x[i_worst]:.6f} (node {i_worst}/{x.size}): " + terms_there
    return make_test("linear residual", float(residual[i_worst]), tol, detail)


def check_exclusion_identity(pack_all, pack_excluded, exclude, mask, tol=1e-9):
    """
    d = |R_all - R_excl| / R_all must be identically sum|T_excl| / sum|T_2nd order| (the ratio uses
    sums of |T|: removing a term subtracts exactly its |T| from the numerator). Negative control:
    if `exclude` does not touch this equation, d = 0 exactly. The detail measures the IMPORTANCE of
    the excluded terms, not robustness.
    """
    terms = pack_all["terms"]
    for name in exclude:
        if name in terms and pack_all["order"][name] != ORDER_2:      # a linear term: the identity does not apply
            return make_test("exclusion identity", np.nan, tol, f"{name} is not a 2nd-order term: identity not valid", passed=None)
    nonlinear_sum = sum_by_order(terms, pack_all["order"], ORDER_2, abs_mode=True)   # sum of |T| of the 2nd-order terms
    excluded_sum = np.zeros_like(nonlinear_sum)                                       # sum of |T| of the excluded terms
    for name in terms:
        if name in exclude:
            excluded_sum = excluded_sum + np.abs(terms[name])
    d_predicted = np.divide(excluded_sum, nonlinear_sum, out=np.full_like(nonlinear_sum, np.nan),
                            where=nonlinear_sum > 0)                                  # nan where there is no NL term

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
    """
    Point values are identical between grids by construction (chain rule, no finite differences).
    What can depend on the grid is what is integrated or counted: this compares, in every region,
    the shell NL budget of the dominant NL term (relative difference), the node-by-node share of
    the dominant NL term (percentage points), and the first crossing NL/L = 1.
    value = largest relative difference of the budgets. Regions without a value (nan), or present in only
    one grid, are skipped. If NO region can be compared, the result is an INFO (passed=None), not an OK.
    """
    s = pack_solver["summary"]
    mo = pack_model["summary"]

    budget_diff = {}                                       # relative difference of the NL budgets
    for key in s:
        if key.endswith("_ib_NL_pct") and key in mo and np.isfinite(s[key]) and np.isfinite(mo[key]):   # only regions present in BOTH grids
            budget_diff[key[:-10]] = abs(s[key] - mo[key]) / max(abs(s[key]), 1e-12)   # key[:-10] drops "_ib_NL_pct"
    nbn_diff = {}                                         # difference of the PP shares, in percentage points.
    for key in s:
        if key.endswith("_nbn_NL_pct") and key in mo and np.isfinite(s[key]) and np.isfinite(mo[key]):   # only regions present in BOTH grids
            nbn_diff[key[:-11]] = abs(s[key] - mo[key])    # key[:-11] drops "_nbn_NL_pct"
    if not budget_diff:                                    # nothing compared: an INFO, never a silent OK with value 0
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
    This is the DER_SNR idea (Stoehr et al. 2008). scale = 1.4826 MAD of the values.
    A median: it ignores noise present in less than half of the points (see local_noise).
    """
    y = np.asarray(y, float)
    d2 = y[:-2] - 2 * y[1:-1] + y[2:]                                   # second differences
    sigma = 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6) # noise of one point
    scale = 1.4826 * np.median(np.abs(y - np.median(y))) + 1e-300       # size of the curve itself
    return float(sigma / scale)


def local_noise(y, box=25, step=12, scale=None):
    """
    Worst LOCAL noise of a curve, relative to the size of the WHOLE curve.

    The noise (MAD of the second differences, as noise_level) is measured in small overlapping
    boxes of `box` points (starts every `step` points: some box always falls almost entirely inside
    a noisy zone), the LARGEST is kept and divided by the scale of the whole curve (not of the box:
    in a small box the curve barely changes and any noise would look huge).
    Tested on 24-09-2026 (noise 0.05 on cos(3x), 3000 points): whole star 9e-2, envelope 9e-2,
    ionization zone (60 points) 6e-2, core edge (30 points) 5e-2, clean curve 4e-9. An isolated
    spike of ~10 points is NOT counted (on purpose: it is a feature, see noise_cut.py).

    scale: default (None) 1.4826 MAD of the values. For a curve that is ~0 in most of the points
    (dGamma10/dr: Gamma1 flat except in the ionization zones) the MAD collapses and the ratio
    explodes without real noise (30-09-2026: 2.6e1 with the MAD, 7.6e-4 with max|y|,
    check_dgamma1.py). Pass scale = max|y| for such curves.
    A curve with fewer than box + 2 points has no complete box: the loop does not run and the result is 0
    (it looks "clean": nothing was measured).
    """
    y = np.asarray(y, float)
    d2 = y[:-2] - 2 * y[1:-1] + y[2:]                                   # second differences (cancel the smooth part)
    if scale is None:
        scale = 1.4826 * np.median(np.abs(y - np.median(y))) + 1e-300  # size of the whole curve (MAD)
    worst = 0.0
    for start in range(0, d2.size - box + 1, step):                     # overlapping boxes of `box` points
        chunk = d2[start:start + box]
        sigma = 1.4826 * np.median(np.abs(chunk - np.median(chunk))) / np.sqrt(6)   # noise of one point in this box
        worst = max(worst, sigma)
    return float(worst / scale)
#------------------------------------------------------------------------------------------

def check_surface_limit(results, m, l):
    """
    Validity of the outer mechanical boundary condition used by the solver (Unno et al. 1989, 2nd ed.).
    bc imposes y1 - y2 + y3 = 0 (18.49), the zero-boundary limit of (18.47), which needs (18.48):
        A*, Vg >> omega2, l(l+1)/omega2, 1
    It is checked HERE, not in the loaders, because omega2 is only known after find_modes, and at the
    point where bc imposes the condition: the last node of the model, x_last (solve_bvp keeps the end
    points of the initial mesh, so x_last of the solver = x_last of the model).

    Parameters
    ----------
    results : dict
        {mode: dict(omega2, sol, nodes)}, the output of find_modes.
    m : dict
        Model dict from load_model (uses x, Vg, As).
    l : int
        Spherical degree (0 for radial modes).

    Returns
    -------
    test : dict
        make_test dict. value = the smallest min(Vg, A*) / max(omega2, l(l+1)/omega2, 1) over the modes
        (the mode with the largest omega2 sets it); passed = None (INFO): Unno gives no number for ">>".
        A negative A* at x_last gives a negative value: there the limit does not hold.

    Example
    -------
    >>> report(check_surface_limit(results, m, 0), "modes")
    """
    Vg_last = float(m["Vg"][-1])                               # Vg at x_last, where bc imposes (18.49)
    As_last = float(m["As"][-1])                               # A* at x_last
    ratio_by_mode = {}                                         # {mode: min(Vg, A*) / largest right-hand side of (18.48)}
    for mode, r in results.items():
        omega2 = r["omega2"]
        largest_right_side = max(omega2, l * (l + 1) / omega2, 1.0)   # the three quantities of (18.48); for l = 0: max(omega2, 1)
        ratio_by_mode[mode] = min(Vg_last, As_last) / largest_right_side
    worst_ratio = min(ratio_by_mode.values())                 # the worst mode: the smallest margin
    ratios_text = " ".join(f"{mode}={ratio:.1f}" for mode, ratio in ratio_by_mode.items())
    detail = (f"at x_last={m['x'][-1]:.6f}: Vg={Vg_last:.3e} A*={As_last:.3e} | "
              f"min(Vg, A*)/max(omega2, l(l+1)/omega2, 1): {ratios_text}")
    return make_test("surface limit 18.48", worst_ratio, None, detail, passed=None)
