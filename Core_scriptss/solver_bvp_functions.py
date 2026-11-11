"""
solver_bvp_functions.py

Purpose:
    Eigenfrequencies and eigenfunctions of the adiabatic oscillation equations (Unno et al.
    1989, 2nd ed., 18.14-18.17), solved as a boundary value problem with scipy solve_bvp.

Input:
    The model dict of a loader (in memory): uses x, c1, Vg, U, As.

Output:
    - find_modes returns {mode: dict(omega2, sol, nodes)}.
    - save_eigenfunctions writes <base>_y.txt (x y1 y2 y3 y4) and <base>_dy.txt (x dy1..dy4), %.8e.

How to run:
    Not run by itself: import it.
        from solver_bvp_functions import find_modes
        modes = find_modes(model, 0, 4, 10.0)       # l = 0, F..4H, omega2_hint = 10
    run_model.py calls it in STEP 3. Check that a change does not alter any number:
        python check_solver_unchanged.py before     (BEFORE editing: saves the reference)
        python check_solver_unchanged.py after      (AFTER: must print IDENTICAL)

Main functions:
    build_bvp           builds (fun, bc, interp) for solve_bvp: the 4 ODEs, the boundary
                        conditions and the model splines
    guess_mode_shapes   initial guess for mode k, built from the asymptotic structure of the
                        equations (no empirical constants)
    count_nodes         number and position of the zeros of xi_r = x y1, on the continuous
                        solution and above X_MIN_NODE
    scuflaire_osaki_n   signed radial order (phase plane); for l = 0 it must equal the node
                        count, otherwise there are spurious crossings
    solve_mode          solve_bvp with the config parameters (BVP_TOL, BVP_MAXNODES) <why it is kept: to write>
    save_eigenfunctions saves y_k and dy_k/dx to <base>_y.txt and <base>_dy.txt
                        (called from run_model, STEP 3)
    find_modes          sweeps omega2 and accepts each mode with 4 filters:
                        converges, k nodes, not a duplicate, BCs satisfied

Depends on:
    numpy, scipy (PchipInterpolator, solve_bvp, brentq),
    config (BVP_TOL, BVP_MAXNODES, BVP_BC_TOL, X_MIN_NODE, NODE_SEARCH_N_DENSE,
            MODE_SEARCH_N_GRID, MODE_SEARCH_MAX_ROUNDS).

Used by:
    run_model.py, run_gamma1_grid.py, robustness_functions.py, delta_eigenfunctions.py,
    dedalus_functions.py, check_newton_dedalus.py, check_solver_unchanged.py, test_dedalus.py,
    test_modes.py, test_solver_plots.py.

History:
    2026-09-24  reviewed: comments in English; the unused re-export of plot_eigenfunctions and
                plot_xi_r_nodes from plot_functions removed (run_model imports them from
                plot_functions directly). No number changes.
    2026-10-05  constants moved to config (BVP_BC_TOL, MODE_SEARCH_N_GRID, MODE_SEARCH_MAX_ROUNDS,
                NODE_SEARCH_N_DENSE); equation numbers checked with Unno et al. 1989 (A* is 18.21; surface
                18.46 and 18.49; central 18.29 has l in the denominator; normalization 18.58); docstrings
                and Python notes; To do of the central condition for l = 0 (decision 04-10); the
                Scuflaire-Osaki WARNING moved after filters (c) and (d); "Search ranges" table in find_modes.
                check_solver_unchanged.py: IDENTICAL after every change.
    2026-10-08  To do "outermost point is not x = 1" (options A / B, check_surface_normalization.py);
                xi_r_at: why np.atleast_1d is kept (FakeSol). Diff empty.
    2026-10-09  review: History completed; separators and blank lines as in the other modules; To do on
                l > 0; t -> x_point in xi_r_at. No change in the results.
    2026-10-13  review: docstring of guess_mode_shapes (asymptotic, not exact); Python note of the two
                breaks moved; To do bullet on l > 0 cleaned; Last check. No change in the results.
                count_nodes and scuflaire_osaki_n: the vectorized search of sign changes (np.where on
                shifted arrays) written as a plain for loop, easier to read. Same result.
    2026-10-29  <what changed: to write>
    2026-11-01  To do of the CVd / EIXd wiggles in CESAM VI (wiggle_check.py).
    2026-11-08  review: Author, Created, Input, Output, How to run; To do of the initial guess (moved from
                config.py); To do bullets formatted; the wiggle To do flagged (PCHIP is already used: see
                below). Physics of fun and bc re-checked: no change. check_solver_unchanged: <IDENTICAL>.

To do:
    - OUTERMOST POINT IS NOT x = 1 (PENDING DECISION, to discuss with the supervisor).
      bc imposes the two surface conditions (18.46), (18.49) AND the normalization y1 = 1 (18.58)
      at the LAST node of the model grid, x_last, which is not always the photosphere:
          MESA (DS, CC, HADS)   x_last = 1.000000
          CESAM I-IX            x_last = 1.0003 - 1.0008
          GYRE BC_I-III         x_last = 1.0023 - 1.0031   (the .GYRE includes some atmosphere)
      * Normalization: equations_functions applies Am * Y00 (2nd-order terms) without renormalizing,
        so Am = xi_r/R at x_last, not at the photosphere. Effect, xi_r/R at x = 1
        (check_surface_normalization.py, 05-10-2026):
            MESA    0 %                         (F, 1H, 2H)
            CESAM   F -0.1..-0.3 %,  1H -0.2..-0.6 %,  2H -0.3..-1.0 %
            GYRE    F -0.4..-0.7 %,  1H -1.1..-1.4 %,  2H -1.6..-2.2 %
        Option A (recommended): renormalize to y1(x = 1) = 1 after solving (the shape does not change;
          all the results shift by <= 2 %: rerun). delta_eigenfunctions also calls build_bvp and uses
          the same bc for the Newton step (delta y): change it there too, so that delta y is
          normalized like the mode.
        Option B: keep it and document it ("Am refers to xi_r/R at the outermost point of the model").
      * Surface conditions: they also act at x_last. delta p = 0 at the top of the model is the usual
        choice; with option A they stay at x_last (only the normalization moves to x = 1).
    - CENTRAL BOUNDARY CONDITION FOR l = 0 (found on 24-09-2026; kept as it is on purpose,
      decision of 04-10-2026 with the supervisor).
      The first central condition, c1 omega2 y1 - l y2 = 0 (Unno 18.29), is right for l >= 1,
      but for l = 0 it becomes y1 = 0 at the innermost point, while a radial mode has
      y1 = xi_r/r -> constant at the centre. The regular condition for l = 0 (from 18.14 at
      x -> 0) is 3 y1 + Vg (y2 - y3) = 0, the same relation used by guess_mode_shapes.
      Test on a smooth synthetic star (F, 1H, 2H): omega2 changes only 1e-8, but the current
      condition creates an artificial boundary layer, y1 = y1c (1 - (x0/x)^3): y1 = 0 at x0, and
      dxi_r/dr is 3x the true value at x0 (38 % at 2 x0, 11 % at 3 x0, 2 % at 5 x0, 0.3 % at 10 x0).
      Seen in the saved eigenfunctions: y1(x0) = 5e-53, the condition really forces y1 = 0.
      This is the "central boundary layer" of X_MIN_NODE in config.py. With X_CUT_LOW = 0.001,
      that layer (x < ~0.01) is inside the working window: terms with dxi_r/dr (CIV, CVII, MII...)
      are affected there. Proposed fix (not applied): in bc, if l == 0 use
      3 * y0[0] + Vg_0 * (y0[1] - y0[2]) as the first condition, with Vg_0 = interp["Vg"](x0).
    - Mode numbering: here F -> n = 0, 1H -> n = 1, ... GYRE uses the Eckart-Scuflaire-Osaki-Takata
      scheme (n_pg), where the radial F may be labelled n_pg = 1: check before comparing with GYRE.
    - Initial guess: try other shapes for guess_mode_shapes (moved from the To do of config.py, 08-11-2026).
    - Idea: GYRE's first integral I_0 for radial modes (Takata 2006a) must vanish everywhere and
      jumps at badly represented discontinuities: a possible extra check of the modes.
    - Wiggles of CVd / EIXd at x 0.9983-0.9866 in CESAM VI (01-11-2026, wiggle_check.py): interpolation
      ringing on the solver mesh. The model-mesh values lie on the solver curve, but the curve swings BETWEEN
      model nodes; the model values themselves alternate slightly node to node there, and the cubic
      interpolation amplifies it. Centred on the base of CZ_3 (x = 0.998418), where A* crosses zero (change
      of slope). +-20 % of ~1e-6, 1000 x below the surface peak: no effect on the budgets; not removed by the
      smoothing (wavelength = model-node spacing, ~6e-5).
      TO CHECK (08-11-2026): the fix proposed here was "PCHIP of the background in solver_grid_variables",
      but grid_functions already interpolates the background with PCHIP. The cubic part may be the spline of
      the eigenfunctions (sol.sol). Find the source, then move this To do to the module where it happens.
    - IMPORTANT: the module is built for RADIAL modes (l = 0). fun and bc accept any l, but for l > 0 these
      parts must change: guess_mode_shapes (cos(k pi x) and the l = 0 central relation for y2), the names
      F, 1H, ... and the node counting (g modes also have nodes: use the Scuflaire-Osaki order), and the
      central condition (18.29) is then the right one (the l = 0 issue above disappears).

Last check: 08-11-2026
"""
import numpy as np                             # arrays and maths
from scipy.interpolate import PchipInterpolator   # monotonic splines of the model coefficients
from scipy.integrate import solve_bvp          # the boundary value problem solver
from scipy.optimize import brentq              # root finder, to locate the nodes precisely
from config import BVP_TOL, BVP_MAXNODES, BVP_BC_TOL            # solve_bvp: tolerance, maximum nodes, maximum residual of the BCs
from config import X_MIN_NODE, NODE_SEARCH_N_DENSE              # node counting: zeros below X_MIN_NODE ignored, dense grid to bracket them
from config import MODE_SEARCH_N_GRID, MODE_SEARCH_MAX_ROUNDS   # mode search: points of each omega2 sweep, number of widenings

# ---------------------------------------------------------------
def build_bvp(model, l):
    """
    Build (fun, bc, interp) for solve_bvp, with the model and the degree l built in.

    Adiabatic Unno system (2nd ed., 18.14-18.17) in x = r/R (18.13), with the variables (18.1-18.4)
        y1 = xi_r/r,  y2 = (p'/rho + Phi')/(g r),  y3 = Phi'/(g r),  y4 = (dPhi'/dr)/g.
    The coefficients are Vg, U (18.18), c1 (18.19) and A* (18.21). The eigenvalue is p[0] = omega2,
    dimensionless (18.20): omega2 = sigma^2 R^3 / (G M).

    Parameters
    ----------
    model : dict
        Model dict from load_model (uses x, c1, Vg, U, As).
    l : int
        Spherical degree (0 for radial modes).

    Returns
    -------
    fun : function
        fun(x, y, p) -> dy/dx, the 4 ODEs.
    bc : function
        bc(y0, yR, p) -> residuals of the 4 boundary conditions + the normalization.
    interp : dict
        The model splines {"c1", "Vg", "U", "As"}, in case they are needed outside
        (e.g. the initial guess uses Vg).

    Python note: fun and bc are CLOSURES: functions defined inside another function. They "remember" the
      variables of build_bvp (interp, l, l_times_l_plus_1, c1_innermost) after build_bvp has finished.
      This is how solve_bvp can call them with only (x, y, p) although they need the model.
    """
    x_innermost = model["x"][0]                                # first node of the grid (the centre itself was dropped by the loader)
    interp = {}                                                # one monotonic spline per model coefficient
    for name in ("c1", "Vg", "U", "As"):
        interp[name] = PchipInterpolator(model["x"], model[name], extrapolate=False)
        # Python note: PCHIP = piecewise cubic that never overshoots (no artificial wiggles between nodes);
        #   extrapolate=False gives NaN outside [x[0], x[-1]], so a call out of range never goes unnoticed
    l_times_l_plus_1 = l * (l + 1)                             # l(l+1), it appears in (18.14) and (18.17)
    c1_innermost = float(interp["c1"](x_innermost))            # c1 at the first node: computed once, not in every call to bc

    def fun(x, y, p):
        """The 4 ODEs of Unno 18.14-18.17: x dy_k/dx = linear combination of y1..y4."""
        omega2 = p[0]                                          # the eigenvalue (the only unknown parameter)
        c1 = interp["c1"](x)                                   # evaluate each model spline at the points x
        Vg = interp["Vg"](x)
        U = interp["U"](x)
        As = interp["As"](x)
        y1, y2, y3, y4 = y                                     # the 4 rows of y
        # Python note: y has shape (4, N); "a, b, c, d = y" unpacks its 4 ROWS (each one a 1D array of length N)
        x_safe = np.maximum(x, 1e-6)                           # never divide by 0 (x >= x_innermost > 0 anyway: a safety net)
        dy1 = ((Vg - 3) * y1 + (l_times_l_plus_1 / (c1 * omega2) - Vg) * y2 + Vg * y3) / x_safe                    # 18.14
        dy2 = ((c1 * omega2 - As) * y1 + (As - U + 1) * y2 - As * y3) / x_safe                                     # 18.15
        dy3 = ((1 - U) * y3 + y4) / x_safe                                                                         # 18.16
        dy4 = (U * As * y1 + U * Vg * y2 + (l_times_l_plus_1 - U * Vg) * y3 - U * y4) / x_safe                     # 18.17
        return np.vstack((dy1, dy2, dy3, dy4))
        # Python note: np.vstack stacks the four 1D arrays as the ROWS of a (4, N) array, the shape solve_bvp expects

    def bc(y0, yR, p):
        """
        Boundary conditions (Unno et al. 1989, 2nd ed.) + normalization. y0 = solution at the FIRST node
        of the grid, yR = at the LAST node ("R" = right end of the grid, not the stellar radius).
        """
        omega2 = p[0]
        return np.array([
            c1_innermost * omega2 * y0[0] - l * y0[1],   # centre 1: (18.29) multiplied by l. (18.29) has l in the denominator:
                                                         #   it is derived for l >= 1; for l = 0 this form forces y1(x0) = 0 (see To do)
            l * y0[2] - y0[3],                           # centre 2 (18.30): for l = 0, dPhi'/dr = 0
            (l + 1) * yR[2] + yR[3],                     # surface 1 (18.46), potential condition: Phi' matches the outside solution ~ r^-(l+1)
            yR[0] - yR[1] + yR[2],                       # surface 2 (18.49), mechanical: delta p = 0. It is the zero-boundary limit of
                                                         #   (18.47), valid if (18.48) A*, Vg >> omega2, l(l+1)/omega2, 1: this is why the
                                                         #   loaders check Vg > VG_SURFACE_MIN near the surface
            yR[0] - 1.0,                                 # normalization (18.58): y1 = 1 at the LAST node of the grid (x = 1 MESA,
                                                         #   ~1.0005 CESAM, ~1.003 GYRE), as in Unno: see To do
        ])
        # Python note: solve_bvp needs n + k residuals = 4 equations + 1 unknown parameter (omega2) = 5.
        #   Each condition is written as "something = 0", and bc returns that "something".

    return fun, bc, interp
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def guess_mode_shapes(x, mode, interp_Vg):
    """
    Initial guess of y1..y4 for solve_bvp, for the radial mode `mode` ("F", "1H", "2H", ...).

    WHY A GUESS: solve_bvp is a Newton method. It starts from an approximate solution and corrects it
    until the equations hold. If the start has the right SHAPE, it converges to the wanted mode; if not,
    it drifts to another mode or fails. So the guess must have the right shape, not the right values.

    WHY THE SAME FORMULA WORKS FOR EVERY STAR: the guess only needs the generic shape of a radial
    mode; the star enters through its own Vg profile.
      y1 = xi_r / r      is constant at the centre (xi_r ~ r there: the central point does not move)
                         and crosses zero k times for the mode with k nodes.
      y2 - y3 = p'/(rho0 g0 r)  is fixed by the two boundary conditions, through Vg only:
          centre  (18.14 with l = 0, Vg -> 0, y1 ~ const so x dy1/dx ~ 0):
                  0 ~ -3 y1 - Vg (y2 - y3)   ->   y2 - y3 ~ -3 y1 / Vg    (large: 1/Vg ~ 1/r^2)
          surface (18.49, delta p = 0):
                  y1 - y2 + y3 = 0           ->   y2 - y3 = y1
          ONE formula does both:  y2 - y3 = y1 (Vg - 3) / Vg = y1 - 3 y1 / Vg
                  Vg -> 0:   the -3 y1 / Vg term dominates  -> -3 y1 / Vg   (centre, OK)
                  Vg -> oo:  the -3 y1 / Vg term vanishes   -> y1           (surface, OK)
          Vg(x) comes from the model, so the guess adapts to each star by itself: no empirical constant.
      y3 = y4 = 0        the gravitational potential Phi' is not free: it is the RESPONSE to the perturbed
                         density (Poisson). With the inverse relations (Unno 18.5, 18.6) and the adiabatic
                         rho' (Unno 14.1), rho'/rho0 = A* y1 + Vg (y2 - y3), so the right-hand side of 18.17 is
                             U A* y1 + U Vg y2 + [l(l+1) - U Vg] y3 - U y4  =  U rho'/rho0 + l(l+1) y3 - U y4.
                         U rho'/rho0 is the source: it enters 18.17 and builds y4; y4 then builds y3 through
                         18.16, which has no source of its own. Starting at 0 means "the solver builds the
                         potential from y1 and y2"; any other value would be invented and could contradict them.
    The only star-dependent input is omega2_hint, passed separately to solve_bvp by find_modes.

    BUILT FOR l = 0 (To do, future work): cos(k pi x) is constant at the centre and the "-3" of the
    central relation comes from the radial divergence; for l > 0 both change.

    
    ----------
    x : np.ndarray
        Grid, strictly increasing, x[0] > 0 (y2 diverges at x = 0).
    mode : str
        "F", "1H", "2H", ... -> k = number of nodes of y1 in (0, 1).
    interp_Vg : function
        Spline of Vg (interp["Vg"] from build_bvp: the SAME Vg the solver uses).

    Returns
    -------
    guess_array : np.ndarray, shape (4, N)
        The guess of y1..y4, in the form solve_bvp expects (one row per variable).
    """
    x = np.asarray(x, float)
    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing")
    if x[0] <= 0:
        raise ValueError("the grid cannot start at x = 0 (y2 diverges there)")

    expected_nodes = 0 if mode == "F" else int(mode.rstrip("H"))   # "F" -> 0 nodes; "3H" -> 3
  
    # y1: constant at the centre, k zeros in (0, 1). cos(k pi x) does both. At x = 1 it is cos(k pi) = (-1)^k,
    # so the factor (-1)^k makes y1(1) = +1: the normalization imposed by bc (18.58). For F: y1 = 1 everywhere
    y1 = (-1.0) ** expected_nodes * np.cos(expected_nodes * np.pi * x)  

    # y3, y4: the potential and its derivative start at 0 (see WHY above: the solver builds them from y1, y2)
    y3 = np.zeros_like(x)
    y4 = np.zeros_like(x)
    Vg = np.maximum(interp_Vg(x), 1e-12)              # avoid 0/0 at the innermost node

    # y2 - y3 = y1 (Vg - 3)/Vg: -3 y1/Vg at the centre (Vg -> 0), y1 at the surface (Vg -> oo); see WHY above
    y2 = y3 + y1 * (Vg - 3.0) / Vg

    guess_array = np.vstack([y1, y2, y3, y4])
    if not np.all(np.isfinite(guess_array)):
        raise ValueError("non-finite guess: check the support of interp_Vg")
    return guess_array
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def count_nodes(sol, x_min=X_MIN_NODE, n_dense=NODE_SEARCH_N_DENSE):
    """
    Nodes (zeros) of xi_r = x y1 on the continuous solution sol.sol (collocation spline), for x > x_min.

    Parameters
    ----------
    sol : solve_bvp solution (or DedalusSol, same .x and .sol(x) contract)
    x_min : float, optional
        Zeros below x_min are not counted (central boundary layer). Default X_MIN_NODE (config).
    n_dense : int, optional
        Points of the dense grid used to bracket the zeros. Default NODE_SEARCH_N_DENSE (config).

    Returns
    -------
    num_nodes : int
        Number of nodes.
    nodes : np.ndarray
        Their positions in x.
    """
    x_dense = np.linspace(sol.x[0], sol.x[-1], n_dense)    # dense grid to bracket the zeros
    xi_r_dense = x_dense * sol.sol(x_dense)[0]               # xi_r/R = x y1 on the dense grid

    def xi_r_at(x_point):
        """xi_r(x_point)/R = x_point * y1(x_point), on the continuous solution (for brentq, which needs a plain number)."""
        y1 = sol.sol(np.atleast_1d(x_point))[0][0]   # shape (4, 1): first [0] = the row of y1, second [0] = its only value
        # Python note: np.atleast_1d turns a single number into an array of one element. Kept ON PURPOSE:
        #   the scipy and Dedalus solutions accept a single number, but FakeSol (test_solver_plots) always
        #   returns an array; with atleast_1d all three give the same shape (4, 1), so [0][0] works for all.
        return float(x_point) * float(y1)
    
    # intervals [i, i+1] with a sign change of xi_r: negative product <=> one positive and one negative
    # => there is a zero in between. Only intervals that start above x_min (outside the noisy centre)
    intervals_with_zero = []
    for i in range(len(xi_r_dense) - 1):                       # -1: the last point has no right neighbour
        if xi_r_dense[i] * xi_r_dense[i + 1] < 0 and x_dense[i] > x_min:
            intervals_with_zero.append(i)
    nodes = []
    for i in intervals_with_zero:
        nodes.append(brentq(xi_r_at, x_dense[i], x_dense[i + 1], xtol=1e-12))
    nodes = np.array(nodes)
    # Python note: brentq(f, a, b) finds the x in [a, b] where f(x) = 0, if f(a) and f(b) have opposite signs
    #   (guaranteed here by the sign change). The list comprehension does it once per interval.
    return len(nodes), nodes
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def scuflaire_osaki_n(sol, x_min=X_MIN_NODE, n_dense=NODE_SEARCH_N_DENSE):
    """
    Signed radial order of Scuflaire (1974) and Osaki (1975), from the phase plane (y1, y2).

    n = - sum over the zeros of y1 (x > x_min) of sign(y2 * dy1/dx). Convention n0 = 0: F -> 0, 1H -> 1, ...
    For l = 0 every crossing must be p-like, so n must equal the node count of count_nodes:
    if it is smaller, there are g-like (or spurious) crossings.

    Sign: in OUR Unno variables, (18.14) at y1 = 0 with l = 0 gives x dy1/dx = Vg (y3 - y2), and
    |y3| << |y2| in the envelope, so a p-like crossing has y2 * dy1/dx < 0. Hence the minus sign in
    front of the sum: the textbook formula assumes the opposite orientation of the phase plane.

    Parameters
    ----------
    sol : solve_bvp solution (or DedalusSol: same .x and .sol(x) contract)
    x_min : float, optional
        Zeros below x_min are not counted (central boundary layer). Default X_MIN_NODE (config).
    n_dense : int, optional
        Points of the dense grid used to bracket the zeros. Default NODE_SEARCH_N_DENSE (config).

    Returns
    -------
    n : int
        Signed radial order.
    """
    x_dense = np.linspace(sol.x[0], sol.x[-1], n_dense)          # dense grid to bracket the zeros
    y1, y2 = sol.sol(x_dense)[:2]                                 # rows 0 and 1 of the solution: y1, y2
    # Python note: sol.sol(x) returns a (4, N) array; [:2] takes the first two rows, unpacked into y1 and y2
    total = 0                                                    # sum of the signs of the crossings
    for i in range(len(y1) - 1):                                 # interval [i, i+1]
        if y1[i] * y1[i + 1] < 0 and x_dense[i] > x_min:         # y1 changes sign: one crossing
            y2_at_crossing = 0.5 * (y2[i] + y2[i + 1])           # y2 at the zero ~ mean of its two neighbours
            jump_of_y1 = y1[i + 1] - y1[i]                       # its sign = sign of dy1/dx at the zero
            total += np.sign(y2_at_crossing * jump_of_y1)        # +1 or -1 for this crossing
    return int(-total)                                           # minus sign: see "Sign" in the docstring
# ---------------------------------------------------------------




# ---------------------------------------------------------------
def save_eigenfunctions(sol, omega2, path_base):
    """
    Save y_k and dy_k/dx on the solver grid, to <path_base>_y.txt and <path_base>_dy.txt.
    Called from run_model (STEP 3).

    Parameters
    ----------
    sol : scipy solve_bvp result
        The accepted mode (find_modes).
    omega2 : float
        Its eigenvalue, written in the header of both files.
    path_base : str
        Path without the ending: "_y.txt" and "_dy.txt" are added.

    Output
    ------
    Two text files, one row per node: x y1 y2 y3 y4 and x dy1 dy2 dy3 dy4 (format %.8e).
    """
    np.savetxt(path_base + "_y.txt",  np.column_stack([sol.x, sol.y.T]),
               header=f"x y1 y2 y3 y4   omega2={omega2:.10f}", fmt="%.8e")
    np.savetxt(path_base + "_dy.txt", np.column_stack([sol.x, sol.yp.T]),
               header=f"x dy1 dy2 dy3 dy4   omega2={omega2:.10f}", fmt="%.8e")
    # Python note: sol.y has shape (4, N) (one ROW per variable); .T transposes it to (N, 4) (one row per node),
    #   and np.column_stack puts x in front as the first column: (N, 5)
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def find_modes(model, l, max_harmonic, omega2_hint, x_min_node=X_MIN_NODE,
               n_grid=MODE_SEARCH_N_GRID, max_rounds=MODE_SEARCH_MAX_ROUNDS, bc_tol=BVP_BC_TOL):
    """
    Find the modes F, 1H, ..., {max_harmonic}H by their number of nodes of xi_r.
    For each mode omega2 is swept on a geometric grid [omega2_min, omega2_max] (n_grid points); the first
    solution is accepted that (a) converges, (b) has exactly k nodes, (c) is not an omega2 already
    accepted (the solver can jump back to a previous mode; "the same omega2" = equal to 1 part in 1e6)
    and (d) satisfies the BCs (largest residual <= bc_tol).

    Search ranges (P = omega2 of mode k-1, hint = omega2_hint). These numbers are part of the
    algorithm, not physical parameters, so they are written here and not in config:
        F, round 1            [0.3 hint, 3 hint]             a factor 10 around the hint
        F, next rounds        [min / 2, 2 max]               wider on both sides
        k > 0, round 1        [1.25 P, max(3 P, 2 hint)]     25 % above mode k-1, so the solver does not
                                                             fall back on it; omega2 of consecutive radial
                                                             overtones grows by a factor ~1.5-3
        k > 0, next rounds    [1.02 P, max(2 max, 3 min)]    closer to mode k-1 (in case mode k is less than
                                                             25 % above it) and higher. 2 % is only a small
                                                             margin: if the solver falls back on mode k-1,
                                                             filter (b) rejects it (k-1 nodes, not k)
    If mode k-1 was not found, mode k uses the ranges of F (filter (b) still selects k nodes).
    If no solution passes the 4 filters, the range is widened, up to max_rounds times.
    Parameters
    ----------
    model : dict
        Model dict from load_model.
    l : int
        Spherical degree.
    max_harmonic : int
        Highest overtone searched (0 = only F).
    omega2_hint : float
        First guess of omega2 of F (config.OMEGA2_HINT); F is searched in [0.3, 3] * hint.
    x_min_node : float, optional
        See count_nodes. Default X_MIN_NODE (config).
    n_grid, max_rounds : int, optional
        Points of each sweep and number of widenings. Defaults MODE_SEARCH_N_GRID, MODE_SEARCH_MAX_ROUNDS (config).
    bc_tol : float, optional
        Maximum allowed residual of the boundary conditions. Default BVP_BC_TOL (config).

    Returns
    -------
    results : dict
        {mode: dict(omega2, sol, nodes)}; the modes not found are not in it.

    History:
        2026-10-05  the Scuflaire-Osaki WARNING moved after filters (c) and (d): before, it was also
                    printed for candidates that were then rejected. It now prints the node positions.
    """
    fun, bc, interp = build_bvp(model, l)
    x = model["x"]
    results = {}

    for expected_nodes in range(max_harmonic + 1):              # k = 0 (F), 1 (1H), 2 (2H), ...
        mode = "F" if expected_nodes == 0 else f"{expected_nodes}H"
        guess = guess_mode_shapes(x, mode, interp["Vg"])
        if expected_nodes == 0:
            previous_mode = None                                 # F has no previous mode
        else:
            previous_mode_name = "F" if expected_nodes == 1 else f"{expected_nodes - 1}H"
            previous_mode = results.get(previous_mode_name)      # None if that one was not found
            # Python note: dict.get(key) returns None if the key is missing (dict[key] would raise a KeyError)

        if previous_mode is None:
            omega2_min, omega2_max = 0.3 * omega2_hint, 3.0 * omega2_hint   # F: a wide range around the hint (a factor 10 in omega2)
        else:
            omega2_min, omega2_max = 1.25 * previous_mode["omega2"], max(3.0 * previous_mode["omega2"], 2.0 * omega2_hint)
            # overtone k: start 25 % above mode k-1 (so the solver does not fall back on it); omega2 of
            # consecutive radial overtones grows by a factor ~1.5-3, so 3x the previous mode covers the next one

        found = False
        for _ in range(max_rounds):                              # _ : we only want to repeat, the counter is not used
            for omega2_trial in np.geomspace(omega2_min, omega2_max, n_grid):
                # Python note: np.geomspace gives points equally spaced in LOG scale (each one a fixed factor
                #   above the previous): as dense near omega2_min as near omega2_max, in relative terms
                #sol = solve_mode(fun, bc, x, guess, omega2_trial)
                sol = solve_bvp(fun, bc, x, guess, p=np.array([omega2_trial]),
                                tol=BVP_TOL, max_nodes=BVP_MAXNODES, verbose=0)
                # Python note: p = the UNKNOWN parameters that solve_bvp also solves for (here only omega2);
                #   verbose=0 keeps it silent (1 or 2 print its iterations: useful when a mode does not converge)
                # (a) did the solver converge to a physical omega2?
                if not sol.success:
                    continue
                omega2 = float(sol.p[0])
                if not (np.isfinite(omega2) and omega2 > 0):
                    continue
                # (b) does it have exactly k nodes?
                num_nodes, nodes = count_nodes(sol, x_min_node)
                if num_nodes != expected_nodes:
                    continue
                # (c) is it an omega2 already accepted? (the solver can jump back)
                duplicated = any(abs(omega2 - accepted_mode["omega2"]) / omega2 < 1e-6    # same omega2 to 1 part in a million = same mode
                                 for accepted_mode in results.values())
                # Python note: any(... for ... in ...) is a generator expression: it stops at the first True
                if duplicated:
                    continue
                # (d) does it really satisfy the boundary conditions?
                if np.max(np.abs(bc(sol.y[:, 0], sol.y[:, -1], sol.p))) > bc_tol:
                    continue
                # accepted. Phase-plane check (only a warning): for l = 0 every crossing must be p-like,
                # so the signed Scuflaire-Osaki order must equal the node count
                scuflaire_osaki_order = scuflaire_osaki_n(sol, x_min_node)
                if scuflaire_osaki_order != num_nodes:
                    print(f"  WARNING {mode}: Scuflaire-Osaki order {scuflaire_osaki_order} != {num_nodes} nodes "
                          f"(g-like/spurious crossings); nodes at x = {np.round(nodes, 5)}")
                results[mode] = dict(omega2=omega2, sol=sol, nodes=nodes)
                print(f"{mode:>3s} found: omega2 = {omega2:.6f}  ({num_nodes} nodes)")
                found = True 
                break # leaves only the INNER loop (omega2 sweep); the flag "found" leaves the outer one below
            if found:
                break # leaves the outer loop (rounds)
            # widen the range and try again
            if previous_mode is not None:
                omega2_min, omega2_max = 1.02 * previous_mode["omega2"], max(2.0 * omega2_max, 3.0 * omega2_min)   # get closer to mode k-1 (2 % above) and look higher
            else:
                omega2_min, omega2_max = omega2_min / 2.0, 2.0 * omega2_max                                        # F: double the range on both sides
            # Python note: in "a, b = expr1, expr2" Python computes BOTH expressions first, with the OLD values,
            #   and only then assigns them. So 3.0 * omega2_min above uses the omega2_min of THIS round, not the
            #   new 1.02 * previous one. E.g. round 1 [1.25 P, 3 P] (P = omega2 of mode k-1) -> round 2 [1.02 P, 6 P]
        if not found:
            print(f"{mode:>3s} NOT found")

    return results
# ---------------------------------------------------------------