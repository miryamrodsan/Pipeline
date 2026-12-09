"""
dedalus_functions.py

Purpose:
    The adiabatic Unno system (18.14-18.17), l = 0, solved with Dedalus v3: an independent cross-check
    of solver_bvp_functions. Same equations and same boundary conditions, a completely different
    numerical method: each eigenfunction is a SUM OF CHEBYSHEV POLYNOMIALS in each piece ("domain") of
    the star, and omega2 comes out as an EIGENVALUE of the resulting matrix.
    In simple words: the same calculation done with a second, different calculator. If both give the
    same omega2, the result is not a numerical artefact of one of the methods.
    OPTIONAL module: run_model imports it inside try / except; without Dedalus a warning is printed and
    the cross-check of STEP 3 is skipped (no result of the pipeline depends on it).

How it works (the ideas behind the code):
    - Chebyshev polynomials (not powers x^k, not Fourier, not equispaced points): the star is not
      periodic (Fourier fails at the edges), powers x^k amplify rounding errors (x^20 ~ x^21), and
      equispaced points make the polynomial oscillate near the edges (Runge); Chebyshev points cluster
      near the edges (the surface!) and T_n(cos t) = cos(n t) is Fourier in disguise (fast, and the
      error falls exponentially for smooth functions).
    - DOMAINS: one Chebyshev sum for the whole star has too few points where the star changes fast
      (the A* spike at the edge of a convective core, an ionization zone, a density jump) and
      converges to "another star". The star is cut into pieces, each with its own sum, sewn together
      (y1, z2, z3, y4 continuous at each cut). auto_splits chooses the cuts by itself (bisection: a
      domain is cut in halves until a Chebyshev sum represents the four coefficients c1, Vg, U, A*).
    - REGULARIZED variables z2 = x^2 y2, z3 = x^2 y3: y2, y3 ~ 1/x^2 at the centre, which no sum of
      polynomials can represent; z2, z3 are smooth (without them the convergence stalls at 1-2 %).
    - TAU method (the "lift"): a polynomial with N+1 coefficients cannot satisfy the equation at N+1
      points AND the boundary conditions; each equation gets one extra unknown tau times the LAST
      Chebyshev polynomial (the finest, least important detail). With enough resolution tau ~ 0.
    - SHIFT-INVERT (solve_sparse with a target): only the eigenvalues close to a target are computed.
    - DRIFT certificate: a true mode does not move when the resolution grows; a spurious eigenvalue
      (an artefact of the finite matrix) does.

Main functions:
    auto_splits             automatic domain cuts for any star (recursive bisection; + the surface cut)
    build_evp               the eigenvalue problem (domains, model coefficients, equations, BCs)
    get_eigenfunction       the eigenfunction of the eigenvalue closest to a target, in Unno's y1..y4
    count_nodes_y1          number of nodes of y1 (x > config.X_MIN_NODE, as solve_bvp)
    real_positive_eigenvalues  keeps the eigenvalues that can be oscillation modes
    find_modes_dedalus      BLIND search of the modes (sweep, drift certificate, label by nodes)
    as_bvp_solution         dresses a Dedalus eigenfunction as a solve_bvp solution (.x, .y, .p, .sol)
    solve_mode_dedalus      solves ONE mode and returns it dressed (for the 2nd-order chain)
    newton_step_dedalus     Newton step (delta omega2, delta y) with Dedalus: the independent newton_step_all
    compare_mode_dicts      the table of the cross-check (modes paired by label, never by omega2)
    solve_spectrum          the whole spectrum at two resolutions (only for smooth synthetic stars)
    Helpers: chebyshev_represents, split_until_resolved, model_coefficient_on, grid_field, make_lift,
             add_model_domains, add_unknowns, add_continuity, sizes_per_domain.

Conventions:
    Identical to build_bvp: x = r/R*, omega2 in units of G M / R^3, eigenfunctions normalized with
    y1 = 1 at the outermost grid point. NOTE: Dedalus' Gauss points never touch the domain edges,
    so that point is not exactly the surface: on a surface domain [0.99, 1] with 160 points it is
    ~2e-7 below it (distance ~ (b - a) pi^2 / (16 N^2)), and y1 changes there by ~1e-6 (relative):
    negligible for frequencies; keep it in mind only if AMPLITUDES are compared with solve_bvp.
    Names in the equation texts: <variable>_d<domain number>, e.g. y1_d0, Vgx2_d3, tau2_d1.
    Only l = 0 (radial modes): the l > 0 branch was never validated and was removed on 07-10-2026
    (it is in backup/dedalus_functions_before_review.py).

Amplitude:
    newton_step_dedalus builds its sources from the 2nd-order terms of equations_functions, which
    carry Am * Y00
Input:
    The model dict m of a loader (x, c1, Vg, U, As); for newton_step_dedalus also the solver_grid_variables
    v and the dimensionless terms of the Dedalus mode.
Output:
    Only returned values (omega2, eigenfunctions, delta omega2, the text table of compare_mode_dicts);
    run_model writes that table to cross_check_dedalus.txt. Nothing is written to disk here.

How to run:
    Not run directly: imported. run_model.py uses it in STEP 3 when config.DEDALUS_CHECK = True

Depends on:
    numpy (and numpy.polynomial.Chebyshev), scipy.interpolate (PchipInterpolator, CubicSpline),
    types (SimpleNamespace), dedalus v3, config (X_MIN_NODE), delta_eigenfunctions (sum_nonlinear).

Used by:
    run_model.py (STEP 3: find_modes_dedalus, compare_mode_dicts), check_newton_dedalus.py
    (solve_mode_dedalus, newton_step_dedalus), test_dedalus.py; diag_dedalus.py and diag2_dedalus.py
    (old diagnostics of 16-09-2026: candidates for backup/).

Last check: 08-11-2026
"""
import numpy as np                                       # arrays and maths
from numpy.polynomial import Chebyshev                   # sums of Chebyshev polynomials (the test of auto_splits)
from types import SimpleNamespace                        # a "box with labels" read with a dot (see as_bvp_solution)
from scipy.interpolate import PchipInterpolator, CubicSpline   # model coefficients and sources; eigenfunction splines
import dedalus.public as d3                              # the spectral solver
from config import X_MIN_NODE                            # nodes below this x are not counted (the same as solve_bvp)
from delta_eigenfunctions import sum_nonlinear           # the SAME list of NL terms as newton_step_all


# The four coefficients of the Unno equations (18.14-18.17)
UNNO_COEFFICIENTS = ("c1", "Vg", "U", "As")


# ============================================================
# Automatic domains
# ============================================================

def chebyshev_represents(m, coefficient, domain_start, domain_end, n_points, tolerance):
    """
    True if a sum of n_points Chebyshev polynomials reproduces the model coefficient m[coefficient]
    on [domain_start, domain_end], to tolerance x its largest value there.
    The error is measured at the MODEL nodes inside the domain, not only at the Chebyshev points: a
    narrow spike can fall BETWEEN the Chebyshev points and look "fine"
    """
    x_model = m["x"]
    values = m[coefficient]
    inside = (x_model >= domain_start) & (x_model <= domain_end)                  # the model nodes of this domain
    smooth_coefficient = PchipInterpolator(x_model, values)                        # the coefficient as a function of x
    chebyshev_series = Chebyshev.interpolate(smooth_coefficient, n_points - 1, domain=[domain_start, domain_end])
    worst_error = np.max(np.abs(chebyshev_series(x_model[inside]) - values[inside]))
    return worst_error <= tolerance * np.max(np.abs(values[inside]))


def split_until_resolved(m, domain_start, domain_end, n_points, tolerance, min_width):
    """
    Cut [domain_start, domain_end] in halves, again and again, until every piece represents the four
    Unno coefficients (chebyshev_represents) or is narrower than 2 min_width 
    """
    resolved = all(chebyshev_represents(m, coefficient, domain_start, domain_end, n_points, tolerance)
                   for coefficient in UNNO_COEFFICIENTS)
    too_small_to_split = (domain_end - domain_start) < 2 * min_width
    if resolved or too_small_to_split:
        return [(domain_start, domain_end)]                                      
    middle = 0.5 * (domain_start + domain_end)
    left_pieces = split_until_resolved(m, domain_start, middle, n_points, tolerance, min_width)
    right_pieces = split_until_resolved(m, middle, domain_end, n_points, tolerance, min_width)
    return left_pieces + right_pieces                                             


def auto_splits(m, n_points=64, tolerance=1e-4, min_width=1e-3, x_surface=0.99):
    """
    Choose where to cut the star into Dedalus domains, AUTOMATICALLY and for any kind of star

    Parameters
    ----------
    m : dict
        The model (load_model: uses x, c1, Vg, U, As).
    n_points : int, optional
        Chebyshev points of the test in each domain. Default 64.
    tolerance : float, optional
        Largest error allowed, relative to the largest value of the coefficient in the domain. Default 1e-4.
    min_width : float, optional
        Domains are never cut below 2 min_width. Default 1e-3.
    x_surface : float, optional
        The fixed cut of the surface domain. Default 0.99.

    Returns
    -------
    list of float
        The interior cuts, ascending (ready for build_evp).
    """
    x_start = float(m["x"][0])                                                    
    x_end = float(m["x"][-1])                                                     
    pieces = (split_until_resolved(m, x_start, x_surface, n_points, tolerance, min_width)     
              + split_until_resolved(m, x_surface, x_end, n_points, tolerance, min_width))    
    splits = []
    for piece_start, piece_end in pieces[1:]:                                    
        splits.append(piece_start)
    return splits


# ============================================================
# Building blocks shared by build_evp and newton_step_dedalus
# ============================================================

def sizes_per_domain(size, splits):
    """
    The Chebyshev points of each domain: one integer -> the same in every domain; a tuple -> one value per
    domain (it must have len(splits) + 1 values). Shared by build_evp and newton_step_dedalus.
    """
    if isinstance(size, int):
        return (size,) * (len(splits) + 1)               
    sizes = tuple(size)
    if len(sizes) != len(splits) + 1:
        raise ValueError(f"size must have {len(splits) + 1} entries (domains), it has {len(sizes)}")
    return sizes


def model_coefficient_on(m, coefficient, x_points):
    """The model coefficient m[coefficient] (c1, Vg, U or As) at the points x_points (PCHIP, as build_bvp)."""
    return PchipInterpolator(m["x"], m[coefficient])(x_points)


def grid_field(distributor, basis, values, name):
    """A Dedalus field on `basis` filled with `values` at its grid points: a coefficient that depends on x."""
    field = distributor.Field(name=name, bases=basis)
    field["g"] = values                                  
    return field


def make_lift(basis):
    """
    The tau-method "lift" of one domain: lift(tau) multiplies the extra unknown tau by the last
    Chebyshev polynomial (of the derivative basis: the "-1" = the last one), so that the equations and
    the boundary conditions can hold together. The last polynomial is the finest, least important
    detail of the sum: putting the "help" there leaves the shape of the solution intact 
    """
    def lift(tau):
        return d3.Lift(tau, basis.derivative_basis(1), -1)
    return lift

def add_model_domains(m, domain_bounds, sizes, coordinate, distributor, namespace):
    """
    Build the Dedalus domains and put in the namespace, for each one, the model coefficients of the
    Unno equations on its grid and its lift. 
    Domain number k gets the tag "_dk" (e.g. c1_d0, Vgx2_d3, lift_d1).
    Coefficients: xf = x, x2 = x^2, Vgx2 = Vg / x^2, c1, U, As.

    Returns
    -------
    list of dict(tag, basis, x_grid), one per domain, from the centre outwards.
    """
    domains = []
    for domain_number in range(len(sizes)):
        tag = f"_d{domain_number}"
        domain_start = domain_bounds[domain_number]
        domain_end = domain_bounds[domain_number + 1]
        basis = d3.Chebyshev(coordinate, size=sizes[domain_number], bounds=(domain_start, domain_end))
        x_grid = distributor.local_grid(basis)            
        coefficients_on_grid = {
            "xf":   x_grid,
            "x2":   x_grid**2,
            "Vgx2": model_coefficient_on(m, "Vg", x_grid) / x_grid**2,
            "c1":   model_coefficient_on(m, "c1", x_grid),
            "U":    model_coefficient_on(m, "U", x_grid),
            "As":   model_coefficient_on(m, "As", x_grid),
        }
        for name, values in coefficients_on_grid.items():
            namespace[name + tag] = grid_field(distributor, basis, values, name + tag)
        namespace["lift" + tag] = make_lift(basis)
        domains.append(dict(tag=tag, basis=basis, x_grid=x_grid))
    return domains


def add_unknowns(distributor, domains, names, namespace, variables):
    """
    Create, in each domain, one unknown field per name (e.g. y1, z2, z3, y4) and the 4 tau unknowns
    (one per 1st-order equation); put them in the namespace and in the list `variables` of the problem.
    Returns the list, per domain, of the unknown fields (without the taus).
    """
    fields = []
    for domain in domains:
        tag = domain["tag"]
        domain_fields = []
        for name in names:
            field = distributor.Field(name=name + tag, bases=domain["basis"])
            namespace[name + tag] = field
            variables.append(field)
            domain_fields.append(field)
        fields.append(domain_fields)
        for equation_number in (1, 2, 3, 4):
            tau = distributor.Field(name=f"tau{equation_number}{tag}")   # a single number (no basis)
            namespace[f"tau{equation_number}{tag}"] = tau
            variables.append(tau)
    return fields


def add_continuity(problem, domains, splits, names):
    """At each cut between two domains, every unknown in `names` must be continuous (4 conditions per cut)."""
    for split_number, x_split in enumerate(splits):
        tag_left = domains[split_number]["tag"]
        tag_right = domains[split_number + 1]["tag"]
        for name in names:
            problem.add_equation(f"{name}{tag_left}(x={x_split}) - {name}{tag_right}(x={x_split}) = 0")


# ============================================================
# The eigenvalue problem and its modes
# ============================================================

def build_evp(m, l=0, size=64, splits=None):
    """
    Build the eigenvalue problem (EVP) of the adiabatic Unno equations (18.14-18.17), l = 0, for Dedalus.

    The unknowns, in each domain: y1, z2 = x^2 y2, z3 = x^2 y3, y4 (z2, z3: the regularized variables,
    smooth at the centre where y2, y3 ~ 1/x^2). The eigenvalue: omega2. With y2 = z2/x^2, y3 = z3/x^2
    and the derivative of a quotient, e.g. 18.16 x dy3/dx = (1 - U) y3 + y4 becomes
        x dz3/dx = (3 - U) z3 + x^2 y4          (the "+3" = the 1 of 18.16 + the 2 of d(1/x^2)/dx)
    and in the same way 18.15 gets (A* - U + 3). omega2 appears only once, linearly (c1 omega2 y1 in
    the z2 equation): what an EVP needs.
    Boundary conditions (those of build_bvp, multiplied by x^2 where y2, y3 appear):
        centre   y1 = 0 (18.29, l = 0: the SHARED central BC, see the module docstring), y4 = 0 (18.30)
        surface  z3 + x^2 y4 = 0 (18.46), x^2 y1 - z2 + z3 = 0 (18.49)
        each cut y1, z2, z3, y4 continuous
    Count: 4 taus per domain = 2 + 2 + 4 per cut conditions. No normalization (an EVP gives the
    eigenfunction up to a constant): get_eigenfunction normalizes.
    KEEP IN SYNC with solver_bvp_functions.build_bvp (same equations and BCs).

    Parameters
    ----------
    m : dict
        The model (load_model).
    l : int, optional
        Degree: only 0 (the l > 0 branch was never validated; removed on 07-10-2026, see backup/).
    size : int or tuple of int, optional
        Chebyshev points: one integer (the same in every domain) or one per domain. Default 64.
    splits : list of float, "auto" or None, optional
        The interior cuts; "auto" = auto_splits(m); None = one single domain. Default None.

    Returns
    -------
    (solver, x_grid, fields): the Dedalus solver (not solved yet), the grid of all the domains
    (ascending), and the list, per domain, of [y1, z2, z3, y4] (for get_eigenfunction).
    """
    if l != 0:
        raise NotImplementedError("build_evp: only l = 0 (radial modes) is implemented and validated")
    if splits == "auto":
        splits = auto_splits(m)                            
    if splits is None:
        splits = []
    sizes = sizes_per_domain(size, splits)
    x_centre = float(m["x"][0])                            
    x_last_node = float(m["x"][-1])                       
    domain_bounds = [x_centre] + [float(x_split) for x_split in splits] + [x_last_node]

    # --- Dedalus objects: the coordinate x, the "distributor" that creates fields, and the eigenvalue ---
    coordinate = d3.Coordinate("x")
    distributor = d3.Distributor(coordinate, dtype=np.complex128)   
    omega2 = distributor.Field(name="omega2")                       

    def dx(field):
        """The derivative d/dx (spectral: exact for the Chebyshev sum)."""
        return d3.Differentiate(field, coordinate)

    namespace = dict(omega2=omega2, dx=dx)                 
    variables = []                                        
    domains = add_model_domains(m, domain_bounds, sizes, coordinate, distributor, namespace)
    fields = add_unknowns(distributor, domains, ("y1", "z2", "z3", "y4"), namespace, variables)
    problem = d3.EVP(variables, eigenvalue=omega2, namespace=namespace)

    # --- the 4 equations in each domain (Unno 18.14-18.17 in y1, z2, z3, y4; all terms on the left) ---
    for domain in domains:
        t = domain["tag"]
        problem.add_equation(f"xf{t}*dx(y1{t}) - (Vgx2{t}*x2{t} - 3)*y1{t} + Vgx2{t}*z2{t} - Vgx2{t}*z3{t}"
                             f" + lift{t}(tau1{t}) = 0")                                              # 18.14
        problem.add_equation(f"xf{t}*dx(z2{t}) - x2{t}*(c1{t}*omega2 - As{t})*y1{t} - (As{t} - U{t} + 3)*z2{t}"
                             f" + As{t}*z3{t} + lift{t}(tau2{t}) = 0")                                # 18.15
        problem.add_equation(f"xf{t}*dx(z3{t}) - (3 - U{t})*z3{t} - x2{t}*y4{t} + lift{t}(tau3{t}) = 0")   # 18.16
        problem.add_equation(f"xf{t}*dx(y4{t}) - U{t}*As{t}*y1{t} - U{t}*Vgx2{t}*z2{t} + U{t}*Vgx2{t}*z3{t}"
                             f" + U{t}*y4{t} + lift{t}(tau4{t}) = 0")                                 # 18.17

    # --- boundary conditions: centre, continuity at each cut, surface ---
    first = domains[0]["tag"]
    last = domains[-1]["tag"]
    problem.add_equation(f"y1{first}(x={x_centre}) = 0")                  # 18.29, l = 0 
    problem.add_equation(f"y4{first}(x={x_centre}) = 0")                  # 18.30, l = 0
    add_continuity(problem, domains, splits, ("y1", "z2", "z3", "y4"))
    problem.add_equation(f"z3{last}(x={x_last_node}) + {x_last_node**2}*y4{last}(x={x_last_node}) = 0")   # 18.46 x x^2
    problem.add_equation(f"{x_last_node**2}*y1{last}(x={x_last_node}) - z2{last}(x={x_last_node})"
                         f" + z3{last}(x={x_last_node}) = 0")                                             # 18.49 x x^2

    solver = problem.build_solver()
    x_grid = np.concatenate([domain["x_grid"] for domain in domains])     # all the domains, ascending
    return solver, x_grid, fields


def get_eigenfunction(solver, fields, x_grid, omega2_target):
    """
    The eigenfunction of the eigenvalue closest to omega2_target, in Unno's variables y1..y4, from a
    solver that has already been solved (solve_sparse or solve_dense).

    Steps: (1) the eigenvalue closest to omega2_target; (2) load its eigenvector into the fields;
    (3) join the domains, from the centre outwards; (4) undo the regularization, y2 = z2/x^2,
    y3 = z3/x^2; (5) normalize with y1 = 1 at the last grid point (as solve_bvp; see Conventions in
    the module docstring: Dedalus' last point is ~2e-7 below the surface); (6) check that it is real.
    Step (5) also removes the arbitrary complex PHASE of the eigenvector: Dedalus works with complex
    numbers, and an eigenvector is defined up to any complex constant (e.g. (3 + 2i) v); dividing by
    the complex number y1(last point) fixes the size AND "unrotates" it. So the imaginary part is
    checked AFTER normalizing: if some is left, the mode is not a true adiabatic (real) mode.
    If omega2_target is far from every true mode, the closest eigenvalue is returned anyway (maybe
    another mode or a spurious one): find_modes_dedalus certifies its candidates for that reason.

    Parameters
    ----------
    solver : Dedalus solver
        From build_evp, already solved.
    fields : list
        Per domain, [y1, z2, z3, y4] (from build_evp).
    x_grid : np.ndarray
        The grid of all the domains (from build_evp).
    omega2_target : float
        The omega2 wanted (REQUIRED). Always one that Dedalus itself found (find_modes_dedalus).

    Returns
    -------
    (omega2, Y): the exact eigenvalue (float) and the eigenfunction, a real array (4, N): rows y1..y4.
    """
    closest = int(np.nanargmin(np.abs(solver.eigenvalues - omega2_target)))   
    solver.set_state(closest, solver.subproblems[0].subsystems[0])           

    rows = []                                              
    for variable_number in range(4):
        pieces = []
        for domain_fields in fields:
            pieces.append(domain_fields[variable_number]["g"])   
        rows.append(np.concatenate(pieces))
    y1, z2, z3, y4 = rows
    Y = np.vstack([y1, z2 / x_grid**2, z3 / x_grid**2, y4])   # back to Unno's variables
    Y = Y / Y[0, -1]                                       # y1 = 1 at the last grid point 
    if np.max(np.abs(Y.imag)) > 1e-6 * np.max(np.abs(Y.real)):
        raise ValueError("eigenfunction with a non-negligible imaginary part (not a real adiabatic mode)")
    return float(solver.eigenvalues[closest].real), Y.real


def count_nodes_y1(x_grid, y1, x_min_node=X_MIN_NODE):
    """
    Number of nodes of y1 (sign changes between neighbouring points) for x > x_min_node: 0 -> F,
    1 -> 1H, 2 -> 2H...
    """
    beyond_central_layer = x_grid > x_min_node                                  
    sign_change = y1[:-1] * y1[1:] < 0                                         
    return int(np.sum(sign_change & beyond_central_layer[:-1]))
    # Python note: y1[:-1] is "every value but the last", y1[1:] "every value but the first": multiplied,
    #   each value meets its right neighbour (y1[0]*y1[1], y1[1]*y1[2], ...)


def real_positive_eigenvalues(eigenvalues, imag_tol, omega2_max=np.inf):
    """
    Keep only the eigenvalues that can be oscillation modes
    """
    finite = eigenvalues[np.isfinite(eigenvalues)]
    keep = ((finite.real > 0)
            & (np.abs(finite.imag) <= imag_tol * np.abs(finite.real))
            & (finite.real < omega2_max))
    return np.sort(finite[keep].real)


def find_modes_dedalus(m, l, max_harmonic, omega2_hint, sizes=(320, 384), splits=None,
                       rtol=1e-4, x_min_node=X_MIN_NODE, n_targets=12):
    """
    BLIND search of the modes with Dedalus, independent of solve_bvp: it shares with find_modes only
    the inputs of config (model, l, max_harmonic, omega2_hint), never its results.

    Parameters
    ----------
    m : dict
        The model (load_model).
    l : int
        Degree (only 0: see build_evp).
    max_harmonic : int
        Modes up to this number of nodes (0 = only F).
    omega2_hint : float
        Rough omega2 of the F mode (config.OMEGA2_HINT).
    sizes : tuple, optional
        (low, high) resolutions for build_evp: two integers (the same points in every domain) or two
        tuples (one value per domain, with splits given by hand). Default (320, 384), for one single
        domain (smooth stars, test_dedalus.py); run_model uses splits="auto", sizes=(64, 96).
    splits : list of float, "auto" or None, optional
        The domains (see build_evp). Default None (one domain). With "auto" the cuts are computed once
        per build_evp call, and they are the same for both resolutions (they do not depend on size).
    rtol : float, optional
        Largest drift accepted. Default 1e-4 (run_model uses 5e-3 for real models).
    x_min_node : float, optional
        Nodes below this x are not counted (count_nodes_y1). Default config.X_MIN_NODE, as solve_bvp.
    n_targets : int, optional
        Number of targets of the sweep. Default 12.

    Returns
    -------
    dict {mode: dict(omega2, nodes_count, drift)}, e.g. {"F": {...}, "1H": {...}}; the drift is shown
    as a column by compare_mode_dicts.
    """
    solver_low, _, _ = build_evp(m, l, sizes[0], splits)
    solver_high, x_grid_high, fields_high = build_evp(m, l, sizes[1], splits)

    # --- 1) SWEEP at the low resolution: every real positive eigenvalue near each target ---
    candidates = []
    for target in np.geomspace(0.3 * omega2_hint, 8.0 * omega2_hint, n_targets):
        solver_low.solve_sparse(solver_low.subproblems[0], N=4, target=float(target))     
        found = real_positive_eigenvalues(solver_low.eigenvalues, imag_tol=1e-8)
        candidates.extend(found)
    candidates.sort()

    distinct_candidates = []                               
    for candidate in candidates:
        if not distinct_candidates or abs(candidate / distinct_candidates[-1] - 1) > 1e-6:
            distinct_candidates.append(candidate)

    results = {}
    for candidate in distinct_candidates:                  
        solver_high.solve_sparse(solver_high.subproblems[0], N=1, target=float(candidate))
        omega2_high = solver_high.eigenvalues[np.nanargmin(np.abs(solver_high.eigenvalues - candidate))]
        drift = abs(omega2_high.real / candidate - 1)     
        is_real = abs(omega2_high.imag) <= 1e-8 * abs(omega2_high.real)
        if not is_real or drift > rtol:
            continue                                       
        _, Y = get_eigenfunction(solver_high, fields_high, x_grid_high, omega2_high.real)
        n_nodes = count_nodes_y1(x_grid_high, Y[0], x_min_node)
        if n_nodes > max_harmonic:
            continue                                      
        mode = "F" if n_nodes == 0 else f"{n_nodes}H"
        if mode not in results:                            #
            results[mode] = dict(omega2=float(omega2_high.real), nodes_count=n_nodes, drift=float(drift))
    return results


# ============================================================
# Bridge to the 2nd-order chain of the pipeline
# ============================================================

def as_bvp_solution(x_grid, Y, omega2):
    """
    Dress a Dedalus eigenfunction as a solution of solve_bvp, so that it goes through the 2nd-order
    chain of the pipeline 
    """
    return SimpleNamespace(x=x_grid, y=Y, p=np.array([omega2]), sol=CubicSpline(x_grid, Y, axis=1))


def solve_mode_dedalus(m, l, omega2_target, size, splits=None):
    """
    Solve ONE mode with Dedalus 
    Returns
    -------
    (omega2, solution): the exact eigenvalue and the dressed eigenfunction.
    """
    solver, x_grid, fields = build_evp(m, l, size, splits)
    solver.solve_sparse(solver.subproblems[0], N=1, target=float(omega2_target))   
    omega2, Y = get_eigenfunction(solver, fields, x_grid, omega2_target)
    return omega2, as_bvp_solution(x_grid, Y, omega2)


# ============================================================
# Reports and smooth stars
# ============================================================

def compare_mode_dicts(results_bvp, results_dedalus):
    """
    The table of the cross-check (cross_check_dedalus.txt): one row per mode, omega2 of each method,
    their relative difference, and Dedalus' drift (its convergence certificate).
    The modes are paired by LABEL (the number of nodes each method counted in ITS OWN eigenfunction),
    never by closeness in omega2: if a method confused two modes, pairing by closeness would hide it
    (every number would find a partner); pairing by label shows it (a big difference or a "—").
    "—" = that method did not find the mode. The modes found only by Dedalus are listed at the end.
    """
    lines = [f"  {'mode':>4s} {'omega2 bvp':>14s} {'omega2 dedalus':>14s} {'rel diff':>10s} {'drift':>10s}"]
    modes = list(results_bvp)                              
    for mode in results_dedalus:
        if mode not in modes:
            modes.append(mode)                            
    for mode in modes:
        omega2_bvp = results_bvp.get(mode, {}).get("omega2")          
        dedalus_mode = results_dedalus.get(mode, {})
        omega2_dedalus = dedalus_mode.get("omega2")                   
        text_bvp = f"{omega2_bvp:14.6f}" if omega2_bvp is not None else f"{'—':>14s}"
        text_dedalus = f"{omega2_dedalus:14.6f}" if omega2_dedalus is not None else f"{'—':>14s}"
        both_found = omega2_bvp is not None and omega2_dedalus is not None
        text_difference = f"{abs(omega2_dedalus / omega2_bvp - 1):10.2e}" if both_found else f"{'—':>10s}"
        text_drift = f"{dedalus_mode['drift']:10.2e}" if "drift" in dedalus_mode else f"{'—':>10s}"
        lines.append(f"  {mode:>4s} {text_bvp} {text_dedalus} {text_difference} {text_drift}")
    return "\n".join(lines)
   
