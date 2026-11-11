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

Author:  Miriam (written with Claude)
Created: 16-09-2026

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

ATTENTION - SHARED CENTRAL BC (24-09-2026):
    build_evp uses the same central condition as solve_bvp for l = 0, y1(x0) = 0 (Unno 18.29
    with l = 0). So the cross-check CANNOT detect the artificial central boundary layer described
    in the To do of solver_bvp_functions: both methods share it. If that condition is ever fixed in
    solve_bvp, fix it HERE too (build_evp and newton_step_dedalus): in these variables the regular
    condition is 3 y1 + (Vg/x^2) (z2 - z3) = 0 at x0 (18.14 at x -> 0, where Vg -> 0).

Amplitude:
    newton_step_dedalus builds its sources from the 2nd-order terms of equations_functions, which
    carry Am * Y00: it inherits the ATTENTION note on Y00 and Am of that module.

Input:
    The model dict m of a loader (x, c1, Vg, U, As); for newton_step_dedalus also the solver_grid_variables
    v and the dimensionless terms of the Dedalus mode. Nothing is read from disk here.
Output:
    Only returned values (omega2, eigenfunctions, delta omega2, the text table of compare_mode_dicts);
    run_model writes that table to cross_check_dedalus.txt. Nothing is written to disk here.

Installation (pip, Mac):
    brew install fftw open-mpi gcc; export FFTW_PATH / MPI_PATH, CC=mpicc, OMPI_CC=gcc-14;
    pip install cython mpi4py; pip install --no-cache-dir dedalus.
    Performance: export OMP_NUM_THREADS=1 in ~/.zshrc.

How to run:
    Not run directly: imported. run_model.py uses it in STEP 3 when config.DEDALUS_CHECK = True
    (find_modes_dedalus with splits="auto", sizes=(64, 96), rtol=5e-3; then compare_mode_dicts).
    check_newton_dedalus.py compares newton_step_dedalus with newton_step_all; test_dedalus.py checks
    the homogeneous star.

Depends on:
    numpy (and numpy.polynomial.Chebyshev), scipy.interpolate (PchipInterpolator, CubicSpline),
    types (SimpleNamespace), dedalus v3, config (X_MIN_NODE), delta_eigenfunctions (sum_nonlinear).

Used by:
    run_model.py (STEP 3: find_modes_dedalus, compare_mode_dicts), check_newton_dedalus.py
    (solve_mode_dedalus, newton_step_dedalus), test_dedalus.py; diag_dedalus.py and diag2_dedalus.py
    (old diagnostics of 16-09-2026: candidates for backup/).

History:
    2026-09-16  created and validated (test_dedalus.py, homogeneous star).
    2026-09-16  (2) multi-domain, after diagnosing with the real CESAM that the photosphere and the
                A* spike at the edge of the core dominated the error; with splits [0.070, 0.078, 0.99]
                and sizes (96, 128, 352, 160), F/1H agree with solve_bvp to ~1e-5 and 2H-4H to ~1e-3.
    2026-09-17  (3) the bridge to the 2nd-order chain of the pipeline and newton_step_dedalus (Newton
                step as a multi-domain LBVP: delta_omega2 and delta_y independent of solve_bvp).
    2026-09-24  reviewed: comments in English; the class DedalusSol replaced by a SimpleNamespace + one
                CubicSpline (checked bit by bit); the equations checked by plugging solve_bvp modes
                (F, 1H, 2H), transformed to z, into them: residuals 1e-12 - 1e-10.
    2026-10-07  reviewed function by function with the user:
                - auto_splits: automatic domains for ANY star (recursive bisection on the four Unno
                  coefficients; the error is measured at the model nodes, not only at the Chebyshev
                  points, which can miss a narrow spike), the surface cut kept; sizes: one integer = the
                  same points in every domain (sizes_per_domain). run_model uses splits="auto".
                - newton_step_dedalus: the Gamma1' terms were MISSING in N_E (now sum_nonlinear of
                  delta_eigenfunctions: the same list of NL terms as newton_step_all); S4 = 4 pi N_E /
                  (Gamma1 p0 g0) as newton_step_all; window REQUIRED; splits="auto" crashed
                  (list("auto")): the cuts are now computed once for the base mode and the LBVP.
                - the domains, coefficients, unknowns and continuity built once (add_model_domains,
                  add_unknowns, add_continuity) for build_evp and newton_step_dedalus; the double lambda
                  of the lift replaced by make_lift; names <variable>_d<k>; equations in the order
                  18.14-18.17; only l = 0.
                - count_nodes_y1 from config.X_MIN_NODE (1e-3), as solve_bvp (was a fixed 0.05);
                  get_eigenfunction and find_modes_dedalus use nanargmin.
                - renamed: dedalus_solution -> as_bvp_solution, dedalus_sol -> solve_mode_dedalus;
                  clean_eigenvalues -> real_positive_eigenvalues (shared with find_modes_dedalus).
    2026-11-08  review of physics and code (with Claude), NO change in the code: the four equations in z
                (18.14-18.17 with l = 0), the BCs (18.29, 18.30, 18.46, 18.49 times x^2), the tau count, the
                Newton sources (F1 = x S1, F2 = x^3 S2, F4 = x S4) and the (b) term -x^2 c1 y0_1 delta omega2
                re-derived by hand: all correct. omega2_hint ~ 3 pi / (G mean_rho_sun Q^2) = 12.3 for
                Q = 0.033 d, checked. Header: Author, Created, Input, Output, How to run added; the
                validation still pending moved from the History to the To do.

Last check: 08-11-2026

To do:
    - Validate on the CESAM model (run_model + check_newton_dedalus) that the automatic domains and the
      node threshold X_MIN_NODE give the same modes and labels as the hand domains [0.070, 0.078, 0.99]
      (pending since 07-10-2026).
    - auto_splits in convective zones: A* ~ 0 there with noise, and the error is measured relative to
      the largest |A*| of the piece, so the cuts may pile up down to min_width. Check how many cuts it
      gives (len(auto_splits(m))) on the test models. chebyshev_represents fails (np.max of an empty
      array) if a piece contains no model node.
    - diag_dedalus.py, diag2_dedalus.py: move to backup/.
"""
import numpy as np                                       # arrays and maths
from numpy.polynomial import Chebyshev                   # sums of Chebyshev polynomials (the test of auto_splits)
from types import SimpleNamespace                        # a "box with labels" read with a dot (see as_bvp_solution)
from scipy.interpolate import PchipInterpolator, CubicSpline   # model coefficients and sources; eigenfunction splines
import dedalus.public as d3                              # the spectral solver
from config import X_MIN_NODE                            # nodes below this x are not counted (the same as solve_bvp)
from delta_eigenfunctions import sum_nonlinear           # the SAME list of NL terms as newton_step_all


# The four coefficients of the Unno equations (18.14-18.17): the ONLY way the star enters the problem.
UNNO_COEFFICIENTS = ("c1", "Vg", "U", "As")


# ============================================================
# Automatic domains
# ============================================================

def chebyshev_represents(m, coefficient, domain_start, domain_end, n_points, tolerance):
    """
    True if a sum of n_points Chebyshev polynomials reproduces the model coefficient m[coefficient]
    on [domain_start, domain_end], to tolerance x its largest value there.
    The error is measured at the MODEL nodes inside the domain, not only at the Chebyshev points: a
    narrow spike can fall BETWEEN the Chebyshev points and look "fine" (found with a toy star on
    07-10-2026: a spike of width 5e-4 went unnoticed); the model nodes do see it.
    """
    x_model = m["x"]
    values = m[coefficient]
    inside = (x_model >= domain_start) & (x_model <= domain_end)                  # the model nodes of this domain
    smooth_coefficient = PchipInterpolator(x_model, values)                        # the coefficient as a function of x
    chebyshev_series = Chebyshev.interpolate(smooth_coefficient, n_points - 1, domain=[domain_start, domain_end])
    worst_error = np.max(np.abs(chebyshev_series(x_model[inside]) - values[inside]))
    return worst_error <= tolerance * np.max(np.abs(values[inside]))
    # Python note: Chebyshev.interpolate(f, degree, domain) builds the sum of Chebyshev polynomials that
    #   passes through f at degree + 1 Chebyshev points of the domain; calling it, series(x), evaluates the sum


def split_until_resolved(m, domain_start, domain_end, n_points, tolerance, min_width):
    """
    Cut [domain_start, domain_end] in halves, again and again, until every piece represents the four
    Unno coefficients (chebyshev_represents) or is narrower than 2 min_width (a jagged, noisy feature
    is never "perfect": min_width stops the cutting there).
    Returns the list of pieces [(start, end), ...], ascending.
    It calls ITSELF on each half (recursion): every call either accepts its piece or passes its two
    halves to two new calls, so the cuts pile up where the coefficients change fast and stay wide
    where everything is smooth.
    """
    resolved = all(chebyshev_represents(m, coefficient, domain_start, domain_end, n_points, tolerance)
                   for coefficient in UNNO_COEFFICIENTS)
    too_small_to_split = (domain_end - domain_start) < 2 * min_width
    if resolved or too_small_to_split:
        return [(domain_start, domain_end)]                                       # this piece is fine as it is
    middle = 0.5 * (domain_start + domain_end)
    left_pieces = split_until_resolved(m, domain_start, middle, n_points, tolerance, min_width)
    right_pieces = split_until_resolved(m, middle, domain_end, n_points, tolerance, min_width)
    return left_pieces + right_pieces                                             # list + list = one list, in order


def auto_splits(m, n_points=64, tolerance=1e-4, min_width=1e-3, x_surface=0.99):
    """
    Choose where to cut the star into Dedalus domains, AUTOMATICALLY and for any kind of star.

    Instead of looking for the features of the star (the A* spike at the edge of a convective core, an
    ionization zone in Vg, a density jump in U...), each domain is asked one question: can a sum of
    n_points Chebyshev polynomials reproduce the four coefficients of the Unno equations (c1, Vg, U,
    A*) here, to `tolerance`? If not, it is cut in halves, and so on (split_until_resolved). The
    surface cut x_surface is always kept: the photosphere needs its own domain for the EIGENFUNCTIONS
    to converge (16-09-2026), even where the coefficients look smooth.
    Toy tests (07-10-2026): an A* spike -> cuts piled up around it; a jump of U -> cuts piled up around
    the jump; a smooth star -> only [0.99].
    The cuts do not depend on the resolution of the solve (n_points here is only the test), so the two
    resolutions of find_modes_dedalus use the SAME domains. If a domain is still too coarse for a mode,
    the drift certificate of find_modes_dedalus discards it and compare_mode_dicts shows it.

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
    x_start = float(m["x"][0])                                                    # the centre (first node of the model)
    x_end = float(m["x"][-1])                                                     # the surface (last node of the model)
    pieces = (split_until_resolved(m, x_start, x_surface, n_points, tolerance, min_width)      # the interior
              + split_until_resolved(m, x_surface, x_end, n_points, tolerance, min_width))     # the surface layers
    splits = []
    for piece_start, piece_end in pieces[1:]:                                     # every piece except the first starts at a cut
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
        return (size,) * (len(splits) + 1)                 # e.g. 64 and 3 cuts -> (64, 64, 64, 64)
    sizes = tuple(size)
    if len(sizes) != len(splits) + 1:
        raise ValueError(f"size must have {len(splits) + 1} entries (domains), it has {len(sizes)}")
    return sizes
    # Python note: (64,) * 3 repeats a tuple: (64, 64, 64)


def model_coefficient_on(m, coefficient, x_points):
    """The model coefficient m[coefficient] (c1, Vg, U or As) at the points x_points (PCHIP, as build_bvp)."""
    return PchipInterpolator(m["x"], m[coefficient])(x_points)


def grid_field(distributor, basis, values, name):
    """A Dedalus field on `basis` filled with `values` at its grid points: a coefficient that depends on x."""
    field = distributor.Field(name=name, bases=basis)
    field["g"] = values                                    # "g" = the values on the grid ("c" would be the Chebyshev coefficients)
    return field


def make_lift(basis):
    """
    The tau-method "lift" of one domain: lift(tau) multiplies the extra unknown tau by the last
    Chebyshev polynomial (of the derivative basis: the "-1" = the last one), so that the equations and
    the boundary conditions can hold together. The last polynomial is the finest, least important
    detail of the sum: putting the "help" there leaves the shape of the solution intact (with the
    first one, a constant, the error would pile up everywhere: tested on 07-10-2026).
    """
    def lift(tau):
        return d3.Lift(tau, basis.derivative_basis(1), -1)
    return lift
    # Python note: a function created inside a LOOP remembers the NAME of the loop variable, not its value
    #   at that moment: lambda tau: d3.Lift(tau, basis...) written in the loop would use the LAST basis in
    #   every domain. A function that makes functions (make_lift) gives each domain its own basis.


def add_model_domains(m, domain_bounds, sizes, coordinate, distributor, namespace):
    """
    Build the Dedalus domains and put in the namespace, for each one, the model coefficients of the
    Unno equations on its grid and its lift. Shared by build_evp and newton_step_dedalus.
    Domain number k gets the tag "_dk" (e.g. c1_d0, Vgx2_d3, lift_d1).
    Coefficients: xf = x, x2 = x^2, Vgx2 = Vg / x^2 (finite at the centre: Vg ~ x^2 there), c1, U, As.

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
        x_grid = distributor.local_grid(basis)             # Gauss points: they never touch the edges (Vg never hits its surface pole)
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
    # Python note: in the text of an equation, y1_d0(x=0.07) means "y1 of domain 0 evaluated at x = 0.07"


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
        splits = auto_splits(m)                            # automatic cuts (the same for any resolution)
    if splits is None:
        splits = []
    sizes = sizes_per_domain(size, splits)
    x_centre = float(m["x"][0])                            # first node of the model
    x_last_node = float(m["x"][-1])                        # last node of the model (the "surface" of the BCs)
    domain_bounds = [x_centre] + [float(x_split) for x_split in splits] + [x_last_node]

    # --- Dedalus objects: the coordinate x, the "distributor" that creates fields, and the eigenvalue ---
    coordinate = d3.Coordinate("x")
    distributor = d3.Distributor(coordinate, dtype=np.complex128)   # complex numbers: required by the eigenvalue solver
    omega2 = distributor.Field(name="omega2")                       # the eigenvalue (a single number)

    def dx(field):
        """The derivative d/dx (spectral: exact for the Chebyshev sum)."""
        return d3.Differentiate(field, coordinate)

    namespace = dict(omega2=omega2, dx=dx)                 # every name used in the equation texts (see the add_* functions)
    variables = []                                         # every unknown of the problem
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
    problem.add_equation(f"y1{first}(x={x_centre}) = 0")                  # 18.29, l = 0 (ATTENTION: shared central BC)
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
    closest = int(np.nanargmin(np.abs(solver.eigenvalues - omega2_target)))   # position of the closest eigenvalue
    # Python note: np.nanargmin ignores NaN; np.argmin would return the position of a NaN (spurious eigenvalues)
    solver.set_state(closest, solver.subproblems[0].subsystems[0])            # load its eigenvector into the fields

    rows = []                                              # y1, z2, z3, y4, each one joined over the domains
    for variable_number in range(4):
        pieces = []
        for domain_fields in fields:
            pieces.append(domain_fields[variable_number]["g"])   # "g": the values on the grid of that domain
        rows.append(np.concatenate(pieces))
    y1, z2, z3, y4 = rows
    Y = np.vstack([y1, z2 / x_grid**2, z3 / x_grid**2, y4])   # back to Unno's variables
    Y = Y / Y[0, -1]                                       # y1 = 1 at the last grid point (fixes size AND phase)
    if np.max(np.abs(Y.imag)) > 1e-6 * np.max(np.abs(Y.real)):
        raise ValueError("eigenfunction with a non-negligible imaginary part (not a real adiabatic mode)")
    return float(solver.eigenvalues[closest].real), Y.real


def count_nodes_y1(x_grid, y1, x_min_node=X_MIN_NODE):
    """
    Number of nodes of y1 (sign changes between neighbouring points) for x > x_min_node: 0 -> F,
    1 -> 1H, 2 -> 2H...
    Two neighbours with opposite signs have a NEGATIVE product: y1 = +0.3, +0.1, -0.2, -0.5, +0.4 gives
    products +, -, +, - -> 2 nodes.
    x_min_node: the nodes inside the central boundary layer of the BC y1(x0) = 0 are not counted.
    Default config.X_MIN_NODE, the SAME as solve_bvp: both methods label their modes counting from
    the same x, so that compare_mode_dicts pairs them right (before 07-10-2026 it was a fixed 0.05).
    The raw count is reliable BECAUSE the eigenfunction arrives here already certified by the drift of
    find_modes_dedalus: checked with the real CESAM that at converged resolution there are no spurious
    crossings (and at insufficient resolution the candidate does not even pass the drift gate).
    A node falling EXACTLY on a grid point (y1 = 0 there) would not be counted: never seen in practice.
    """
    beyond_central_layer = x_grid > x_min_node                                  # True where nodes count
    sign_change = y1[:-1] * y1[1:] < 0                                          # True between two neighbours of opposite sign
    return int(np.sum(sign_change & beyond_central_layer[:-1]))
    # Python note: y1[:-1] is "every value but the last", y1[1:] "every value but the first": multiplied,
    #   each value meets its right neighbour (y1[0]*y1[1], y1[1]*y1[2], ...)


def real_positive_eigenvalues(eigenvalues, imag_tol, omega2_max=np.inf):
    """
    Keep only the eigenvalues that can be oscillation modes: finite, omega2 > 0 (an oscillation;
    omega2 < 0 would be a dynamical instability), real (an adiabatic mode neither grows nor decays:
    |imaginary part| <= imag_tol x |real part|) and below omega2_max (the giant ones are artefacts of
    the tau method). Returns their real parts, sorted. Used by find_modes_dedalus and solve_spectrum.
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

      1) SWEEP: n_targets targets spread LOGARITHMICALLY from 0.3 to 8 x omega2_hint (the modes are
         further apart at higher omega2); at each one, the 4 closest eigenvalues at the LOW resolution
         (shift-invert); only the real positive ones (real_positive_eigenvalues), without repetitions.
      2) CERTIFICATE: each candidate is solved again at the HIGH resolution; drift = |omega2_high /
         omega2_low - 1|. A true mode hardly moves when the resolution grows; a spurious eigenvalue (an
         artefact of the finite matrix) does: drift > rtol -> discarded. (Like a photo of a fence: the
         moire stripes change with the resolution, the fence does not.)
      3) LABEL: the eigenfunction of the candidate (with ITS OWN omega2) -> number of nodes of y1 ->
         "F", "1H", "2H"... If two candidates get the same label, the lowest omega2 is kept.
    omega2_hint only needs the right order of magnitude (the sweep covers a factor ~27): for delta Scuti
    the F mode has omega2 ~ 3 pi / (Q^2 G mean_rho_sun) ~ 12 for any star (pulsation constant Q ~ 0.033 d).
    A mode outside the sweep is not found: compare_mode_dicts shows "—" for it.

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
        solver_low.solve_sparse(solver_low.subproblems[0], N=4, target=float(target))     # the 4 closest to the target
        found = real_positive_eigenvalues(solver_low.eigenvalues, imag_tol=1e-8)
        candidates.extend(found)
    candidates.sort()
    # Python note: np.geomspace(a, b, n) gives n numbers from a to b, each one the previous TIMES the same
    #   factor (np.linspace adds the same step instead); list.extend(array) adds all its elements to the list

    distinct_candidates = []                               # without repetitions (closer than 1 part in a million = the same)
    for candidate in candidates:
        if not distinct_candidates or abs(candidate / distinct_candidates[-1] - 1) > 1e-6:
            distinct_candidates.append(candidate)

    # --- 2) CERTIFICATE at the high resolution + 3) LABEL by the number of nodes ---
    results = {}
    for candidate in distinct_candidates:                  # ascending: the lowest omega2 of each label comes first
        solver_high.solve_sparse(solver_high.subproblems[0], N=1, target=float(candidate))
        omega2_high = solver_high.eigenvalues[np.nanargmin(np.abs(solver_high.eigenvalues - candidate))]
        drift = abs(omega2_high.real / candidate - 1)      # how much omega2 moved between the two resolutions
        is_real = abs(omega2_high.imag) <= 1e-8 * abs(omega2_high.real)
        if not is_real or drift > rtol:
            continue                                       # not converged (or not real): spurious, discarded
        _, Y = get_eigenfunction(solver_high, fields_high, x_grid_high, omega2_high.real)
        n_nodes = count_nodes_y1(x_grid_high, Y[0], x_min_node)
        if n_nodes > max_harmonic:
            continue                                       # a mode we did not ask for
        mode = "F" if n_nodes == 0 else f"{n_nodes}H"
        if mode not in results:                            # the first one (lowest omega2) of each label
            results[mode] = dict(omega2=float(omega2_high.real), nodes_count=n_nodes, drift=float(drift))
    return results


# ============================================================
# Bridge to the 2nd-order chain of the pipeline
# ============================================================

def as_bvp_solution(x_grid, Y, omega2):
    """
    Dress a Dedalus eigenfunction as a solution of solve_bvp, so that it goes through the 2nd-order
    chain of the pipeline (solver_grid_variables -> build_terms_for_equation -> delta_omega2_all)
    without touching it. The pipeline only uses a solution through this "contract" (always with a dot):
        .x            the grid
        .y            the eigenfunctions y1..y4, shape (4, N)
        .p            [omega2]
        .sol(x, nu)   y1..y4 (nu = 0) or their derivatives (nu = 1, 2) at ANY x
    .sol is ONE cubic spline of the four rows (SciPy CubicSpline, axis=1: each row a variable), which
    can already be called with a derivative order: it IS the function the contract asks for.
    Precision: Dedalus could give the exact derivatives of its Chebyshev sum; the spline approximates
    them from the values on the (dense) Gauss grid: negligible for the pipeline, keep it in mind only
    if amplitudes are compared at a very fine level.
    Checked on 24-09-2026: identical, bit by bit, to the old class DedalusSol (nu = 0, 1, 2).
    Example: v_dedalus = solver_grid_variables(m, as_bvp_solution(x_grid, Y, omega2), omega2, l).
    """
    return SimpleNamespace(x=x_grid, y=Y, p=np.array([omega2]), sol=CubicSpline(x_grid, Y, axis=1))
    # Python note: SimpleNamespace is a "box with labels" read with a dot: box = SimpleNamespace(x=1) ->
    #   box.x == 1. A dict would not do: the pipeline writes sol.x, and a dict is read as d["x"]


def solve_mode_dedalus(m, l, omega2_target, size, splits=None):
    """
    Solve ONE mode with Dedalus (shift-invert around omega2_target) and return it dressed as a
    solve_bvp solution (as_bvp_solution), ready for the 2nd-order chain of the pipeline.
    omega2_target: the omega2 of that mode according to find_modes_dedalus (Dedalus' own value, not the
    solve_bvp one, to keep the two paths independent).

    Returns
    -------
    (omega2, solution): the exact eigenvalue and the dressed eigenfunction.
    """
    solver, x_grid, fields = build_evp(m, l, size, splits)
    solver.solve_sparse(solver.subproblems[0], N=1, target=float(omega2_target))   # the eigenvalue closest to the target
    omega2, Y = get_eigenfunction(solver, fields, x_grid, omega2_target)
    return omega2, as_bvp_solution(x_grid, Y, omega2)


def newton_step_dedalus(m, v, t_C, t_M, t_E, omega2_target, window, l=0, size=128, splits="auto"):
    """
    Newton step (delta omega2, delta y1..y4) solved with Dedalus: the independent version of
    newton_step_all (delta_eigenfunctions). The same problem,
        d(delta y)/dx = A delta y  +  (dA/d omega2) y0 delta omega2  +  S(x)
    with the same sources and the same normalization, solved with Chebyshev domains instead of
    solve_bvp. If both give the same delta omega2, it is not an artefact of either (check_newton_dedalus.py).

    Steps:
      1) the linear mode y0 with the SAME domains and points as the Newton problem (Dedalus' own omega0^2);
      2) the sources S1, S2, S4 with the formulas of newton_step_all (sum_nonlinear: the SAME list of NL
         terms, Gamma1' included in the *_Gamma1p variants), switched off outside the window, and
         interpolated (PCHIP) onto Dedalus' grid;
      3) a LINEAR boundary value problem (LBVP): omega0^2 is fixed, the unknowns are delta y1, delta z2,
         delta z3, delta y4 in each domain and the constant delta omega2.
    In the z variables the equations are multiplied by x (and those of z2, z3 also by x^2), so the
    sources enter as F1 = x S1, F2 = x^3 S2, F4 = x S4. The piece (b): for l = 0 omega2 only appears in
    c1 omega2 y1 (equation of y2), so in z it is -x^2 c1 y0_1 delta omega2 in the z2 equation ("cyo").
    BCs: centre delta y1 = 0 (18.29 linearized: y0_1(x0) = 0 with our central BC) and delta y4 = 0;
    each cut continuous; surface 18.46 and 18.49 (they do not depend on omega2 for l = 0);
    normalization delta y1(last point) = 0. Count: 4 taus per domain + 1 (delta omega2) = 2 + 4 per cut
    + 2 + 1 conditions.
    v, t_C, t_M, t_E must come from the SAME Dedalus eigenfunction (solve_mode_dedalus ->
    solver_grid_variables -> build_terms_for_equation), and omega2_target = its omega2.
    Mandatory consistency test: delta_omega2 ~ delta_omega2_all(v, ..., window)["total"].
    See the ATTENTION note of delta_eigenfunctions: with |e^{i sigma t}| = 1 this is an UPPER BOUND;
    and the sources carry Am * Y00 (equations_functions).

    RESOLUTION WARNING: the delta problem converges MORE SLOWLY than the linear one (the sources are
    quadratic in the eigenfunction: twice the radial structure). For CESAM M15X04N2000, with the hand
    domains [0.070, 0.078, 0.99], the scan of the envelope size was 288: -2.95e-2, 352: -3.58e-2,
    448: -3.49e-2, 640: -3.386e-2 (bvp reference: -3.401e-2). For a new model or new domains, repeat
    such a scan (increase `size` until delta omega2 stops changing) before trusting the number.

    KEEP IN SYNC with solver_bvp_functions (equations, BCs: also in build_evp) and newton_step_all
    (sources S1, S2, S4: shared through sum_nonlinear; normalization delta y1(R) = 0). If the central BC
    of solver_bvp_functions is ever fixed (see its To do), change "dy1 = 0 at the centre" here too.

    Parameters
    ----------
    m : dict
        The model (load_model).
    v : dict
        solver_grid_variables of the Dedalus mode.
    t_C, t_M, t_E : dict
        DIMENSIONLESS terms of Continuity, Momentum and Energy of that mode (missing NL terms count as 0).
    omega2_target : float
        The omega2 of the mode (Dedalus' own).
    window : tuple of float
        (x_low, x_high): the sources are switched off outside it. REQUIRED (no hidden default): pass the
        same window as the projection you compare with.
    l : int, optional
        Degree: only 0.
    size : int or tuple of int, optional
        Chebyshev points (one integer = the same in every domain). Default 128: validate it (see above).
    splits : list of float, "auto" or None, optional
        The domains. Default "auto" (auto_splits), computed ONCE for the base mode and the Newton problem.

    Returns
    -------
    dict(delta_omega2, delta_y (4, N) on x, x, delta_omega2_units="GM/R^3")
    """
    if l != 0:
        raise NotImplementedError("newton_step_dedalus: only l = 0 is implemented and validated")
    if splits == "auto":
        splits = auto_splits(m)                            # ONCE: the base mode and the Newton problem share the domains
    if splits is None:
        splits = []
    splits = list(splits)
    sizes = sizes_per_domain(size, splits)

    # --- 1) the linear mode y0 on the SAME domains and points ---
    base_solver, x_grid, base_fields = build_evp(m, l, sizes, splits)
    base_solver.solve_sparse(base_solver.subproblems[0], N=1, target=float(omega2_target))
    omega2_mode, Y_mode = get_eigenfunction(base_solver, base_fields, x_grid, omega2_target)   # y1(last point) = 1

    # --- 2) the sources: the formulas of newton_step_all, on the grid of v ---
    x_v = v["x"]
    rho0_norm = v["rho0_norm"]
    g0_norm = v["g0_norm"]
    Gamma1_p0 = v["Gamma10"] * v["p0_norm"]                # Gamma1 p0
    nonlinear_M = sum_nonlinear(t_M, "Momentum")
    nonlinear_C = sum_nonlinear(t_C, "Continuity")
    nonlinear_E = sum_nonlinear(t_E, "Energy")             # Gamma1' terms included when present
    in_window = (x_v >= window[0]) & (x_v <= window[1])
    source_1 = np.where(in_window, -(nonlinear_C + nonlinear_E / Gamma1_p0) / (rho0_norm * x_v), 0.0)   # continuity (+ energy)
    source_2 = np.where(in_window, (nonlinear_M - g0_norm * nonlinear_E / Gamma1_p0)
                        / (rho0_norm * g0_norm * x_v), 0.0)                                          # Momentum (+ weight)
    source_4 = np.where(in_window, 4 * np.pi * nonlinear_E / (Gamma1_p0 * g0_norm), 0.0)            # Poisson
    source_1_function = PchipInterpolator(x_v, source_1)  # as functions of x: Dedalus' grid is not v's grid
    source_2_function = PchipInterpolator(x_v, source_2)
    source_4_function = PchipInterpolator(x_v, source_4)

    # --- 3) the LBVP: the operator of build_evp with omega2 fixed, plus the unknown constant delta omega2 ---
    x_centre = float(m["x"][0])
    x_last_node = float(m["x"][-1])
    domain_bounds = [x_centre] + [float(x_split) for x_split in splits] + [x_last_node]
    coordinate = d3.Coordinate("x")
    distributor = d3.Distributor(coordinate, dtype=np.complex128)
    delta_omega2 = distributor.Field(name="delta_omega2")  # the unknown delta omega2: a single number (no basis)

    def dx(field):
        """The derivative d/dx (spectral)."""
        return d3.Differentiate(field, coordinate)

    namespace = dict(dx=dx, delta_omega2=delta_omega2, omega2_mode=omega2_mode)
    variables = [delta_omega2]
    domains = add_model_domains(m, domain_bounds, sizes, coordinate, distributor, namespace)

    start_index = 0                                        # where each domain starts inside Y_mode (domains joined)
    for domain in domains:
        t = domain["tag"]
        basis = domain["basis"]
        x_domain = domain["x_grid"]
        n_domain = x_domain.size
        y1_mode_domain = Y_mode[0][start_index:start_index + n_domain]   # y0_1 on this domain
        c1_domain = model_coefficient_on(m, "c1", x_domain)
        namespace["cyo" + t] = grid_field(distributor, basis, x_domain**2 * c1_domain * y1_mode_domain, "cyo" + t)
        namespace["F1" + t] = grid_field(distributor, basis, x_domain * source_1_function(x_domain), "F1" + t)
        namespace["F2" + t] = grid_field(distributor, basis, x_domain**3 * source_2_function(x_domain), "F2" + t)
        namespace["F4" + t] = grid_field(distributor, basis, x_domain * source_4_function(x_domain), "F4" + t)
        start_index = start_index + n_domain
    fields = add_unknowns(distributor, domains, ("dy1", "dz2", "dz3", "dy4"), namespace, variables)
    problem = d3.LBVP(variables, namespace=namespace)

    for domain in domains:
        t = domain["tag"]
        problem.add_equation(f"xf{t}*dx(dy1{t}) - (Vgx2{t}*x2{t} - 3)*dy1{t} + Vgx2{t}*dz2{t} - Vgx2{t}*dz3{t}"
                             f" + lift{t}(tau1{t}) = F1{t}")                                         # 18.14 + source
        problem.add_equation(f"xf{t}*dx(dz2{t}) - x2{t}*(c1{t}*omega2_mode - As{t})*dy1{t} - (As{t} - U{t} + 3)*dz2{t}"
                             f" + As{t}*dz3{t} - cyo{t}*delta_omega2 + lift{t}(tau2{t}) = F2{t}")   # 18.15 + (b) + source
        problem.add_equation(f"xf{t}*dx(dz3{t}) - (3 - U{t})*dz3{t} - x2{t}*dy4{t} + lift{t}(tau3{t}) = 0")   # 18.16
        problem.add_equation(f"xf{t}*dx(dy4{t}) - U{t}*As{t}*dy1{t} - U{t}*Vgx2{t}*dz2{t} + U{t}*Vgx2{t}*dz3{t}"
                             f" + U{t}*dy4{t} + lift{t}(tau4{t}) = F4{t}")                           # 18.17 + source

    first = domains[0]["tag"]
    last = domains[-1]["tag"]
    problem.add_equation(f"dy1{first}(x={x_centre}) = 0")                 # 18.29 linearized (y0_1(x0) = 0): KEEP IN SYNC
    problem.add_equation(f"dy4{first}(x={x_centre}) = 0")                 # 18.30 linearized
    add_continuity(problem, domains, splits, ("dy1", "dz2", "dz3", "dy4"))
    problem.add_equation(f"dz3{last}(x={x_last_node}) + {x_last_node**2}*dy4{last}(x={x_last_node}) = 0")   # 18.46
    problem.add_equation(f"{x_last_node**2}*dy1{last}(x={x_last_node}) - dz2{last}(x={x_last_node})"
                         f" + dz3{last}(x={x_last_node}) = 0")                                                # 18.49
    problem.add_equation(f"dy1{last}(x={x_last_node}) = 0")              # normalization, as in newton_step_all

    solver = problem.build_solver()
    solver.solve()

    # --- the result: join the domains, back to Unno's y variables, check it is real ---
    rows = []
    for variable_number in range(4):
        pieces = []
        for domain_fields in fields:
            pieces.append(domain_fields[variable_number]["g"])
        rows.append(np.concatenate(pieces))
    delta_Y = np.vstack([rows[0], rows[1] / x_grid**2, rows[2] / x_grid**2, rows[3]])
    if np.max(np.abs(delta_Y.imag)) > 1e-6 * max(np.max(np.abs(delta_Y.real)), 1e-30):
        raise ValueError("delta_y with a non-negligible imaginary part")
    delta_omega2_value = complex(np.asarray(delta_omega2["g"]).ravel()[0])     # the single number inside the field
    return dict(delta_omega2=float(delta_omega2_value.real), delta_y=delta_Y.real, x=x_grid,
                delta_omega2_units="GM/R^3")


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
    modes = list(results_bvp)                              # the modes of solve_bvp, in their order...
    for mode in results_dedalus:
        if mode not in modes:
            modes.append(mode)                             # ... and then those found only by Dedalus
    for mode in modes:
        omega2_bvp = results_bvp.get(mode, {}).get("omega2")          # None if solve_bvp did not find it
        dedalus_mode = results_dedalus.get(mode, {})
        omega2_dedalus = dedalus_mode.get("omega2")                    # None if Dedalus did not find it
        text_bvp = f"{omega2_bvp:14.6f}" if omega2_bvp is not None else f"{'—':>14s}"
        text_dedalus = f"{omega2_dedalus:14.6f}" if omega2_dedalus is not None else f"{'—':>14s}"
        both_found = omega2_bvp is not None and omega2_dedalus is not None
        text_difference = f"{abs(omega2_dedalus / omega2_bvp - 1):10.2e}" if both_found else f"{'—':>10s}"
        text_drift = f"{dedalus_mode['drift']:10.2e}" if "drift" in dedalus_mode else f"{'—':>10s}"
        lines.append(f"  {mode:>4s} {text_bvp} {text_dedalus} {text_difference} {text_drift}")
    return "\n".join(lines)
    # Python note: d.get(key, {}) gives {} if the key is missing, so .get("omega2") can be chained safely


def solve_spectrum(m, l=0, size=192, factor=4 / 3, rtol=1e-4, omega2_max=1e4, splits=None):
    """
    The WHOLE clean spectrum of a SMOOTH (synthetic) star, e.g. the homogeneous star of test_dedalus.py:
    every eigenvalue of the matrix (solve_dense, no target) at two resolutions, size and factor x size;
    an omega2 is kept only if it appears at BOTH (relative difference < rtol): the same certificate as
    the drift of find_modes_dedalus, for the whole spectrum at once.
    For REAL models use find_modes_dedalus: computing every eigenvalue of a big matrix is very expensive.

    Returns
    -------
    (omega2 accepted, ascending; the low-resolution solver; its grid; its fields)
    """
    solver_low, x_grid_low, fields_low = build_evp(m, l, size, splits)
    solver_low.solve_dense(solver_low.subproblems[0])                    # every eigenvalue
    omega2_low = real_positive_eigenvalues(solver_low.eigenvalues, imag_tol=1e-6, omega2_max=omega2_max)

    solver_high, _, _ = build_evp(m, l, int(factor * size), splits)
    solver_high.solve_dense(solver_high.subproblems[0])
    omega2_high = real_positive_eigenvalues(solver_high.eigenvalues, imag_tol=1e-6, omega2_max=omega2_max)

    accepted = []
    for omega2 in omega2_low:                                            # kept only if it is also at the high resolution
        if omega2_high.size > 0 and np.min(np.abs(omega2_high - omega2)) < rtol * omega2:
            accepted.append(omega2)
    return np.array(accepted), solver_low, x_grid_low, fields_low
