"""
delta_eigenfunctions.py

Purpose:
    Nonlinear corrections of a mode: how much its frequency changes (delta omega2) and how much its
    shape changes (delta y1..y4) because of the 2nd-order terms of equations_functions.

    Two independent ways of computing the same thing (they MUST agree: that is the test):
      PROJECTION  an integral formula (first-order perturbation theory). Fast; gives delta omega2.
                  It works because the adiabatic oscillation operator is symmetric (self-adjoint,
                  Chandrasekhar 1964, p. 666): the change of shape cancels when projecting on the mode
                  (toy model: spring_toy.py).
      NEWTON      the full linear boundary value problem for the corrections. Gives delta omega2
                  AND delta y. It can only be solved for ONE delta omega2 (Fredholm alternative),
                  which is the projection: solve_bvp finds it blindly.
    Each one in two versions: only the NL terms of Momentum, and the NL terms of the three equations.
    Which terms enter is decided by the dicts of terms (the variants of config.VARIANTS), not here:
    e.g. the Gamma1' terms EXId, EXIId enter only in the *_Gamma1p variants.

Input:
    In memory: the model dict, the linear mode (solve_bvp solution), the dict of solver_grid_variables
    on the SOLVER grid, the DIMENSIONLESS terms of the three equations, and the analysis window XLIM.

Output:
    No files. Floats (delta omega2), dicts (the four pieces of the projection; Newton: delta_omega2,
    delta_y, success, message) and text tables (detectability). run_model writes them in STEP 8.

How to run:
    Not run by itself: import it.
        from delta_eigenfunctions import delta_omega2_all, newton_step_all, delta_nu_uHz
        pieces = delta_omega2_all(v, terms_C, terms_M, terms_E, window=XLIM)
        newton = newton_step_all(model, sol, v, terms_C, terms_M, terms_E, window=XLIM)
        print(pieces["total"], newton["delta_omega2"])      # they must agree
    run_model.py calls it in STEP 8. Exact tests: unit_tests.py; projection vs Newton per equation:
    check_delta_by_equation.py; against Dedalus: check_newton_dedalus.py.

Main functions:
    NONLINEAR_TERMS, sum_nonlinear   the NL terms of each equation and their node-by-node sum
                                     (missing terms count as 0: excluded_terms and Gamma1' variants)
    delta_omega2_motion   projection, only the NL terms of Momentum (full_inertia=False: floor test)
    delta_omega2_all      projection, the three equations, split into pieces (motion, pressure,
                          gravity, density)
    solve_newton_step     the Newton machinery shared by the two functions below
    newton_step_motion    Newton, source = NL terms of Momentum (in the equation of dy2)
    newton_step_all       Newton, sources of the three equations (in dy1, dy2, dy4)
    delta_nu_uHz          delta omega2 -> change of frequency in microHz
    detectability         |delta nu| against the frequency resolution of each space mission

Normalization:
    delta y1 = 0 at the LAST node of the solver grid (Newton), like y1 = 1 for the mode: not at x = 1
    for CESAM / GYRE (see the To do of solver_bvp_functions). If the modes are renormalized at x = 1,
    solve_newton_step must follow.
Depends on:
    numpy, scipy (solve_bvp, cumulative_trapezoid, PchipInterpolator), config (BVP_TOL),
    solver_bvp_functions (build_bvp).

Used by:
    run_model.py (STEP 8), check_newton_dedalus.py, window_sensitivity_delta.py,
    check_delta_by_equation.py, unit_tests.py (sum_nonlinear, delta_nu_uHz, detectability).

STATUS: TO IMPROVE
Last check: 11-11-2026

"""
import numpy as np                                          
from scipy.integrate import solve_bvp, cumulative_trapezoid 
from scipy.interpolate import PchipInterpolator              
from config import BVP_TOL, BVP_MAXNODES, BVP_TOL            
from solver_bvp_functions import build_bvp                   

# The 2nd-order (NL) terms of each equation, dimensionless (names from equations_functions).
NONLINEAR_TERMS = {
    "Continuity": ("TermCVd", "TermCVId", "TermCVIId"),
    "Momentum":   ("TermMIId", "TermMIIId", "TermMVIId"),
    "Energy":     ("TermEIId", "TermEIVd", "TermEVd", "TermEVIId", "TermEIXd", "TermEXd",
                   "TermEXId", "TermEXIId"),
}
NEWTON_MAXNODES = 100000     
# ----------------------------------------------------------------
def sum_nonlinear(terms, equation):
    """
    Node-by-node sum of the NL terms of `equation` that are present in `terms` (missing ones count as 0).
    """
    total = 0.0
    for name in NONLINEAR_TERMS[equation]:
        if name in terms:
            total = total + terms[name]          
    return total
# ----------------------------------------------------------------

# ============================================================
# Projection (only Momentum)
# ============================================================

# ----------------------------------------------------------------
def delta_omega2_motion(variables, terms, window, full_inertia=True):
    """
    delta omega2 by projection, with the NL terms of Momentum only (first-order perturbation theory).

    Parameters
    ----------
    variables : dict
        solver_grid_variables output (uses x, xir_norm, rho0_norm).
    terms : dict
        DIMENSIONLESS terms of Momentum (uses TermMIId, TermMIIId, TermMVIId: the NL ones; a missing
        one counts as 0).
    window : tuple of float
        (x_low, x_high): the sources are integrated / switched on only here. run_model passes XLIM,
        the same window as the whole analysis (decision 06-10-2026). No default on purpose: the
        window must always come from outside, never a hidden value.
    full_inertia : bool, optional
        True: the denominator over the WHOLE star (the right inertia, the same as in Newton).
        False: also only in the window (only for the floor test). Default True.

    Returns
    -------
    float
        delta omega2, dimensionless (units G M / R^3).
    """
    x = variables["x"]
    xir_norm = variables["xir_norm"]                                            
    rho0_norm = variables["rho0_norm"]                                         
    in_window = (x >= window[0]) & (x <= window[1])
    nonlinear_force = sum_nonlinear(terms, "Momentum")                  

    push_along_mode = xir_norm * nonlinear_force * x**2                 
    inertia_density = rho0_norm * xir_norm**2 * x**2                    
    numerator = np.trapezoid(push_along_mode[in_window], x[in_window])
    if full_inertia:
        inertia = np.trapezoid(inertia_density, x)                      
    else:
        inertia = np.trapezoid(inertia_density[in_window], x[in_window])   
    return -numerator / inertia
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def delta_omega2_motion_A(variables, terms, window):
    """
    delta omega2 by projection with the NL terms of Momentum
    Parameters
    ----------
    variables : dict
        solver_grid_variables output (uses x, xir_norm, _meta["omega2"]). It must be the dict that built `terms`.
    terms : dict
        DIMENSIONLESS terms of Momentum (uses TermMId, TermMIId, TermMIIId and the NL ones of sum_nonlinear).
    window : tuple of float
        (x_low, x_high): numerator and denominator are integrated only here. No default on purpose: the
        window must always come from outside, never a hidden value.

    Returns
    -------
    float
        delta omega2, dimensionless (units G M / R^3).
    """
    x = variables["x"]
    xir_norm = variables["xir_norm"]                                             
    omega2 = variables["_meta"]["omega2"]                                       
    in_window = (x >= window[0]) & (x <= window[1])
    nonlinear_force = sum_nonlinear(terms, "Momentum")                           
    terms_with_omega2 = terms["TermMId"] + terms["TermMIId"] + terms["TermMIIId"]   

    push_along_mode = xir_norm * nonlinear_force * x**2                          
    inertia_and_A_density = xir_norm * terms_with_omega2 / omega2 * x**2         
    numerator = np.trapezoid(push_along_mode[in_window], x[in_window])
    inertia_and_A = np.trapezoid(inertia_and_A_density[in_window], x[in_window])
    return -numerator / inertia_and_A
# ----------------------------------------------------------------

# ============================================================
# Newton: linearization of the full system
# ============================================================

def solve_newton_step(model, sol, sources, l=0, sources_per_omega2=None):
    """
    Solves the LINEAR
    boundary value problem for the corrections of a mode,
        d(delta y)/dx = A delta y  +  (dA/d omega2) y0 delta omega2  +  S(x)  +  (dS/d omega2)(x) delta omega2
                        (a)            (b)                               (c)     (d)    (Deuflhard 2011, Sect. 7.4.2).
    Parameters
    ----------
    model : dict
        The model (load_model).
    sol : solve_bvp solution
        The linear mode.
    sources : np.ndarray, shape (4, N)
        The source of each equation (dy1..dy4) on sol.x, already switched off outside the window.
    l : int, optional
        Degree. Default 0.
    sources_per_omega2 : np.ndarray, shape (4, N), or None, optional
        d(sources)/d omega2 on sol.x, already switched off outside the window. None (default): 0, the
        source does not change with omega2 (newton_step_motion, newton_step_all).

    Returns
    -------
    dict(delta_omega2, delta_y (4, N) on sol.x, success, message)
    """
    #fun, bc, _ = build_bvp(model, l)                         
    #x = sol.x
    x = sol.x
    if sources_per_omega2 is None:                           #
        sources_per_omega2 = np.zeros((4, x.size))
    if not (np.all(np.isfinite(sources)) and np.all(np.isfinite(sources_per_omega2))):
        return dict(delta_omega2=np.nan, delta_y=np.full((4, x.size), np.nan),
                    success=False, message="non-finite source (NaN or inf in the NL terms)")

    fun, bc, _ = build_bvp(model, l)                         
    norm_factor = 1.0 / float(sol.sol(np.atleast_1d(X_NORM))[0][0])    
    omega2_mode = float(sol.p[0])                       
    p_mode = np.array([omega2_mode])                     
    omega2_step = 1e-6 * omega2_mode                              
    zeros_at_boundary = np.zeros(4)

    source_functions = []                               
    for row in sources:
        source_functions.append(PchipInterpolator(x, row))
    source_per_omega2_functions = []                     
    for row in sources_per_omega2:
        source_per_omega2_functions.append(PchipInterpolator(x, row))

    def equations_delta(x_points, delta_y, p):
        """The linearized equations (a) + (b) + (c) + (d), at the points where solve_bvp asks."""
        y_mode = norm_factor * sol.sol(x_points)                                                                                                
        equations_change_per_omega2 = (fun(x_points, y_mode, p_mode + omega2_step) - fun(x_points, y_mode, p_mode)) / omega2_step   
        source_rows = []
        for source in source_functions:
            source_rows.append(source(x_points))
        source_change_rows = []                                                            
        for source_change in source_per_omega2_functions:
            source_change_rows.append(source_change(x_points))
        return (fun(x_points, delta_y, p_mode) + equations_change_per_omega2 * p[0] + np.vstack(source_rows)
                + np.vstack(source_change_rows) * p[0])                                    

    y_centre = norm_factor * sol.y[:, 0]                                                  
    y_surface = norm_factor * sol.y[:, -1]                                                                                                         
    boundary_change_per_omega2 = (bc(y_centre, y_surface, p_mode + omega2_step) - bc(y_centre, y_surface, p_mode)) / omega2_step   #

    def boundary_conditions_delta(delta_y_centre, delta_y_surface, p):
        """The BCs for the correction: the part linear in delta y + the omega2 part; normalization -> delta y1(R) = 0."""
        residuals = (bc(delta_y_centre, delta_y_surface, p_mode) - bc(zeros_at_boundary, zeros_at_boundary, p_mode)
                     + boundary_change_per_omega2 * p[0])
        residuals[4] = delta_y_surface[0]                                                 
        return residuals

    solution = solve_bvp(equations_delta, boundary_conditions_delta, x, np.zeros((4, x.size)),
                         p=np.array([0.0]),                                               
                         tol=BVP_TOL, max_nodes=NEWTON_MAXNODES, verbose=0)
    delta_y = solution.sol(x)                                                              
    y_rescaled = norm_factor * sol.sol(x)                                                  
    delta_y1_at_norm = float(solution.sol(np.atleast_1d(X_NORM))[0][0])                    
    delta_y = delta_y - delta_y1_at_norm * y_rescaled                                      
    return dict(delta_omega2=float(solution.p[0]), delta_y=delta_y,
                success=bool(solution.success), message=solution.message)


# ----------------------------------------------------------------
def newton_step_motion_A(model, sol, variables, terms, window, l=0):
    """
    One Newton step with the NL terms of Momentum

    Parameters
    ----------
    model : dict
        The model (load_model).
    sol : solve_bvp solution
        The linear mode.
    variables : dict
        solver_grid_variables on the SOLVER grid (the same points as sol.x; uses x, rho0_norm, g0_norm,
        _meta["omega2"]).
    terms : dict
        DIMENSIONLESS terms of Momentum on that grid (build_terms_for_equation(...)[1]).
    window : tuple of float
        (x_low, x_high): the sources are switched on only here. No default on purpose: the window must
        always come from outside, never a hidden value.
    l : int, optional
        Degree (only l = 0 is exact: see solve_newton_step). Default 0.

    Returns
    -------
    dict(delta_omega2, delta_y (4, N) on sol.x, success, message)
    """
    if not (variables["_meta"]["grid"] == "solver" and variables["x"].size == sol.x.size):
        raise ValueError("variables must be on the solver grid (the same points as sol.x)")
    x = variables["x"]
    omega2 = variables["_meta"]["omega2"]                                 
    in_window = (x >= window[0]) & (x <= window[1])
    nonlinear_force = sum_nonlinear(terms, "Momentum")                    
    rho0_g0_x = variables["rho0_norm"] * variables["g0_norm"] * x         
    sources = np.zeros((4, x.size))                                       
    sources[1] = np.where(in_window, nonlinear_force / rho0_g0_x, 0.0)    
    sources_per_omega2 = np.zeros((4, x.size))
    sources_per_omega2[1] = np.where(in_window, (terms["TermMIId"] + terms["TermMIIId"]) / (omega2 * rho0_g0_x), 0.0)   
    return solve_newton_step(model, sol, sources, l, sources_per_omega2)
# ----------------------------------------------------------------
