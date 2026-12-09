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
    run_model.py calls it in STEP 3

Main functions:
    build_bvp           builds (fun, bc, interp) for solve_bvp: the 4 ODEs, the boundary
                        conditions and the model splines
    guess_mode_shapes   initial guess for mode k
    count_nodes         number and position of the zeros of xi_r = x y1, on the continuous
                        solution and above X_MIN_NODE
    scuflaire_osaki_n   signed radial order (phase plane), for l = 0 it must equal the node
                        count, otherwise there are spurious crossings
    solve_mode          solve_bvp with the config parameters 
    save_eigenfunctions saves y_k and dy_k/dx to <base>_y.txt and <base>_dy.txt
    find_modes          sweeps omega2 and accepts each mode with 4 filters:
                        converges, k nodes, not a duplicate, BCs satisfied

Depends on:
    numpy, scipy (PchipInterpolator, solve_bvp, brentq),
    config (BVP_TOL, BVP_MAXNODES, BVP_BC_TOL, X_MIN_NODE, NODE_SEARCH_N_DENSE,
            MODE_SEARCH_N_GRID, MODE_SEARCH_MAX_ROUNDS).

Used by:
    run_model.py, run_gamma1_grid.py, robustness_functions.py, delta_eigenfunctions.py,
    dedalus_functions.py

Last check: 08-12-2026
STATUS:STABLE
"""
import numpy as np                             
from scipy.interpolate import PchipInterpolator   
from scipy.integrate import solve_bvp          
from scipy.optimize import brentq             
from config import BVP_TOL, BVP_MAXNODES, BVP_BC_TOL            
from config import X_MIN_NODE, NODE_SEARCH_N_DENSE              
from config import MODE_SEARCH_N_GRID, MODE_SEARCH_MAX_ROUNDS   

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
        The model splines {"c1", "Vg", "U", "As"}
    """
    x_innermost = model["x"][0]                               
    interp = {}                                                
    for name in ("c1", "Vg", "U", "As"):
        interp[name] = PchipInterpolator(model["x"], model[name], extrapolate=False)
    l_times_l_plus_1 = l * (l + 1)                             
    c1_innermost = float(interp["c1"](x_innermost))           

    def fun(x, y, p):
        """The 4 ODEs of Unno 18.14-18.17: x dy_k/dx = linear combination of y1..y4."""
        omega2 = p[0]                                         
        c1 = interp["c1"](x)                                   
        Vg = interp["Vg"](x)
        U = interp["U"](x)
        As = interp["As"](x)
        y1, y2, y3, y4 = y                                    
        x_safe = np.maximum(x, 1e-6)                    
        dy1 = ((Vg - 3) * y1 + (l_times_l_plus_1 / (c1 * omega2) - Vg) * y2 + Vg * y3) / x_safe                    # 18.14
        dy2 = ((c1 * omega2 - As) * y1 + (As - U + 1) * y2 - As * y3) / x_safe                                     # 18.15
        dy3 = ((1 - U) * y3 + y4) / x_safe                                                                         # 18.16
        dy4 = (U * As * y1 + U * Vg * y2 + (l_times_l_plus_1 - U * Vg) * y3 - U * y4) / x_safe                     # 18.17
        return np.vstack((dy1, dy2, dy3, dy4))
     

    def bc(y0, yR, p):
        """
        Boundary conditions (Unno et al. 1989, 2nd ed.) + normalization. y0 = solution at the first node
        of the grid, yR = at the last node 
        """
        omega2 = p[0]
        return np.array([
            c1_innermost * omega2 * y0[0] - l * y0[1],   # centre 1: (18.29) 
            l * y0[2] - y0[3],                           # centre 2 (18.30)
            (l + 1) * yR[2] + yR[3],                     # surface 1 (18.46)
            yR[0] - yR[1] + yR[2],                       # surface 2 (18.49), mechanical: delta p = 0. It is the zero-boundary limit of
                                                         #   (18.47), valid if (18.48) A*, Vg >> omega2, l(l+1)/omega2, 1
            yR[0] - 1.0,                                 # normalization (18.58): y1 = 1 at the last node of the grid 
        ])
    return fun, bc, interp
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def guess_mode_shapes(x, mode, interp_Vg):
    x = np.asarray(x, float)
    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing")
    if x[0] <= 0:
        raise ValueError("the grid cannot start at x = 0 (y2 diverges there)")

    expected_nodes = 0 if mode == "F" else int(mode.rstrip("H")) 
    y1 = (-1.0) ** expected_nodes * np.cos(expected_nodes * np.pi * x)  
    y3 = np.zeros_like(x)
    y4 = np.zeros_like(x)
    Vg = np.maximum(interp_Vg(x), 1e-12)            
    y2 = y3 + y1 * (Vg - 3.0) / Vg

    guess_array = np.vstack([y1, y2, y3, y4])
    if not np.all(np.isfinite(guess_array)):
        raise ValueError("non-finite guess")
    return guess_array
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def count_nodes(sol, x_min=X_MIN_NODE, n_dense=NODE_SEARCH_N_DENSE):
    """
    Nodes (zeros) of xi_r = x y1 on the continuous solution sol.sol (collocation spline), for x > x_min.
    """
    x_dense = np.linspace(sol.x[0], sol.x[-1], n_dense)   
    xi_r_dense = x_dense * sol.sol(x_dense)[0]              

    def xi_r_at(x_point):
        y1 = sol.sol(np.atleast_1d(x_point))[0][0]  
        return float(x_point) * float(y1)
    
    intervals_with_zero = []
    for i in range(len(xi_r_dense) - 1):                     
        if xi_r_dense[i] * xi_r_dense[i + 1] < 0 and x_dense[i] > x_min:
            intervals_with_zero.append(i)
    nodes = []
    for i in intervals_with_zero:
        nodes.append(brentq(xi_r_at, x_dense[i], x_dense[i + 1], xtol=1e-12))
    nodes = np.array(nodes)
    return len(nodes), nodes
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def scuflaire_osaki_n(sol, x_min=X_MIN_NODE, n_dense=NODE_SEARCH_N_DENSE):
    """
    Signed radial order of Scuflaire (1974) and Osaki (1975), from the phase plane (y1, y2).

    n = - sum over the zeros of y1 (x > x_min) of sign(y2 * dy1/dx). Convention n0 = 0: F -> 0, 1H -> 1, ...
    For l = 0 every crossing must be p-like, so n must equal the node count of count_nodes:
    if it is smaller, there are g-like (or spurious) crossings.
    """
    x_dense = np.linspace(sol.x[0], sol.x[-1], n_dense)          
    y1, y2 = sol.sol(x_dense)[:2]                                
    total = 0                                                    
    for i in range(len(y1) - 1):                                 
        if y1[i] * y1[i + 1] < 0 and x_dense[i] > x_min:        
            y2_at_crossing = 0.5 * (y2[i] + y2[i + 1])           
            jump_of_y1 = y1[i + 1] - y1[i]                      
            total += np.sign(y2_at_crossing * jump_of_y1)        
    return int(-total)                                           
# ---------------------------------------------------------------




# ---------------------------------------------------------------
def save_eigenfunctions(sol, omega2, path_base):
    """
    Save y_k and dy_k/dx on the solver grid, to <path_base>_y.txt and <path_base>_dy.txt.
    """
    np.savetxt(path_base + "_y.txt",  np.column_stack([sol.x, sol.y.T]),
               header=f"x y1 y2 y3 y4   omega2={omega2:.10f}", fmt="%.8e")
    np.savetxt(path_base + "_dy.txt", np.column_stack([sol.x, sol.yp.T]),
               header=f"x dy1 dy2 dy3 dy4   omega2={omega2:.10f}", fmt="%.8e")
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def find_modes(model, l, max_harmonic, omega2_hint, x_min_node=X_MIN_NODE,
               n_grid=MODE_SEARCH_N_GRID, max_rounds=MODE_SEARCH_MAX_ROUNDS, bc_tol=BVP_BC_TOL):
    """
    Find the modes F, 1H, ..., {max_harmonic}H by their number of nodes of xi_r.
    For each mode omega2 is swept on a geometric grid [omega2_min, omega2_max] (n_grid points). The first
    solution is accepted that (a) converges, (b) has exactly k nodes, (c) is not an omega2 already
    accepted (the solver can jump back to a previous mode)
    and (d) satisfies the BCs (largest residual <= bc_tol).
    """
    fun, bc, interp = build_bvp(model, l)
    x = model["x"]
    results = {}

    for expected_nodes in range(max_harmonic + 1):             
        mode = "F" if expected_nodes == 0 else f"{expected_nodes}H"
        guess = guess_mode_shapes(x, mode, interp["Vg"])
        if expected_nodes == 0:
            previous_mode = None                                 
        else:
            previous_mode_name = "F" if expected_nodes == 1 else f"{expected_nodes - 1}H"
            previous_mode = results.get(previous_mode_name)     

        if previous_mode is None:
            omega2_min, omega2_max = 0.3 * omega2_hint, 3.0 * omega2_hint  
        else:
            omega2_min, omega2_max = 1.25 * previous_mode["omega2"], max(3.0 * previous_mode["omega2"], 2.0 * omega2_hint)

        found = False
        for _ in range(max_rounds):                             
            for omega2_trial in np.geomspace(omega2_min, omega2_max, n_grid):
                #sol = solve_mode(fun, bc, x, guess, omega2_trial)
                sol = solve_bvp(fun, bc, x, guess, p=np.array([omega2_trial]),
                                tol=BVP_TOL, max_nodes=BVP_MAXNODES, verbose=0)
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
                duplicated = any(abs(omega2 - accepted_mode["omega2"]) / omega2 < 1e-6    
                                 for accepted_mode in results.values())
                if duplicated:
                    continue
                # (d) does it really satisfy the boundary conditions?
                if np.max(np.abs(bc(sol.y[:, 0], sol.y[:, -1], sol.p))) > bc_tol:
                    continuet
                scuflaire_osaki_order = scuflaire_osaki_n(sol, x_min_node)
                if scuflaire_osaki_order != num_nodes:
                    print(f"  WARNING {mode}: Scuflaire-Osaki order {scuflaire_osaki_order} != {num_nodes} nodes "
                          f"(g-like/spurious crossings); nodes at x = {np.round(nodes, 5)}")
                results[mode] = dict(omega2=omega2, sol=sol, nodes=nodes)
                print(f"{mode:>3s} found: omega2 = {omega2:.6f}  ({num_nodes} nodes)")
                found = True 
                break
            if found:
                break 
            if previous_mode is not None:
                omega2_min, omega2_max = 1.02 * previous_mode["omega2"], max(2.0 * omega2_max, 3.0 * omega2_min)   
            else:
                omega2_min, omega2_max = omega2_min / 2.0, 2.0 * omega2_max                                       
        if not found:
            print(f"{mode:>3s} NOT found")

    return results
# ---------------------------------------------------------------
