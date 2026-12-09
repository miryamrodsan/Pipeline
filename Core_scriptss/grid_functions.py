"""
grid_functions.py

Purpose:
    Build all the physical variables on one grid in x = r/R (the solver nodes or the
    model nodes): the interpolated equilibrium background, the eigenfunctions, and the
    perturbations (p', Phi', rho', xi_r, Gamma1') with their derivatives, in cgs and dimensionless.
    The perturbations are SHAPES (y1 = 1 at the last node): Am * Y00 is applied in equations_functions.
    
Main functions:
    SCALES / dimensionless   table of exponents (R, M, G) and automatic
                             non-dimensionalization (creates all the _norm keys)
    check_finite_1d          validation of the dict (1D, same length, finite)
    solver_grid_variables    background + eigenfunctions + perturbations and their derivatives.
                             Derivatives by chain rule, NOT finite differences. Returns dict + "_meta".
                             Every internal variable has the same name as its key in the dict.
    smooth_drhop_dr          optional smoothing of d(rho')/dr (FITPACK smoothing spline on q = rho'/rho0 in ln r,
                             sigma = 1.4826 MAD of the VALUES of q: the scale of the signal, not the noise,
                             see its WARNING). 

    noise_level and compare_rhop_paths live in robustness_functions.py.

Depends on:
    numpy, scipy.interpolate (PchipInterpolator, UnivariateSpline), config (RHOP_METHOD, SMOOTH_ALPHA).

Used by:
    run_model.py

Last check: 08-12-2026
STATUS:STABLE

"""
import numpy as np                                                  
from scipy.interpolate import PchipInterpolator, UnivariateSpline  
from config import RHOP_METHOD, SMOOTH_ALPHA                        


# Exponents (a, b, c) that make each variable dimensionless
# Definitions (Basu & Chaplin 2017, Asteroseismic Data Analysis, Princeton UP, Sect. 3.1.2, pp. 39-40, Eqs. 3.42-3.43;
# g0 and Phi' from Aerts, Christensen-Dalsgaard & Kurtz 2010, Eqs. 3.169, 3.171: Basu & Chaplin Eq. 3.43 prints
# Phi_hat = (G M / R) Phi, which is not dimensionless - a typo; the code uses R / (G M), as Aerts), with x = r/R:
SCALES = {
    "xir": (-1, 0, 0), "dxir_dr": (0, 0, 0),
    "rho0": (3, -1, 0), "drho0_dr": (4, -1, 0),
    "rhop": (3, -1, 0), "drhop_dr": (4, -1, 0),
    "rhop_unno": (3, -1, 0), "drhop_dr_unno": (4, -1, 0),
    "rhop_poisson": (3, -1, 0), "drhop_dr_poisson": (4, -1, 0),
    "p0": (4, -2, -1), "dp0_dr": (5, -2, -1), "pp": (4, -2, -1), "dpp_dr": (5, -2, -1),
    "g0": (2, -1, -1), "dg0_dr": (3, -1, -1), "dphi0_dr": (2, -1, -1),
    "phip": (1, -1, -1), "dphip_dr": (2, -1, -1),
}

# ---------------------------------------------------------------
def dimensionless(variables, R, M, G):
    """
    Dimensionless version of every variable listed in SCALES.

    Parameters
    ----------
    variables : dict
        Variables in cgs (must contain every key of SCALES).
    R, M, G : float
        Stellar radius (cm), stellar mass (g) and gravitational constant (cgs).

    Returns
    -------
    out : dict
        {name + "_norm": variables[name] * R**a * M**b * G**c} for every name in SCALES.
    
    Example
    -------
    rho0 (g/cm^3) -> rho0_norm = rho0 * R**3 / M     (SCALES["rho0"] = (3, -1, 0))
    """
    out = {}
    for name, (exponent_R, exponent_M, exponent_G) in SCALES.items():    
        out[name + "_norm"] = variables[name] * R**exponent_R * M**exponent_M * G**exponent_G
    return out
# ---------------------------------------------------------------

# ---------------------------------------------------------------

def check_finite_1d(variables):
    """
    Check every array of the dict: 1D, the same length as variables["x"], and all values finite.
    Raises ValueError (with the name of the bad key) if one fails.
    """
    num_nodes = variables["x"].size
    for name, value in variables.items():
        if isinstance(value, np.ndarray):        
            # Python note: isinstance(object, type) is True if the object is of that type
            if value.ndim != 1 or value.size != num_nodes:
                raise ValueError(f"'{name}': shape {value.shape}, expected ({num_nodes},)")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"'{name}': {np.sum(~np.isfinite(value))} non-finite values out of {num_nodes}")
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def solver_grid_variables(model, sol, omega2, l, rhop_method=RHOP_METHOD, x_grid=None):
    """
    Equilibrium profiles, eigenfunctions and perturbations on a grid in x = r/R,
    in cgs and dimensionless (R, M, G).

    Relations (Unno et al. 1989, 2nd edition):
      p'       = rho g r (y2 - y3)                      (18.6)
      Phi'     = g r y3                                 (18.7)
      dPhi'/dr = g y4                                   (18.8)
      xi_r     = r y1                                   (18.5)
      dp0/dr   = -rho g                                 (13.12)
      dg/dr    = 4 pi G rho - 2 g/r                     (13.13 + 13.16)
      drho0/dr = -rho (N2/g + rho g / (Gamma1 p))       (13.12 in 13.68)
      rho'     = p'/c2 + rho A* y1           (Unno)     (14.1), with A* = r N2/g (18.21)
      rho'     = (1/4 pi G) [d2Phi'/dr2 + (2/r) dPhi'/dr]  (Poisson): Poisson equation for Phi',
                                                        Laplacian expanded for l = 0
      Gamma1'  = p' (dGamma10/dr) / (dp0/dr)            path "p" of gamma1_prime.py 

    Also used (no equation number needed):
      c2 = Gamma1 p / rho                               definition of the sound speed
      dPhi0/dr = g                                      g is the gradient of Phi0 (Phi0 = -G M_r/r only outside)
      d2g/dr2, dp'/dr, dxi_r/dr, drho'/dr               chain rule on the formulas above 
     c1, Vg, U (18.18, 18.19) the PCHIP curves of the solver; Mr, rho0, c2, p0 derived from them;
      _norm variables                                   Basu & Chaplin 2017 (see SCALES)
      dGamma10/dr, dA*/dr NUMERICAL: derivatives of the PCHIP of the model profile; dc2/dr analytic, from c2 = Gamma1 p0 / rho0;

    Parameters
    ----------
    model : dict
        Model dict from load_model.
    sol : scipy solve_bvp solution
        The eigenfunctions y1..y4 on x. Only .x and .sol(x, nu) are used (nu = 0, 1, 2: the function
        and its first and second derivatives).
    omega2 : float
        Dimensionless eigenvalue (units G M / R^3).
    l : int
        Spherical degree.
    rhop_method : str, optional
        "Unno" or "Poisson": which rho' fills rhop / drhop_dr. Both are always stored
        with the suffixes _unno and _poisson. Default RHOP_METHOD (config).
    x_grid : None or np.ndarray, optional
        None         -> solver grid (exact eigenfunctions, background of the solver (PCHIP of c1, Vg, U, A*, Gamma1).;
        model["x"]   -> model grid (exact background, eigenfunctions from the spline sol.sol).

    Returns
    -------
    out : dict
        1D arrays (length N, all finite), cgs and "_norm" versions, plus "_meta".
        Every variable below has the SAME name as its key in out.
    """
    if rhop_method not in ("Unno", "Poisson"):
        raise ValueError(f"rhop_method = '{rhop_method}': use 'Unno' or 'Poisson'")
    if x_grid is None:
        x = sol.x                                 # solver grid
    else:
        x = np.asarray(x_grid, float)             
    if x[0] < sol.x[0] or x[-1] > sol.x[-1]:
        raise ValueError("x_grid outside the support of the solution")
    R = model["Rstar"]                            # stellar radius, cm
    M = model["Mstar"]                            # stellar mass, g
    G = model["const"]["G"]                       # the G of the model (see the loaders)
    r = x * R                                     # radius of every node, cm

    # --- Eigenfunctions and their derivatives in r ---
    y1, y2, y3, y4 = sol.sol(x)                                    # the 4 eigenfunctions on x
    dy1_dr, dy2_dr, dy3_dr, dy4_dr = sol.sol(x, 1) / R             # sol.sol(x, 1) = first derivative in x; / R turns it into d/dr
    d2y4_dr2 = sol.sol(x, 2)[3] / R**2                             # second derivative of y4 

    # --- Background: the same star as the solver between model nodes --- 
    def model_profile_interpolator(name):
        """PCHIP curve of the model variable `name` over x = r/R (model["x"]), the same as build_bvp."""
        return PchipInterpolator(model["x"], model[name])

    c1 = model_profile_interpolator("c1")(x)                       # Unno c1 (18.19), the solver's curve
    Vg = model_profile_interpolator("Vg")(x)                       # Unno Vg (18.18), the solver's curve
    U = model_profile_interpolator("U")(x)                         # Unno U (18.18), the solver's curve
    As_curve = model_profile_interpolator("As")                    # PCHIP curve of A*, built ONCE
    As = As_curve(x)                                               # A* 
    dAs_dr = As_curve.derivative()(x) / R                          
    Gamma10_curve = model_profile_interpolator("Gamma10")          
    Gamma10 = Gamma10_curve(x)                                     # first adiabatic exponent
    if not np.all((Gamma10 > 1) & (Gamma10 < 1.8 + 1e-6)):
        raise ValueError(f"interpolated Gamma1 out of range: [{Gamma10.min():.4f}, {Gamma10.max():.4f}]")
    dGamma10_dr = Gamma10_curve.derivative()(x) / R              
    T0 = model_profile_interpolator("T0")(x)                       # temperature

    Mr = M * x**3 / c1                                             # mass inside r, g          (from c1 = x^3 / (Mr/M))
    g0 = G * Mr / r**2                                             # local gravity, g = G M_r / r^2
    rho0 = U * Mr / (4 * np.pi * r**3)                             # density, g/cm^3           (from U = 4 pi rho0 r^3 / Mr)
    c2 = g0 * r / Vg                                               # sound speed squared, cm^2/s^2 (from Vg = g0 r / c2)
    p0 = rho0 * c2 / Gamma10                                       # pressure, dyn/cm^2        (from c2 = Gamma1 p0 / rho0)
    brunt2 = As * g0 / r                                           # N2 = A* g / r (Unno 18.21 inverted), from the same A*, s^-2
    dp0_dr = -rho0 * g0                                            # hydrostatic equilibrium (Unno 13.12)
    drho0_dr = -rho0 * (brunt2 / g0 + rho0 * g0 / (Gamma10 * p0))  # from the definition of A* (Unno 13.12 in 13.68, (13.102))
    dg0_dr = 4 * np.pi * G * rho0 - 2 * g0 / r                     # (Unno 13.13 + 13.16)
    d2g0_dr2 = 4 * np.pi * G * drho0_dr - 2 * dg0_dr / r + 2 * g0 / r**2   # derivative of the line above
    dc2_dr = c2 * (dGamma10_dr / Gamma10 + dp0_dr / p0 - drho0_dr / rho0)   # derivative of c2 = Gamma1 p0 / rho0


    # --- Perturbations ---
    pp = rho0 * g0 * r * (y2 - y3)                                                             # p' (Unno 18.6)
    dpp_dr = (drho0_dr * g0 * r + rho0 * dg0_dr * r + rho0 * g0) * (y2 - y3) + rho0 * g0 * r * (dy2_dr - dy3_dr)   # chain rule on 18.6
    phip = g0 * r * y3                                                                         # Phi' (Unno 18.7)
    dphip_dr = g0 * y4                                                                         # dPhi'/dr (Unno 18.8)
    xir = r * y1                                                                               # xi_r (Unno 18.5)
    dxir_dr = r * dy1_dr + y1                                                                  # chain rule on 18.5
    one_over_4_pi_G = 1 / (4 * np.pi * G)
    rhop_by_method = {"Unno":    pp / c2 + rho0 * As * y1,                                     # Unno 14.1
                      "Poisson": one_over_4_pi_G * (2 * y4 * g0 / r + g0 * dy4_dr + dg0_dr * y4)}   # Poisson eq., l = 0
    drhop_dr_by_method = {"Unno":    dpp_dr / c2 - pp * dc2_dr / c2**2 + (drho0_dr * As + rho0 * dAs_dr) * y1 + rho0 * As * dy1_dr,   # chain rule on 14.1
                          "Poisson": one_over_4_pi_G * (-2 * y4 * g0 / r**2 + 2 * y4 * dg0_dr / r                       # chain rule on the
                                                        + 2 * dy4_dr * g0 / r + dg0_dr * dy4_dr                         # Poisson expression
                                                        + g0 * d2y4_dr2 + dy4_dr * dg0_dr + y4 * d2g0_dr2)
    Gamma1p = pp * dGamma10_dr / dp0_dr                                # Gamma1' = p' (dGamma10/dr)/(dp0/dr), path "p"

    out = dict(
        x=x, r=r,
        rho0=rho0, p0=p0, T0=T0, g0=g0, Mr=Mr, c2=c2, brunt2=brunt2, Gamma10=Gamma10, As=As,
        U=U, Vg=Vg, c1=c1,                                               
        dp0_dr=dp0_dr, drho0_dr=drho0_dr, dg0_dr=dg0_dr, d2g0_dr2=d2g0_dr2, dphi0_dr=g0,
        y1=y1, y2=y2, y3=y3, y4=y4,
        dy1_dr=dy1_dr, dy2_dr=dy2_dr, dy3_dr=dy3_dr, dy4_dr=dy4_dr, d2y4_dr2=d2y4_dr2,
        pp=pp, dpp_dr=dpp_dr, phip=phip, dphip_dr=dphip_dr, xir=xir, dxir_dr=dxir_dr,
        dGamma10_dr=dGamma10_dr, Gamma1p=Gamma1p,                        
        rhop=rhop_by_method[rhop_method], drhop_dr=drhop_dr_by_method[rhop_method],   
        rhop_unno=rhop_by_method["Unno"], drhop_dr_unno=drhop_dr_by_method["Unno"],   
        rhop_poisson=rhop_by_method["Poisson"], drhop_dr_poisson=drhop_dr_by_method["Poisson"],
    )
    out.update(dimensionless(out, R, M, G))                         
    if x_grid is None:
        grid_name = "solver"
    else:
        grid_name = "model"
    out["_meta"] = dict(l=int(l), omega2=float(omega2), rhop_method=rhop_method,
                        grid=grid_name,
                        N=int(x.size), Rstar=float(R), Mstar=float(M), G=float(G))
    check_finite_1d(out)                                             
    return out

# ---------------------------------------------------------------

# ---------------------------------------------------------------

def smooth_drhop_dr(variables, alpha=SMOOTH_ALPHA):
    """
    Smooth d(rho')/dr with a with a cubic smoothing splinecubic spline on q = rho'/rho0 in u = ln r,
    and differentiate the spline (not finite differences):
        d(rho')/dr = rho0 dq/dr + q_s drho0/dr,  with dq/dr = (dq/du) / r.
    The allowed residual is s = alpha * N * sigma^2, so the spline may differ from the
    data by ~sqrt(alpha) * sigma.

    sigma = 1.4826 * MAD(q), a robust scale: 1.4826 = 1/Phi^-1(3/4) makes the MAD a consistent
    estimator of the Gaussian standard deviation (Hampel 1974; Rousseeuw & Croux 1993).

    Parameters
    ----------
    variables : dict
        Output of solver_grid_variables.
    alpha : float, optional
        Stiffness: 0 interpolates (keeps the noise), large flattens (erases physics).
        Default SMOOTH_ALPHA (config).

    Returns
    -------
    out : dict
        A COPY of variables with drhop_dr (and its _norm) smoothed, the original in drhop_dr_raw,
        and _meta["smoothed"] = alpha.
        The copies _unno / _poisson stay RAW on purpose: they are the control variables
        of noise_cut.dynamic_cut and must keep the original noise.
        rhop itself is NOT replaced (only its derivative): with smoothing ON, drhop_dr is the derivative
        of rho0 * q_smoothed, not exactly of rhop.

    References
    ----------
    Hampel 1974, JASA 69, 383                (the MAD as a scale estimator)
    Rousseeuw & Croux 1993, JASA 88, 1273    (the MAD and its constant 1.4826)
    """
    out = dict(variables)                           # a new dict (the arrays inside are shared, but none is modified)
    r = variables["r"]
    rho0 = variables["rho0"]
    drho0_dr = variables["drho0_dr"]
    rhop = variables["rhop"]
    meta = variables["_meta"]
    ln_r = np.log(r)                                # smooth in ln r
    q = rhop / rho0                                 # rho'/rho0 is smoother than rho' itself
    sigma = 1.4826 * np.median(np.abs(q - np.median(q)))       # 1.4826 MAD of the values of q
    smoothing_spline = UnivariateSpline(ln_r, q, s=alpha * q.size * sigma**2, k=3)   # cubic smoothing spline: sum of squared residuals <= s
    q_smoothed = smoothing_spline(ln_r)             # smoothed q
    dq_dln_r = smoothing_spline.derivative()(ln_r)  # its derivative, exact from the spline
    out["drhop_dr_raw"] = variables["drhop_dr"]     # keep the original
    out["drhop_dr"] = rho0 * dq_dln_r / r + q_smoothed * drho0_dr      # d(rho0 q)/dr, with dq/dr = (dq/dln r) / r
    exponent_R, exponent_M, exponent_G = SCALES["drhop_dr"]                         # the same exponents as dimensionless() (R^4/M)                                                   
    out["drhop_dr_norm"] = out["drhop_dr"] * meta["Rstar"]**exponent_R * meta["Mstar"]**exponent_M * meta["G"]**exponent_G
    out["_meta"] = dict(variables["_meta"], smoothed=alpha)   # a copy of _meta with one more key
    # Python note: dict(old_dict, new_key=value) copies old_dict and adds (or replaces) new_key
    return out
# ---------------------------------------------------------------
