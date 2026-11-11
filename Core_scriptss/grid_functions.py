"""
grid_functions.py

Purpose:
    Build all the physical variables on one grid in x = r/R (the solver nodes or the
    model nodes): the interpolated equilibrium background, the eigenfunctions, and the
    perturbations (p', Phi', rho', xi_r, Gamma1') with their derivatives, in cgs and dimensionless.
    The perturbations are SHAPES (y1 = 1 at the last node): Am * Y00 is applied in equations_functions.

Author:  Miriam
Created: before 2026-09-24 (first date in the History)

Conventions (what is interpolated and what is computed):
    - On the solver grid the background is the SAME as the solver's (build_bvp): c1, Vg, U, A* and Gamma10 are
      interpolated with PCHIP in x (and T0, not in the equations), and Mr, g0, rho0, c2, p0 are DERIVED from them
      (Unno 18.18, 18.19). A* is smooth except just above the convective core, where it can have steps, zigzags
      and spikes of 1-2 nodes (the mu-gradient zone; see Astar_core_edge.pdf and test_Astar_core_edge.py).
    - Everything else is COMPUTED from them with the equations of the equilibrium, not by
      differentiating the interpolated curves: g0 = G Mr / r^2, N2 = A* g0 / r, dp0/dr = -rho0 g0
      (hydrostatic), drho0/dr (definition of A*), dg0/dr, d2g0/dr2 (analytic), and the perturbations
      with their derivatives (chain rule). Between nodes these derivatives agree with the slope of the
      PCHIP curves only to interpolation accuracy; check_solver_grid (run_model STEP 4) measures it
      (and its Unno 18.14-17 check, that the eigenfunction and the terms see the same background).
    - A* is interpolated, not N2: it is the same A* that the solver uses (build_bvp), so the
      eigenfunctions and rho' (Unno path) see the same A*. For CESAM it is also the original
      data of the file. N2 is then derived from it.
    - The only NUMERICAL derivatives are those of the PCHIP curves (dA*/dr, dc2/dr, dGamma10/dr)
      and d2y4/dr2 (from the spline of solve_bvp). No finite differences.(dA*/dr, dGamma10/dr; dc2/dr is analytic since 08-11-2026)
    - On the model grid the interpolation returns the model values exactly, so this choice only
      matters BETWEEN model nodes; the largest effect is at the edge of the convective core,
      where N2 changes sign.

Main functions:
    SCALES / dimensionless   table of exponents (R, M, G) and automatic
                             non-dimensionalization (creates all the _norm keys); checked by test_scales.py
    check_finite_1d          validation of the dict (1D, same length, finite)
    solver_grid_variables    background + eigenfunctions + perturbations and their derivatives.
                             Derivatives by chain rule, NOT finite differences. Returns dict + "_meta".
                             Every internal variable has the same name as its key in the dict.
    smooth_drhop_dr          optional smoothing of d(rho')/dr (FITPACK smoothing spline on q = rho'/rho0 in ln r,
                             sigma = 1.4826 MAD of the VALUES of q: the scale of the signal, not the noise,
                             see its WARNING). OFF by default (SMOOTH_DRHOP = False). ON only in two runs:
                             the comparison with the old analysis (results_*_smooth_F1H, 14-10-2026) and the
                             reproduction of Paper I (run_2026-11-07_paperI_smoothA). See the To do.

    noise_level and compare_rhop_paths live in robustness_functions.py.

Depends on:
    numpy, scipy.interpolate (PchipInterpolator, UnivariateSpline), config (RHOP_METHOD, SMOOTH_ALPHA).

Used by:
    run_model.py, run_gamma1_grid.py, check_newton_dedalus.py, test_coherence.py, test_normalization.py,
    test_terms.py, test_scales.py, test_smoothing_methods.py, plot_Astar_core_edge.py.

History:
    2026-09-24  reviewed: comments in English; all 19 SCALES entries checked by dimensional analysis;
                derivative formulas checked numerically (1e-7 - 1e-5); scale_amplitude commented out.
    2026-10-05  core-module review: derivative formulas checked by hand; every variable renamed as its
                key in the dict (dp0 -> dp0_dr, G1 -> Gamma10, N2 -> brunt2, ...); full Python notes;
                comments on Gamma1' updated to the *_Gamma1p variants (GAMMA1_PRIME no longer exists).
                Checked with check_grid_unchanged.py: every array identical on both grids.
                PHYSICAL CHANGE (decision of the user): As = PCHIP of model["As"] (the same A* as the
                solver, and for CESAM the original data of the file), dAs_dr = its derivative,
                brunt2 = As g0 / r. Before: As came from the interpolated N2 and dAs_dr from the
                interpolated A*, two different curves between nodes.
                compare_As_paths.py: model grid identical to 1e-16; solver grid brunt2, drho0_dr and
                rhop_unno change <= 5e-4 of their maximum, drhop_dr_unno <= 7e-6, all at the edge of
                the convective core.
    2026-10-08  second review: dead code really removed (PERTURBATIONS, Y00 and the commented
                scale_amplitude: the 05-10 entry said so, but they were still in the file); the To do
                on A* removed (done on 05-10). No change in the code that runs.
    2026-10-09  review round 2: the PCHIP curves of A*, c2 and Gamma1 built once (value and derivative from
                the same curve object); smooth_drhop_dr takes its _norm exponents from SCALES (no R^4/M
                written by hand); To do on l > 0 (Poisson path); layout. No change in the results.
    2026-11-08  header review: To do of smooth_drhop_dr rewritten with the study of the smoothing; A* is not
                smooth above the convective core (Conventions); smooth_drhop_dr in Main functions corrected
                (its sigma is the scale of the signal; the two runs where it was ON); Author, Created;
                SCALES checked again by test_scales.py (dimensions, cgs = SI, identities: ALL OK).
                No change in the code.

Last check: 08-11-2026

To do:
    - smooth_drhop_dr (method A of Paper I): sigma is the MAD of the VALUES of q (the size of the signal), not
      of the noise (see its WARNING), and alpha = 3e-3 is empirical. Study of 08-11-2026, 15 models, F and 1H
      (test_smoothing_methods.py; project note claude/smoothing_study_2026-11-08.md):
        * on the solver grid it changes the NL shares of the regions by <= 0.3 pp (smoothing_by_region_solver.txt),
          but it moves q away from the data in 30/30 cases (C2 > 1) and raises CVd in the convective core
          (MESA_DS F, CZ_1: mean log10|CVd| -8.24 -> -7.28);
        * the noise of the raw d(rho')/dr sits just above the convective core (mu-gradient zone): steps and
          zigzags of A* in the input model, plus rebounds of the derivative on the solver grid. In the CESAM
          models the physical peak of A* there is only a few model nodes wide, as wide as the steps, so no
          smoothing scale can remove the steps without flattening the peak;
        * tested, none removes the core-edge noise without moving q away from the data: GCV spline (scipy
          make_smoothing_spline: ill-posed on these grids), local polynomial of degree 2 on W solver nodes
          (W = 11, 21, 41), K model nodes per region, LOESS with tricube weights and a model-mesh bandwidth
          (its bandwidth in ln x is too wide near the centre: to fix if it is tried again).
      Possible improvement: "local_21" = local polynomial of degree 2 on the 21 nearest solver nodes, value and
      slope at the central node (Savitzky & Golay 1964, Anal. Chem. 36, 1627, for an uneven grid); the most
      faithful of the tests (C2 < 1 in 28/30, C3 < 1 outside the centre in 20/30). W = 21 is empirical.
      Decision on Paper I (keep method A, described as it is, or no smoothing) pending.
    - Built for RADIAL modes (l = 0): the Poisson path of rho' uses the Laplacian WITHOUT the term
      -l(l+1) Phi'/r^2 (line of rhop_by_method["Poisson"] and its derivative). For l > 0 add it there;
      the other formulas (p', Phi', xi_r, the Unno path of rho') are valid for any l.
"""
import numpy as np                                                  # arrays and maths
from scipy.interpolate import PchipInterpolator, UnivariateSpline   # background interpolation; smoothing spline
from config import RHOP_METHOD, SMOOTH_ALPHA                        # rho' path and smoothing stiffness (see config.py)


# Exponents (a, b, c) that make each variable dimensionless: v_norm = v * R^a * M^b * G^c.
# Definitions (Basu & Chaplin 2017, Asteroseismic Data Analysis, Princeton UP, Sect. 3.1.2, pp. 39-40, Eqs. 3.42-3.43;
# g0 and Phi' from Aerts, Christensen-Dalsgaard & Kurtz 2010, Eqs. 3.169, 3.171: Basu & Chaplin Eq. 3.43 prints
# Phi_hat = (G M / R) Phi, which is not dimensionless - a typo; the code uses R / (G M), as Aerts), with x = r/R:
# All 19 entries checked by dimensional analysis on 24-09-2026.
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
    for name, (exponent_R, exponent_M, exponent_G) in SCALES.items():    # each variable and its three exponents
        out[name + "_norm"] = variables[name] * R**exponent_R * M**exponent_M * G**exponent_G
    # Python note: SCALES.items() gives (key, value) pairs; the value is a tuple of 3 numbers, unpacked in the
    #   same line with brackets: name, (exponent_R, exponent_M, exponent_G)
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
        if isinstance(value, np.ndarray):        # only arrays (e.g. "_meta" is a dict and is skipped)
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
      Gamma1'  = p' (dGamma10/dr) / (dp0/dr)            path "p" of gamma1_prime.py (estimate: see that module), not in Unno

    Also used (no equation number needed):
      c2 = Gamma1 p / rho                               definition of the sound speed
      dPhi0/dr = g                                      g is the gradient of Phi0 (Phi0 = -G M_r/r only outside)
      d2g/dr2, dp'/dr, dxi_r/dr, drho'/dr               chain rule on the formulas above (NOT finite differences)
     c1, Vg, U (18.18, 18.19) the PCHIP curves of the solver; Mr, rho0, c2, p0 derived from them;
      _norm variables                                   Basu & Chaplin 2017 (see SCALES)
      dGamma10/dr, dA*/dr NUMERICAL: derivatives of the PCHIP of the model profile; dc2/dr analytic, from c2 = Gamma1 p0 / rho0;
    All the derivative formulas checked numerically on 24-09-2026 (max relative difference 1e-7 - 1e-5)
    and by hand on 05-10-2026.

    Where A* enters d(rho')/dr (RHOP_METHOD = "Unno"): directly (rho A* dy1), through
    drho0/dr (N2), and through dA*/dr (the derivative of the interpolated A*, which
    amplifies any spike of A*). The Poisson path does not use A*, but it needs the second
    derivative of y4 (from the cubic spline of solve_bvp: coarser). See check_Astar.py.

    Parameters
    ----------
    model : dict
        Model dict from load_model.
    sol : scipy solve_bvp solution, or a Dedalus solution dressed as one (dedalus_functions.as_bvp_solution)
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
        x = np.asarray(x_grid, float)             # requested grid (usually the model grid)
    if x[0] < sol.x[0] or x[-1] > sol.x[-1]:
        raise ValueError("x_grid outside the support of the solution")
    R = model["Rstar"]                            # stellar radius, cm
    M = model["Mstar"]                            # stellar mass, g
    G = model["const"]["G"]                       # the G of the model (see the loaders)
    r = x * R                                     # radius of every node, cm

    # --- Eigenfunctions and their derivatives in r ---
    y1, y2, y3, y4 = sol.sol(x)                                    # the 4 eigenfunctions on x
    dy1_dr, dy2_dr, dy3_dr, dy4_dr = sol.sol(x, 1) / R             # sol.sol(x, 1) = first derivative in x; / R turns it into d/dr
    # Python note: the 2nd argument of sol.sol is the ORDER of the derivative (0 = the function, 1 = first, 2 = second)
    d2y4_dr2 = sol.sol(x, 2)[3] / R**2                             # second derivative of y4 (cubic spline -> piecewise linear: coarser)

    # --- Background: the SAME star as the solver between model nodes ---
    #   build_bvp (solver_bvp_functions) interpolates c1, Vg, U, A* with PCHIP in x. The same curves are used here,
    #   and rho0, Mr, g0, c2, p0 are DERIVED from them (Unno 18.18, 18.19), so the eigenfunction and the terms see
    #   ONE background. Until 08-11-2026 rho0, p0, Mr, c2 were interpolated on their own: between model nodes the
    #   c1, Vg, U they implied differed from the solver's by up to ~1e-2 near the centre, and the linear equations
    #   failed there (coefficient_consistency.py). At the model nodes the curves return the model values.
    def model_profile_interpolator(name):
        """PCHIP curve of the model variable `name` over x = r/R (model["x"]), the same as build_bvp."""
        return PchipInterpolator(model["x"], model[name])
    # Python note: PchipInterpolator(...) returns a FUNCTION: calling it at x gives the interpolated values,
    #   and its .derivative() returns ANOTHER function: the derivative of the same curve (d/dx; / R gives d/dr)

    c1 = model_profile_interpolator("c1")(x)                       # Unno c1 (18.19), the solver's curve
    Vg = model_profile_interpolator("Vg")(x)                       # Unno Vg (18.18), the solver's curve
    U = model_profile_interpolator("U")(x)                         # Unno U (18.18), the solver's curve
    As_curve = model_profile_interpolator("As")                    # PCHIP curve of A*, built ONCE: A* and dA*/dr from the SAME curve
    As = As_curve(x)                                               # A* (CESAM: the original data of the file; MESA/GYRE: r N2/g from the loader)
    dAs_dr = As_curve.derivative()(x) / R                          # NUMERICAL: derivative of the PCHIP of A*; it amplifies any spike
    Gamma10_curve = model_profile_interpolator("Gamma10")          # PCHIP curve of Gamma1, built ONCE
    Gamma10 = Gamma10_curve(x)                                     # first adiabatic exponent
    # Physical ceiling of Gamma1: 5/3 ~ 1.667 (ideal gas); 1.8 leaves margin for the interpolation
    if not np.all((Gamma10 > 1) & (Gamma10 < 1.8 + 1e-6)):
        raise ValueError(f"interpolated Gamma1 out of range: [{Gamma10.min():.4f}, {Gamma10.max():.4f}]")
    dGamma10_dr = Gamma10_curve.derivative()(x) / R                # NUMERICAL: derivative of the same curve of Gamma1 (can be noisy)
    T0 = model_profile_interpolator("T0")(x)                       # temperature, K: not in the formulas below, interpolated on its own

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
    dc2_dr = c2 * (dGamma10_dr / Gamma10 + dp0_dr / p0 - drho0_dr / rho0)   # ANALYTIC: derivative of c2 = Gamma1 p0 / rho0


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
                                                        + g0 * d2y4_dr2 + dy4_dr * dg0_dr + y4 * d2g0_dr2)}
    # Python note: a dict used as a "menu": both paths are computed, and rhop_by_method[rhop_method] picks one below

    # Gamma1' = Eulerian perturbation of Gamma1 (at fixed r, like p' and rho'), dimensionless.
    #   Why: if Gamma1 is not frozen, Gamma1 = Gamma10 + Am*Y00*Gamma1', and the Energy equation
    #        gains two 2nd-order terms (TermEXI, TermEXII), used only in the *_Gamma1p variants (config.VARIANTS).
    #   How (estimate, path "p" of gamma1_prime.py):
    #         #     adiabatic oscillation:  delta Gamma1 = (dGamma1/dlnp)_{s,X} * delta p / p0   (Lagrangian)
    #     the EOS derivative (dGamma1/dlnp)_{s,X} is NOT in the model files, so it is replaced by the
    #     slope of the equilibrium profile, dGamma10/dlnp0 = (dGamma10/dr) / (dlnp0/dr); then
    #     Eulerian = Lagrangian - xi_r * dGamma10/dr, and the xi_r parts cancel, leaving:
    #         Gamma1' = p' * (dGamma10/dr) / (dp0/dr)
    #   Ingredients: p' (Unno 18.6, above) | dGamma10_dr (NUMERICAL, the only possible source of noise)
    #                | dp0_dr = -rho0 g0 (analytic, never 0 on the grid -> no safe division needed).
    #   Validity: exact only where the star is isentropic with uniform composition (N^2 = 0,
    #   nabla = nabla_ad). In superadiabatic ionization layers it is an ORDER-OF-MAGNITUDE estimate
    #   (see the docstring of gamma1_prime.py).
    Gamma1p = pp * dGamma10_dr / dp0_dr                                # Gamma1' = p' (dGamma10/dr)/(dp0/dr), path "p"

    out = dict(
        x=x, r=r,
        rho0=rho0, p0=p0, T0=T0, g0=g0, Mr=Mr, c2=c2, brunt2=brunt2, Gamma10=Gamma10, As=As,
        U=U, Vg=Vg, c1=c1,                                               # the solver's curves (Unno 18.18, 18.19)
        dp0_dr=dp0_dr, drho0_dr=drho0_dr, dg0_dr=dg0_dr, d2g0_dr2=d2g0_dr2, dphi0_dr=g0,
        y1=y1, y2=y2, y3=y3, y4=y4,
        dy1_dr=dy1_dr, dy2_dr=dy2_dr, dy3_dr=dy3_dr, dy4_dr=dy4_dr, d2y4_dr2=d2y4_dr2,
        pp=pp, dpp_dr=dpp_dr, phip=phip, dphip_dr=dphip_dr, xir=xir, dxir_dr=dxir_dr,
        dGamma10_dr=dGamma10_dr, Gamma1p=Gamma1p,                        # Gamma1' and its ingredient (Gamma1p used only in the *_Gamma1p variants)
        rhop=rhop_by_method[rhop_method], drhop_dr=drhop_dr_by_method[rhop_method],   # the chosen path
        rhop_unno=rhop_by_method["Unno"], drhop_dr_unno=drhop_dr_by_method["Unno"],   # both paths are always kept
        rhop_poisson=rhop_by_method["Poisson"], drhop_dr_poisson=drhop_dr_by_method["Poisson"],
    )
    # Python note: dict(name=value, ...) builds a dict whose keys are the names written before each "="
    out.update(dimensionless(out, R, M, G))                          # add all the _norm keys
    # Python note: out.update(other) adds (or overwrites) every entry of the dict "other" into out
    if x_grid is None:
        grid_name = "solver"
    else:
        grid_name = "model"
    out["_meta"] = dict(l=int(l), omega2=float(omega2), rhop_method=rhop_method,
                        grid=grid_name,
                        N=int(x.size), Rstar=float(R), Mstar=float(M), G=float(G))
    check_finite_1d(out)                                             # stop if anything is NaN, inf or badly shaped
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
    WARNING (24-09-2026): here the MAD is taken on the VALUES of q, so sigma measures the size
    of the SIGNAL (the shape of q along the star), not of the noise (~1000x larger in a test).
    With alpha ~ 3e-3 the spline can flatten real features of the envelope (ionization zones).
    Not used while SMOOTH_DRHOP = False. Other smoothings to explore: see To do in run_model.py.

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
    # Python note: dict(d) makes a SHALLOW copy: a new dict pointing to the same arrays. Safe here because
    #   no array is changed in place: the new drhop_dr is a NEW array assigned to the copy
    r = variables["r"]
    rho0 = variables["rho0"]
    drho0_dr = variables["drho0_dr"]
    rhop = variables["rhop"]
    meta = variables["_meta"]
    ln_r = np.log(r)                                # smooth in ln r: the grid is denser near the surface
    q = rhop / rho0                                 # rho'/rho0 is smoother than rho' itself
    sigma = 1.4826 * np.median(np.abs(q - np.median(q)))       # 1.4826 MAD of the values of q (see WARNING above)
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
