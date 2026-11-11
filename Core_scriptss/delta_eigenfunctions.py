"""
delta_eigenfunctions.py

Purpose:
    Nonlinear corrections of a mode: how much its frequency changes (delta omega2) and how much its
    shape changes (delta y1..y4) because of the 2nd-order terms of equations_functions.
    In simple words: a guitar string vibrates at its own frequency; put a small weight on it and the
    frequency changes a little. Here the "weight" are the nonlinear terms.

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

Author:
    Miriam

Created:
    2026-09-24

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

ATTENTION - WHAT delta omega2 MEANS (the convention |e^{i sigma t}| = 1 of equations_functions):
    The 2nd-order terms are products of two oscillations. A product of two oscillations at sigma
    does NOT oscillate at sigma: x = a cos(sigma t) gives x^2 = (a^2/2) (1 + cos 2 sigma t), a constant
    part and a part at 2 sigma, and NOTHING at sigma: projected in time on the mode over one period
    it gives EXACTLY 0. So at first order in Am the quadratic terms do not change the frequency at
    all (any star, any mode, any window). Here the time part is kept FIXED (|e^{i sigma t}| = 1,
    decision 09-10-2026): the product is treated as if it oscillated at sigma, and its projection
    gives a delta omega2 of FIRST order in the amplitude (proportional to Am). What this delta omega2
    IS: the quadratic forcing measured along the mode, in frequency units, a DIAGNOSTIC of the size
    of the nonlinear terms (the same information as the NL/L ratios, weighted by the mode), NOT the
    corrected frequency. The exact theory confirms it. The simplest example, an oscillator with a
    quadratic term, x'' + x + alpha x^2 = 0 (Landau & Lifshitz, Mechanics, par. 28, pp. 85-87): the
    quadratic term does NOT change the frequency at first order (omega^(1) = 0, p. 86); it changes at
    SECOND order, omega = 1 - (5/12) alpha^2 a^2 (Eq. 28.13 with omega_0 = 1, beta = 0).
    Test (24-09-2026, alpha = 1):
        amplitude a    exact shift     Landau-Lifshitz    projection with |e| = 1
          0.01          -4.2e-05         -4.2e-05             +5.0e-03
          0.03          -3.8e-04         -3.8e-04             +1.5e-02
          0.10          -4.5e-03         -4.2e-03             +4.9e-02
    So:
      - delta omega2 here is a very generous UPPER BOUND as a numerical fact (at small Am, Am >> Am^2),
        not a theorem (at delta Scuti amplitudes it can overestimate the effect by factors of
        hundreds), and its SIGN is not reliable;
      - "not detectable" conclusions are safe (not even the bound is seen); a "detectable" one
        cannot be claimed with this method;
      - it scales as Am, while the real shift scales as Am^2 (any extrapolation in Am inherits this);
      - the NL/L ratios, dominances and budgets are NOT affected (they measure the size of the
        quadratic terms against the linear ones).
    The real shift needs one order more (the 2nd-order response at 0 and 2 sigma, and the cubic
    terms): the amplitude equations of nonlinear pulsation theory (Dziembowski 1982; Buchler &
    Goupil 1984). Left for the future (decision 09-10-2026): the road map is in the To do.
    It also inherits the ATTENTION note on Y00 and Am of equations_functions (delta omega2 ~ Am Y00).
    And the projection needs a symmetric operator: valid for ADIABATIC oscillations only (with
    non-adiabatic effects the adjoint mode would be needed instead of xi).

Normalization:
    delta y1 = 0 at the LAST node of the solver grid (Newton), like y1 = 1 for the mode: not at x = 1
    for CESAM / GYRE (see the To do of solver_bvp_functions). If the modes are renormalized at x = 1,
    solve_newton_step must follow.

To do:
    - THE TEXT FIXES OF 06-11-2026 WERE LOST (found 08-11-2026; still pending on 11-11-2026). Redo:
      import line -> "from config import BVP_TOL" (BVP_MAXNODES unused, BVP_TOL imported twice); the
      Continuity line repeated in the docstring of delta_omega2_all; order window / l in the docstring
      of newton_step_motion (+ blank line before Returns); the old commented-out code in
      solve_newton_step (#fun, #x and the "Comment on 06-11-2026" block); trailing spaces. Then delete
      this bullet and write it in the History.
    - Van Hoolst 1996, A&A 308, 66 (single mode, shift ~ amplitude^2) was cited here but NOT found on
      11-11-2026: find it in ADS (author + year) or remove it from the road map (2) below.
    - "~100 times smaller than 1/T at high S/N" (comment above MISSIONS_T_DAYS): not verified; Kallinger
      et al. 2008 only state "at least 4 times smaller than the classical frequency resolution".
    - THE REAL FREQUENCY SHIFT (left for the future, decision 09-10-2026: the time part stays fixed).
      Road map, by cost, with what this module already has (nothing is thrown away):
      (1) 2nd order: the static response (omega2 -> 0) and the second harmonic (omega2 -> 4 omega0^2):
          two linear BVPs WITH source and WITHOUT the free parameter delta omega2 (the operator is
          not singular there): solve_newton_step with those two changes. Needs the time dependence
          of each quadratic term: cos*cos -> (1/2)(1 + cos 2 sigma t), sin*sin (velocities) ->
          (1/2)(1 - cos 2 sigma t), and the factor 1/2 that |e| = 1 drops. Result: the nonlinear
          distortion of the mode at O(Am^2) (the 2 nu harmonic, the asymmetry), which is observable.
          Trap: the 2:1 resonance (in delta Scuti P(3H)/P(F) ~ 0.52, so 2 sigma_F is close to
          sigma_3H): compare 2 omega_F with omega_3H (find_modes) before trusting the 2 sigma response.
      (2) 3rd order: omega_2 ~ Am^2 (Landau-Lifshitz par. 28 for the star): the solvability condition
          (this projection) applied to the sources at sigma: the CUBIC terms on xi_1 plus the
          quadratic ones on xi_1 * xi_2. The cubic terms do not exist in equations_functions.
          Simplest in Lagrangian form: r'' = -G m / r^2 - 4 pi r^2 dP/dm with P = P(rho, s(m)) and
          r = r0 (1 + zeta), expanded to 3rd order (no Poisson, no Eulerian-Lagrangian conversions).
      (3) External judge: MESA RSP (nonlinear radial hydrodynamics, Smolec & Moskalik 2008; Paxton et
          al. 2019) on the same model: P_NL(amplitude) with no perturbation theory. Built for large
          amplitudes (Cepheids, RR Lyrae); a tiny shift ~Am^2 may be lost in its numerical noise.
    - The four pieces of delta_omega2_all are a bookkeeping (see its docstring); only the total and
      the split BY EQUATION of origin are checked (check_delta_by_equation.py, 09-10-2026).
    - detectability uses a one-line "yes" if ... else "no" (ternary): write it as if / else, as in
      the rest of the project (load_GYRE, 15-09-2026).

References (checked 11-11-2026: [V] = read in the source; [B] = bibliographic data only):
    Landau & Lifshitz 1976, Mechanics, 3rd ed., par. 28, pp. 85-87, Eq. 28.13   [V] (edition not seen)
    Chandrasekhar 1964, ApJ 139, 664: p. 666, Eqs. 17-18 (self-adjoint); p. 671, Eq. 47 (radial)   [V]
    Unno et al. 1989, Nonradial Oscillations of Stars, 2nd ed., 18.14-18.17, 18.15 (dy2)          [V]
    Aerts, Christensen-Dalsgaard & Kurtz 2010, Asteroseismology, Springer:
        p. 352 (Rayleigh, width 1/T); p. 353 (1/T - 1.5/T and 2.5/T, after Loumos & Deeming)      [V]
    Loumos & Deeming 1978, Ap&SS 56, 285 (resolution ~1.5/T, abstract)                           [V]
    Kallinger, Reegen & Weiss 2008, A&A 481, 571 (frequency ERROR, not resolution: Eqs. 3-4, 7)  [V]
    Montgomery & O'Donoghue 1999, DSSN 13, 28 (sigma(f) = sqrt(6/N) sigma/(pi T a), as quoted in
        Kallinger et al. 2008, Eq. 3)                                         [B] volume/page not verified
    Kierzenka & Shampine 2001, ACM TOMS 27, 299 (the algorithm of solve_bvp)                    [B]
    Nonlinear theory (the real shift; see the To do):
    Dziembowski 1982, Acta Astron. 32, 147 (Nonlinear mode coupling I: 2nd-order theory of the
        coherent coupling of modes NEAR RESONANCE)                                              [V]
    Buchler & Goupil 1984, ApJ 279, 394-400 (amplitude equations: the formalism; radial modes)  [V]
    Van Hoolst 1994, A&A 286, 879-889 (coupled-mode equations with the linear isentropic
        eigenfunctions)                                                       [B] content from a later paper
    Stellingwerf 1974, ApJ 192, 139 (relaxation: strictly periodic nonlinear solutions)          [B]
    Smolec & Moskalik 2008, Acta Astron. 58, 193 (convective radial hydrocodes)                  [B]
    Paxton et al. 2019, ApJS 243, 10 (MESA: the RSP module)                                     [B]
    Not used: Nowakowski & Dziembowski 2003, Ap&SS 284, 273: their measure |xi_H k_r| is for
        NONRADIAL modes and vanishes for l = 0 (xi_H = 0); it is NOT comparable with NL/L.
    Removed 11-11-2026: Lynden-Bell & Ostriker 1967 (rotating bodies; Chandrasekhar 1964 is enough
        for a non-rotating star); Van Hoolst 1996 (not found: see To do).

Depends on:
    numpy, scipy (solve_bvp, cumulative_trapezoid, PchipInterpolator), config (BVP_TOL),
    solver_bvp_functions (build_bvp).

Used by:
    run_model.py (STEP 8), check_newton_dedalus.py, window_sensitivity_delta.py,
    check_delta_by_equation.py, unit_tests.py (sum_nonlinear, delta_nu_uHz, detectability).

History:
    2026-09-24  written and checked (synthetic star; Landau-Lifshitz test of the ATTENTION note).
    2026-10-06  reviewed function by function (check_delta_unchanged.py on a real model, F and 1H,
                the four variants: every delta omega2 IDENTICAL; delta y equal to 1e-12):
                - "Motion" -> "Momentum" in the texts (function names kept: run_model uses them);
                - NONLINEAR_TERMS + sum_nonlinear replace the sums copied in 3 functions (and the
                  hand-written .get for the excluded terms: a new term in TERMS_EXCLUDE no longer
                  breaks it);
                - solve_newton_step: one Newton machinery instead of two copies;
                - newton_step_all: S4 = 4 pi N_E / (Gamma1 p0 g0) (same as U N_E / (Gamma1 p0 rho0 x),
                  without U and M_r); every source derived again in its docstring;
                - long names, Python notes, the deduction of every formula in the docstrings
                  (projection step by step, Fredholm, integration by parts, Unno sources).
    2026-10-09  review (decision of the day: the time part stays FIXED, |e^{i sigma t}| = 1; the real
                shift is left for the future, road map in the To do):
                - ATTENTION note: at first order in Am the shift of the quadratic terms is exactly 0;
                  delta omega2 is a DIAGNOSTIC; "upper bound" is a numerical fact, not a theorem;
                - the four pieces of delta_omega2_all are a bookkeeping, not a unique physical split
                  (docstring); the split BY EQUATION is unique and checked: check_delta_by_equation.py
                  (projection = Newton for each equation alone, F and 1H, relative diff 2e-4 - 1e-2,
                  absolute 2e-5 - 5e-5; the three parts add up to the total exactly);
                - References: nonlinear theory and hydrocodes added;
                - delta_omega2_motion uses sum_nonlinear (same result); duplicated Newton banner removed.
    2026-10-13  delta_omega2_all docstring: "xi fixed" is not an approximation (the delta xi part
                projects to 0 by symmetry; Newton, which keeps it, agrees).
    2026-10-29  NEWTON_MAXNODES = 100000 (cap of the Newton solve_bvp) and a stop for non-finite sources
                (M1.5 z0.0271, STEP 8: hours of mesh refinement).
    2026-11-06  review on the synthetic n = 3 polytrope (F and 1H, Am = 0.002, window 0.001-0.9999):
                projection = Newton to 1e-5 (Momentum) and 6e-5 (three equations); floor test -omega2 to
                6e-10 (signal / floor 3e6); delta omega2 exactly proportional to Am; the examples of
                delta_nu_uHz and of the resolutions (TESS 1.07, Kepler 0.0198 microHz) reproduced.
                BUG FIXED: the stop for non-finite sources never ran: PchipInterpolator raises ValueError
                on a NaN BEFORE it (scipy 1.18 checks y), so a NaN in the NL terms crashed STEP 8. The
                check now looks at the array `sources` at the start of solve_newton_step (same result
                for every finite source).
    2026-11-08  review: Author, Created, Input, Output, How to run; unit_tests.py in Used by. Physics
                re-derived (projection, corrections of rho' and p', integration by parts, Newton sources)
                and the examples recomputed (nu = 113.24 microHz, delta nu = 0.00566 microHz; TESS 1.072,
                Kepler 0.0198 microHz): no change. Found: the text fixes of 06-11 are NOT in the code (To do).
    2026-11-11  header: references checked in the sources (see References). The 2.5/T criterion is NOT
                in Kallinger et al. 2008 (they use 1/T and 3/T): it is Loumos & Deeming 1978 as reported
                by Aerts et al. 2010, p. 353; Rayleigh 1/T is p. 352. Chandrasekhar 1964 page found
                (p. 666). Nowakowski & Dziembowski 2003 and Lynden-Bell & Ostriker 1967 removed; Van
                Hoolst 1996 not found. 
Last check: 11-11-2026
"""
import numpy as np                                           # arrays and maths
from scipy.integrate import solve_bvp, cumulative_trapezoid  # the Newton problem; cumulative integrals
from scipy.interpolate import PchipInterpolator              # sources as smooth functions of x
from config import BVP_TOL, BVP_MAXNODES, BVP_TOL            # the same solver settings as the modes
from solver_bvp_functions import build_bvp                   # the linear Unno equations and their BCs

# The 2nd-order (NL) terms of each equation, dimensionless (names from equations_functions).
# A term may be missing from a dict: the excluded_terms variants drop the noisy d(rho')/dr terms
# (config.TERMS_EXCLUDE), and EXId, EXIId only exist in the *_Gamma1p variants. Missing terms count as 0.
NONLINEAR_TERMS = {
    "Continuity": ("TermCVd", "TermCVId", "TermCVIId"),
    "Momentum":   ("TermMIId", "TermMIIId", "TermMVIId"),
    "Energy":     ("TermEIId", "TermEIVd", "TermEVd", "TermEVIId", "TermEIXd", "TermEXd",
                   "TermEXId", "TermEXIId"),
}
NEWTON_MAXNODES = 100000      # cap of the Newton solve_bvp: a correction that does not converge fails in minutes, not hours
# ----------------------------------------------------------------
def sum_nonlinear(terms, equation):
    """
    Node-by-node sum of the NL terms of `equation` that are present in `terms` (missing ones count as 0).
    Example: sum_nonlinear(terms_momentum, "Momentum") = TermMIId + TermMIIId + TermMVIId.
    """
    total = 0.0
    for name in NONLINEAR_TERMS[equation]:
        if name in terms:
            total = total + terms[name]          # 0.0 + array = the array: the first term starts the sum
    return total
# ----------------------------------------------------------------

# ============================================================
# Projection (only Momentum)
# ============================================================

# ----------------------------------------------------------------
def delta_omega2_motion(variables, terms, window, full_inertia=True):
    """
    delta omega2 by projection, with the NL terms of Momentum only (first-order perturbation theory).

    The idea, step by step (dimensionless, x = r/R; the terms of equations_functions, all on one side):
        Momentum equation:    MId + L + NL = 0,  MId = omega2 rho0 xi,  L = MIVd + MVd + MVId (linear
                              forces: pressure and gravity), NL = MIId + MIIId + MVIId (2nd order)
        the linear mode:      omega2 rho0 xi + L(xi) = 0                         (what solve_bvp solved)
        with the NL terms:    (omega2 + delta omega2) rho0 (xi + delta xi) + L(xi + delta xi) + NL = 0
        to first order:       delta omega2 rho0 xi + [omega2 rho0 delta xi + L(delta xi)] + NL = 0
        multiply by xi x^2 and integrate over the star: the bracket gives EXACTLY 0, because the
        adiabatic oscillation operator is symmetric (Hermitian; Chandrasekhar 1964; Lynden-Bell &
        Ostriker 1967) -> the change of shape delta xi is never needed. What is left:
            delta omega2 = - integral(xi NL x^2 dx) / integral(rho0 xi^2 x^2 dx)
    Numerator: how much the NL terms push IN THE DIRECTION IN WHICH THE MODE MOVES (where xi is small,
    the push barely counts), like pushing a swing. Sign: NL against xi (xi NL < 0) -> delta omega2 > 0,
    a "stiffer spring". Denominator: the inertia of the mode (as mode_inertia, without 4 pi and units).
    x^2: the volume weight (dV = 4 pi r^2 dr; the 4 pi cancels).
    See the ATTENTION note of the module: with |e^{i sigma t}| = 1 this is an UPPER BOUND.

    The floor test of run_model: it passes the LINEAR forces -L as if they were NL. Since -L = omega2
    rho0 xi node by node, the result must be exactly -omega2; the deviation is the numerical floor of
    the method (signal/floor >> 1 -> delta omega2 is above the numerical noise). The identity holds node
    by node, so numerator and denominator must use the SAME window: full_inertia=False.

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
    xir_norm = variables["xir_norm"]                                             # xi_r / R
    rho0_norm = variables["rho0_norm"]                                           # rho0 R^3 / M
    in_window = (x >= window[0]) & (x <= window[1])
    nonlinear_force = sum_nonlinear(terms, "Momentum")                  # TermMIId + TermMIIId + TermMVIId

    push_along_mode = xir_norm * nonlinear_force * x**2                 # integrand of the numerator
    inertia_density = rho0_norm * xir_norm**2 * x**2                    # integrand of the denominator
    numerator = np.trapezoid(push_along_mode[in_window], x[in_window])
    if full_inertia:
        inertia = np.trapezoid(inertia_density, x)                      # the whole mode
    else:
        inertia = np.trapezoid(inertia_density[in_window], x[in_window])   # only the window (floor test)
    return -numerator / inertia
# ----------------------------------------------------------------


# ----------------------------------------------------------------
def delta_nu_uHz(delta_omega2, omega2, sigmadyn):
    """
    delta omega2 (dimensionless) -> change of the cyclic frequency delta nu, in microHz.

    Step by step:
      sigma = sqrt(omega2) * sigmadyn                  angular frequency of the mode, rad/s
                                                       (sigmadyn = sqrt(G M / R^3): omega2 is in units of G M / R^3)
      delta sigma = sigma * delta omega2 / (2 omega2)  the derivative of a square root: the relative change
                                                       of sigma is HALF the relative change of omega2
      delta nu = delta sigma / (2 pi)                  rad/s -> Hz (cycles per second); x 1e6 -> microHz
    First order in delta omega2, like the whole module (the exact sqrt(omega2 + delta omega2) differs at
    second order, ~(delta omega2 / omega2)^2: no gain in precision).

    Example: sigmadyn = 2.25e-4 rad/s (2 Msun, 2.5 Rsun), omega2 = 10 -> nu = 113 microHz;
             delta omega2 = 1e-3 -> delta nu = 0.0057 microHz.

    Parameters
    ----------
    delta_omega2 : float
        Change of omega2, dimensionless (from the projection or Newton).
    omega2 : float
        omega2 of the linear mode, dimensionless.
    sigmadyn : float
        sqrt(G M / R^3), rad/s (model["sigmadyn"]).

    Returns
    -------
    float
        delta nu, microHz (same sign as delta omega2).
    """
    sigma = np.sqrt(omega2) * sigmadyn                       # angular frequency of the mode, rad/s
    delta_sigma = sigma * delta_omega2 / (2 * omega2)        # its change, rad/s
    delta_nu = delta_sigma / (2 * np.pi)                     # change of the cyclic frequency, Hz
    return float(delta_nu * 1e6)                             # microHz
    # Python note: float(...) turns a numpy number into a plain Python number (cleaner to print and save)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
# Frequency RESOLUTION delta nu_min = k / T (T = length of the observation): the longer you observe,
# the narrower each peak of the Fourier spectrum (width ~1/T), and the closer two frequencies can be
# and still be told apart.
#   k = 1    Rayleigh criterion: width of the sinc peak ~1/T (Aerts et al. 2010, p. 352)
#   k = 1.5  Loumos & Deeming (1978): two peaks separated, but not always at the true frequencies
#   k = 2.5  conservative (used in run_model): beyond 2.5/T the peaks no longer shift each other
#            (Loumos & Deeming 1978, as reported by Aerts et al. 2010, p. 353)
# It is a criterion of RESOLUTION (separating two peaks); the PRECISION with which the frequency of a
# known peak is measured is much better (Montgomery & O'Donoghue 1999: ~sqrt(6) sigma_noise /
# (pi sqrt(N) A T), it can be ~100 times smaller than 1/T at high S/N). Here there are no two peaks
# (the star oscillates at ONE frequency, the corrected one): the resolution is a CONSERVATIVE proxy.
# Example (k = 2.5): TESS 1 sector -> 1.07 microHz; Kepler 4 yr -> 0.0198 microHz.
MISSIONS_T_DAYS = {
    "CoRoT short run (25 d)":  25,
    "CoRoT long run (150 d)":  150,
    "Kepler 1 quarter (90 d)": 90,
    "Kepler 4 yr":             4 * 365,
    "TESS 1 sector (27 d)":    27,
    "TESS CVZ (351 d)":        351,
    "PLATO 2 yr":              2 * 365,
}

# ----------------------------------------------------------------
def detectability(dnu_uHz, k=1.0):
    """
    Text table: |delta nu| against the resolution k/T of each mission. "yes" if |delta nu| > k/T.
    Remember the ATTENTION note of the module: delta nu is an upper bound, so a "no" is safe and a
    "yes" is not a claim.

    Parameters
    ----------
    dnu_uHz : float
        Change of frequency, microHz (output of delta_nu_uHz). Only its size matters.
    k : float, optional
        Factor of the resolution criterion k / T (see MISSIONS_T_DAYS). Default 1 (Rayleigh);
        run_model uses 2.5.

    Returns
    -------
    str
        The table, one line per mission (for print or file).
    """
    lines = [f"|dnu| = {abs(dnu_uHz):.4f} uHz   (resolution = {k:g}/T)",
             f"  {'mission':24s} {'res (uHz)':>10s}  detectable"]
    for mission, T_days in MISSIONS_T_DAYS.items():
        resolution_uHz = k / (T_days * 86400) * 1e6          # k / T, with T from days to seconds; Hz -> microHz
        detectable = "yes" if abs(dnu_uHz) > resolution_uHz else "no"
        lines.append(f"  {mission:24s} {resolution_uHz:10.4f}  {detectable}")
    return "\n".join(lines)
# ----------------------------------------------------------------

# ============================================================
# Newton: linearization of the full system
# ============================================================

def solve_newton_step(model, sol, sources, l=0):
    """
    The machinery shared by newton_step_motion and newton_step_all: solves the LINEAR boundary value
    problem for the corrections of a mode,
        d(delta y)/dx = A delta y  +  (dA/d omega2) y0 delta omega2  +  S(x)
                        (a)            (b)                               (c)
    (a) the Unno equations of build_bvp applied to the correction (they are linear in y);
    (b) how the equations change when omega2 changes a little: finite difference with omega2_step = 1e-6 omega2
        (exact for l = 0: omega2 only appears in dy2, in c1 omega2 y1, linear);
    (c) the source: the NL terms, already placed in the rows dy1..dy4 by the caller.
    Unknowns: delta y1..y4 (functions) and delta omega2 (the parameter p[0] of solve_bvp).
    BCs: those of build_bvp, linearized (bc(delta y) - bc(0): without the constant -1 of the
    normalization; plus the omega2 part, by finite difference), and the normalization replaced by
    delta y1(R) = 0 ("do not change the surface amplitude", at the LAST node, like the mode).
    4 ODEs + 1 unknown parameter = 5 conditions.

    Why delta omega2 equals the projection: the linear operator has a "hole" (the mode itself solves
    it), so the problem has a solution ONLY for the delta omega2 that makes the source orthogonal to
    the mode (Fredholm alternative), and that value is the projection formula. solve_bvp finds it
    blindly: the agreement of the two methods is a real test. delta y1(R) = 0 fixes the free multiple
    of the mode that could otherwise be added to delta y.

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

    Returns
    -------
    dict(delta_omega2, delta_y (4, N) on sol.x, success, message)
    """
    #fun, bc, _ = build_bvp(model, l)                         # the linear equations and BCs of the modes
    #x = sol.x
    x = sol.x
    # a source with NaN or inf: PchipInterpolator below would stop with ValueError (and solve_bvp, without that
    # check, refines the mesh up to max_nodes for hours): stop here instead, Newton is only a diagnostic
    # (seen 29-10-2026, M1.5 z0.0271, STEP 8)
    if not np.all(np.isfinite(sources)):
        return dict(delta_omega2=np.nan, delta_y=np.full((4, x.size), np.nan),
                    success=False, message="non-finite source (NaN or inf in the NL terms)")

    fun, bc, _ = build_bvp(model, l)                         # the linear equations and BCs of the modes
    omega2_mode = float(sol.p[0])                        # omega0^2 of the mode
    p_mode = np.array([omega2_mode])                     # in the form solve_bvp uses for parameters
    omega2_step = 1e-6 * omega2_mode                               # step of the finite difference in omega2
    zeros_at_boundary = np.zeros(4)

    source_functions = []                                # each row of the source as a smooth function of x
    for row in sources:
        source_functions.append(PchipInterpolator(x, row))
    # Python note: solve_bvp also evaluates the equations BETWEEN the nodes (and may add nodes), so the
    #   source must be a function of x, not an array: PCHIP turns each row into one

    def equations_delta(x_points, delta_y, p):
        """The linearized equations (a) + (b) + (c), at the points where solve_bvp asks."""
        y_mode = sol.sol(x_points)                                                        # the linear mode there
        equations_change_per_omega2 = (fun(x_points, y_mode, p_mode + omega2_step) - fun(x_points, y_mode, p_mode)) / omega2_step   # (b)
        source_rows = []
        for source in source_functions:
            source_rows.append(source(x_points))
        return fun(x_points, delta_y, p_mode) + equations_change_per_omega2 * p[0] + np.vstack(source_rows)   # p[0] = delta omega2

    y_centre = sol.y[:, 0]                                                                # the mode at the centre
    y_surface = sol.y[:, -1]                                                              # the mode at the last node
    boundary_change_per_omega2 = (bc(y_centre, y_surface, p_mode + omega2_step) - bc(y_centre, y_surface, p_mode)) / omega2_step   # how the BCs change with omega2

    def boundary_conditions_delta(delta_y_centre, delta_y_surface, p):
        """The BCs for the correction: the part linear in delta y + the omega2 part; normalization -> delta y1(R) = 0."""
        residuals = (bc(delta_y_centre, delta_y_surface, p_mode) - bc(zeros_at_boundary, zeros_at_boundary, p_mode)
                     + boundary_change_per_omega2 * p[0])
        residuals[4] = delta_y_surface[0]                                                 # replaces y1(R) - 1
        return residuals
    
    # Comment on 06-11-2026
    # a source with NaN or inf makes solve_bvp refine the mesh up to max_nodes without ever converging
    # (hours): stop here instead, Newton is only a diagnostic (seen 29-10-2026, M1.5 z0.0271, STEP 8)
    # for source in source_functions:
    #    if not np.all(np.isfinite(source(x))):
    #        return dict(delta_omega2=np.nan, delta_y=np.full((4, x.size), np.nan),
    #                    success=False, message="non-finite source (NaN or inf in the NL terms)")

    solution = solve_bvp(equations_delta, boundary_conditions_delta, x, np.zeros((4, x.size)),
                         p=np.array([0.0]),                                               # guess: no correction
                         tol=BVP_TOL, max_nodes=NEWTON_MAXNODES, verbose=0)
    return dict(delta_omega2=float(solution.p[0]), delta_y=solution.sol(x),
                success=bool(solution.success), message=solution.message)

# ----------------------------------------------------------------
def newton_step_motion(model, sol, variables, terms, window, l=0):
    """
    One Newton step with source = the NL terms of Momentum: delta y and delta omega2 (see solve_newton_step).

    Where the source goes: Momentum is omega2 rho0 xi - dp'/dx - rho0 dPhi'/dx - rho' g + NL = 0, so the
    NL terms act as an extra pressure gradient. dp'/dx enters the Unno system through
    y2 = (p'/rho0 + Phi')/(g x):  dy2/dx = dp'/dx / (rho0 g x) + ...   ->   S2 = N_M / (rho0 g0 x),
    only in the row of dy2 (Unno 18.15).
    Test: its delta omega2 must equal delta_omega2_motion (same source, same physics).
    See the ATTENTION note of the module: with |e^{i sigma t}| = 1 this is an UPPER BOUND.

    Parameters
    ----------
    model : dict
        The model (load_model).
    sol : solve_bvp solution
        The linear mode.
    variables : dict
        solver_grid_variables on the SOLVER grid (the same points as sol.x).
    terms : dict
        DIMENSIONLESS terms of Momentum on that grid (build_terms_for_equation(...)[1]).
    l : int, optional
        Degree (only l = 0 is exact: see solve_newton_step).
    window : tuple of float
        (x_low, x_high): the sources are integrated / switched on only here. run_model passes XLIM,
        the same window as the whole analysis (decision 06-10-2026). No default on purpose: the
        window must always come from outside, never a hidden value.
    Returns
    -------
    dict(delta_omega2, delta_y (4, N) on sol.x, success, message)
    """
    if not (variables["_meta"]["grid"] == "solver" and variables["x"].size == sol.x.size):
        raise ValueError("variables must be on the solver grid (the same points as sol.x)")
    x = variables["x"]
    in_window = (x >= window[0]) & (x <= window[1])
    nonlinear_force = sum_nonlinear(terms, "Momentum")
    sources = np.zeros((4, x.size))                                       # one row per equation (dy1..dy4)
    sources[1] = np.where(in_window, nonlinear_force / (variables["rho0_norm"] * variables["g0_norm"] * x), 0.0)   # only dy2
    return solve_newton_step(model, sol, sources, l)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def delta_omega2_all(variables, terms_continuity, terms_momentum, terms_energy, window):
    """
    delta omega2 by projection with the three equations, split into four pieces.

    The physical idea: only Momentum has forces (F = m a). The NL terms of Continuity and Energy do
    not push the gas: they CORRECT the perturbed density and pressure, and THOSE corrections push.
    Each link, keeping only the part produced by the NL terms (xi fixed; checked against the terms of
    equations_functions). This is NOT an approximation: the changes of rho', p' and Phi' caused by
    delta xi are the linear operator applied to delta xi, and their projection on the mode is exactly 0
    (the operator is symmetric, as in delta_omega2_motion). Newton (newton_step_all) solves everything
    at once, delta xi included, and gives the same delta omega2.
      Continuity  CI + div(rho0 xi) + N_C = 0, CI = rho'      ->  delta rho' = -N_C
      Continuity  CI + div(rho0 xi) + N_C = 0, CI = rho'      ->  delta rho' = -N_C
      Energy      rho0 p' - Gamma1 p0 rho' + (xi terms) + N_E = 0
                                                              ->  delta p' = c^2 delta rho' - N_E / rho0
                                                                           = -c^2 (N_C + N_E / (Gamma1 p0))
                                                                  (c^2 = Gamma1 p0 / rho0)
      Poisson     (l = 0, G = 1)  d(delta Phi')/dx = delta M(x) / x^2,
                  delta M(x) = integral from 0 to x of 4 pi delta rho' x^2 dx (only the mass INSIDE pulls)
      Momentum    MIVd = -dp'/dx, MVd = -rho0 dPhi'/dx, MVId = -rho' g, with the corrections:
                  N_total = N_M - d(delta p')/dx - rho0 d(delta Phi')/dx - delta rho' g
                            motion  pressure       gravity               density
    Projection (as in delta_omega2_motion; numerator in the window, full inertia):
        delta omega2 = - integral(xi N_total x^2 dx) / integral(rho0 xi^2 x^2 dx)
    split into four pieces: a BOOKKEEPING of the projection, not a unique physical split (another
    form of the equations, or another integration by parts, shares the total differently; Newton has
    no equivalent pieces). Only the total, and the motion piece (= delta_omega2_motion), are checked
    against Newton. The split BY EQUATION OF ORIGIN is unique and checkable (check_delta_by_equation.py,
    09-10-2026: projection = Newton for each equation alone, F and 1H).

    The pressure piece: d(delta p')/dx would be noisy (delta p' already has derivatives inside). It is
    integrated by parts, moving the derivative onto the smooth xi:
        -integral(xi x^2 d(delta p')/dx dx) = integral(delta p' (x^2 dxi/dx + 2 x xi) dx)
    WITHOUT boundary term: the source is switched off outside the window (delta p' = 0 there), and
    Newton does the same, which is why both agree. Physically, switching it off abruptly at the window
    edges is like two artificial "cut forces" there: one more reason why the window matters.
    The gravity piece is also projected only inside the window: beyond it, delta M still pulls, but
    rho0 is tiny there (beyond X_CUT_SUP = 0.9999, the outer edge of XLIM).
    See the ATTENTION note of the module: with |e^{i sigma t}| = 1 this is an UPPER BOUND.

    Parameters
    ----------
    variables : dict
        solver_grid_variables output (uses x, xir_norm, dxir_dr_norm, rho0_norm, g0_norm, Gamma10, p0_norm).
    terms_continuity, terms_momentum, terms_energy : dict
        DIMENSIONLESS terms of Continuity, Momentum and Energy (missing NL terms count as 0: see
        NONLINEAR_TERMS; an empty dict switches that equation off).
    window : tuple of float
        (x_low, x_high): the sources are integrated / switched on only here. run_model passes XLIM,
        the same window as the whole analysis (decision 06-10-2026). No default on purpose: the
        window must always come from outside, never a hidden value.
    Returns
    -------
    dict(motion, pressure, gravity, density, total)
        The four pieces of delta omega2 (dimensionless) and their sum.
    """
    x = variables["x"]
    xir_norm = variables["xir_norm"]
    dxir_dx_norm = variables["dxir_dr_norm"]                       # d(xi_r/R)/dx
    rho0_norm = variables["rho0_norm"]
    g0_norm = variables["g0_norm"]
    Gamma1_p0 = variables["Gamma10"] * variables["p0_norm"]                # Gamma1 p0
    sound_speed2 = Gamma1_p0 / rho0_norm                   # c^2 = Gamma1 p0 / rho0
    in_window = (x >= window[0]) & (x <= window[1])
    inertia = np.trapezoid(rho0_norm * xir_norm**2 * x**2, x)        # the whole mode

    def project_on_mode(force):
        """Projection of a force on the mode: -integral(xi force x^2 dx) / inertia, numerator in the window."""
        return -np.trapezoid((xir_norm * force * x**2)[in_window], x[in_window]) / inertia

    # the NL terms of each equation
    nonlinear_M = sum_nonlinear(terms_momentum, "Momentum")
    nonlinear_C = sum_nonlinear(terms_continuity, "Continuity")
    nonlinear_E = sum_nonlinear(terms_energy, "Energy")

    # the corrections of rho', p' and dPhi'/dx
    delta_rhop = -nonlinear_C                                            # Continuity
    delta_pp = -sound_speed2 * (nonlinear_C + nonlinear_E / Gamma1_p0)   # Energy (adiabatic)
    delta_rhop_in_window = np.where(in_window, delta_rhop, 0.0)         # the source is 0 outside the window
    delta_mass = cumulative_trapezoid(4 * np.pi * delta_rhop_in_window * x**2, x, initial=0.0)   # extra mass inside x
    delta_dphi_dx = delta_mass / x**2                                    # Poisson, l = 0 (NaN if x = 0: outside the window, never used)

    # pressure piece, integrated by parts (no boundary term: delta p' = 0 outside the window)
    pressure_integrand = delta_pp * (x**2 * dxir_dx_norm + 2 * x * xir_norm)
    pressure = -np.trapezoid(pressure_integrand[in_window], x[in_window]) / inertia

    pieces = dict(motion=project_on_mode(nonlinear_M),
                  pressure=pressure,
                  gravity=project_on_mode(-rho0_norm * delta_dphi_dx),
                  density=project_on_mode(-delta_rhop * g0_norm))
    pieces["total"] = pieces["motion"] + pieces["pressure"] + pieces["gravity"] + pieces["density"]
    return pieces
    # Python note: a function defined INSIDE another (project_on_mode) can use the variables of the outer one
    #   (xir_norm, x, in_window, inertia) without receiving them as arguments
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def newton_step_all(model, sol, variables, terms_continuity, terms_momentum, terms_energy, window, l=0):
    """
    One Newton step with the NL terms of the THREE equations: delta y and delta omega2 (see solve_newton_step).

    Where each source goes. In the Unno variables rho' is NOT an unknown: it is computed from p' and
    xi with the energy equation, rho' = (linear part) + N_E / (Gamma1 p0). So the NL terms of ENERGY
    change rho', which appears in three equations; those of CONTINUITY only in dy1 (in the Unno system
    continuity is the equation for d xi/dx):
      dy1: S1 = -(N_C + N_E/(Gamma1 p0)) / (rho0 x)      continuity with rho' from energy:
                                                         rho0 div(xi) gets -(N_C + N_E/(Gamma1 p0)),
                                                         div(xi) = x dy1/dx + 3 y1 (y1 = xi/x)
      dy2: S2 = (N_M - g0 N_E/(Gamma1 p0)) / (rho0 g0 x) Momentum: N_M as in newton_step_motion, plus
                                                         the weight -rho' g of the extra density
      dy3: 0                                             it is only the definition of y3
      dy4: S4 = 4 pi N_E / (Gamma1 p0 g0)                Poisson (G = 1): the extra density changes
                                                         gravity; y4 = (dPhi'/dx) / g
                                                         (= U N_E / (Gamma1 p0 rho0 x), U = 4 pi rho0 x^3 / M_r,
                                                         since g = M_r / x^2)
    The projection (delta_omega2_all) writes the same physics in rho', p', Phi' (delta rho' = -N_C):
    a different bookkeeping, the same delta omega2. Their agreement is the strongest test of the module.
    Test: its delta omega2 must equal delta_omega2_all(...)["total"].
    See the ATTENTION note of the module: with |e^{i sigma t}| = 1 this is an UPPER BOUND.

    Parameters
    ----------
    model : dict
        The model (load_model).
    sol : solve_bvp solution
        The linear mode.
    variables : dict
        solver_grid_variables on the SOLVER grid (uses rho0_norm, g0_norm, Gamma10, p0_norm).
    terms_continuity, terms_momentum, terms_energy : dict
        DIMENSIONLESS terms of Continuity, Momentum and Energy on that grid (missing NL terms count as 0;
        an empty dict switches that equation off).
    l : int, optional
        Degree (only l = 0 is exact: see solve_newton_step).
    window : tuple of float
        (x_low, x_high): the sources are integrated / switched on only here. run_model passes XLIM,
        the same window as the whole analysis (decision 06-10-2026). No default on purpose: the
        window must always come from outside, never a hidden value.

    Returns
    -------
    dict(delta_omega2, delta_y (4, N) on sol.x, success, message)
    """
    if not (variables["_meta"]["grid"] == "solver" and variables["x"].size == sol.x.size):
        raise ValueError("variables must be on the solver grid (the same points as sol.x)")
    x = sol.x
    in_window = (x >= window[0]) & (x <= window[1])
    rho0_norm = variables["rho0_norm"]
    g0_norm = variables["g0_norm"]
    Gamma1_p0 = variables["Gamma10"] * variables["p0_norm"]                  # Gamma1 p0

    nonlinear_M = sum_nonlinear(terms_momentum, "Momentum")
    nonlinear_C = sum_nonlinear(terms_continuity, "Continuity")
    nonlinear_E = sum_nonlinear(terms_energy, "Energy")

    sources = np.zeros((4, x.size))                          # one row per equation (dy1..dy4)
    sources[0] = -(nonlinear_C + nonlinear_E / Gamma1_p0) / (rho0_norm * x)                   # continuity (+ energy)
    sources[1] = (nonlinear_M - g0_norm * nonlinear_E / Gamma1_p0) / (rho0_norm * g0_norm * x)   # Momentum (+ weight)
    sources[3] = 4 * np.pi * nonlinear_E / (Gamma1_p0 * g0_norm)                               # Poisson
    sources = np.where(in_window, sources, 0.0)              # switched off outside the window
    # Python note: in_window has one value per node and sources has 4 rows: np.where applies the same
    #   mask to the 4 rows at once ("broadcasting"). At x = 0 the divisions give inf or NaN, but that
    #   node is outside the window and np.where replaces it by 0 (numpy may print a warning)
    return solve_newton_step(model, sol, sources, l)
# ----------------------------------------------------------------
