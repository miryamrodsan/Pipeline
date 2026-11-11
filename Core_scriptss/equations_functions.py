"""
equations_functions.py

Purpose:
    The 2nd-order hydrodynamic equations of a radial mode (l = 0): continuity, motion and
    adiabatic energy. Each equation has one function that builds its terms (1st and 2nd order,
    dimensional and dimensionless); the three share the same structure and the same return:
      (terms_dim, terms_dimless, factors_dim, factors_dimless, order, latex_labels, factor_labels)

Author:
    Miriam <surname>

Created:
    <YYYY-MM-DD>

Input:
    The dict v of grid_functions.solver_grid_variables (cgs, _norm and _meta), through build_terms_for_equation.

Output:
    - The 7-tuple above (in memory).
    - Two txt files per equation and call, in outdir (one row per node: r, x and every term, %.8e):
        <Equation>_dimensional_omega2_<omega2>_Am_<Am>_x_cut_low_<low>_x_cut_sup_<sup>.txt
        <Equation>_dimensionless_omega2_<omega2>_Am_<Am>_x_cut_low_<low>_x_cut_sup_<sup>.txt
      (<Equation> = Continuity | Momentum | Energy; Energy adds the EXI, EXII columns with Gamma1p.)
    - On screen: the diagnostics of each equation (linear residual, 2nd/1st order ratio).

How to run:
    Not run by itself: import it.
        from equations_functions import build_terms_for_equation
        terms_dim, terms_dimless, *rest = build_terms_for_equation("Energy", v=v, Am=0.002,
                                                                   outdir="results", with_Gamma1p=True)
    run_model.py calls it in STEPS 5-6. Check that a change does not alter any number:
        python check_equations_unchanged.py before     (BEFORE editing: saves the reference)
        python check_equations_unchanged.py after      (AFTER: must print IDENTICAL)

Main functions:
    terms_continuity          the 7 terms of the continuity equation
                              (linear: CI-CIV; 2nd order: CV, CVI, CVII)
    terms_motion              the 7 terms of the motion equation
                              (linear: MI, MIV, MV, MVI; 2nd order: MII, MIII, MVII)
    terms_energy              the 10 terms of the adiabatic energy equation
                              (linear: EI, EIII, EVI, EVIII; 2nd order: EII, EIV, EV, EVII, EIX, EX)
                              + 2 optional 2nd-order Gamma1' terms EXI, EXII (with_Gamma1p=True: the *_Gamma1p variants)
    build_terms_for_equation  bridge between the dict v (grid_functions.solver_grid_variables)
                              and the three functions above. The ONLY entry point used by run_model.

    Each terms_* also prints its diagnostics (linear residual, 2nd/1st order ratio) and saves
    the terms to two txt files (dimensional and dimensionless) in outdir.
    The term names (TermCI, TermMIVd, ...) are a project-wide contract: config (TERM_COLORS,
    TERMS_EXCLUDE), run_model and analysis_functions use them. Do not rename.

Depends on:
    os, numpy, config (ORDER_1, ORDER_2; X_CUT_LOW, X_CUT_SUP inside build_terms_for_equation).

Used by (imports):
    run_model.py            build_terms_for_equation, Gamma1p_LABELS, Gamma1p_KEYS
    run_gamma1_grid.py      build_terms_for_equation, Gamma1p_KEYS
    check_newton_dedalus.py, window_sensitivity_delta.py, test_coherence.py, test_terms.py,
    check_equations_unchanged.py                            build_terms_for_equation
    test_normalization.py   terms_continuity, terms_motion, terms_energy (called DIRECTLY: their
                            arguments are part of the contract too)
    The term NAMES (TermCI, ..., TermEXIId) are also read by analysis_functions, delta_eigenfunctions,
    gamma1_prime and the figures, which receive the dicts from run_model (they do not import this module).

Notes:
    - The three equations are the exact Eulerian equations with the LINEAR solution substituted
      in the quadratic terms and v = i sigma xi (derivation in the docstring of each function;
      checked on 24-09-2026, 08-10-2026, 09-10-2026 and 08-11-2026, term by term, with the dimensionless
      factors R^3/M, R^5/(G M^2), R^7/(G M^3) and every product of factors = its term, sign included).
    - What is computed: the quadratic terms made by the LINEAR solution. What is NOT: the 2nd-order
      response (rho'(2), p'(2), Phi'(2), and v(2), the difference between the Eulerian velocity and
      d(xi)/dt at 2nd order). All of them are left out in the same way.
    - Every 2nd-order term carries the constant A (the amplitude): in the same way that the
      temporal part simplifies for the 1st-order terms, A is still present in the 2nd-order ones.
      A ~ 0.16 for Cepheids and ~ 0.002 for delta Scuti (Moya & Rodriguez-Lopez 2009,
      arXiv:0912.4343); for other kinds of star it must be revisited.
    - We take |e^{i sigma t}| = 1, which is the maximal contribution (upper bound).
    - LaTeX labels: "NAME: $formula$", WITHOUT the order. Do NOT write "(2nd order)" in a label:
      the order lives in the order dict, and the figures add " (2nd order)" themselves only when
      a figure mixes 1st- and 2nd-order terms (plot_functions; pending, 07-11-2026).

History:
    2026-09-24  derivations checked; build_terms_for_equation fixed ('directorio_resultados' ->
                'results_directory': the pipeline could not run).
    2026-09-30  Gamma1' terms EXI, EXII (and their _d) added to Energy, switched on by with_Gamma1p
                (the *_Gamma1p variants); Gamma1p_LABELS and Gamma1p_KEYS for run_model.
    2026-10-05  comments only (check_equations_unchanged.py: 740 lines IDENTICAL): GAMMA1_PRIME
                comments -> variants, with_Gamma1p documented, unused fac_norm_m removed, the v(2)
                approximation stated in the three equations, the Energy residual print says "zero by
                construction with Unno", the diagnostics print the x of the worst node.
    2026-10-08  second review, NO change in the code: all the terms re-derived and checked (see
                Notes). Header rewritten: "Used by" from the real imports, History, concrete To do.
                Repeated bullet removed from the Approximations of terms_energy.
    2026-10-09  third review, NO change in the code: the header had been merged with an older copy
                (Notes, TO DO and Last check repeated, the new To do cut in the middle): cleaned.
    2026-11-07  LaTeX labels only, NO change in the code (check_equations_unchanged.py): every
                label is now "NAME: $formula$" (name outside the math, upright); "Term" and every
                "(2nd order)" removed (written in 5 different ways before); A\frac{1}{\sqrt{4\pi}}
                -> \frac{A}{\sqrt{4\pi}}; (r) removed from the dimensional labels; \phi -> \Phi
                (potential, as in y4 = (1/g) dPhi'/dr); factor label Gamma10_r -> \Gamma_{1,0}.
    2026-11-08  fourth review (header): Author, Created, Input, Output, How to run; Notes: what is and is
                not computed at 2nd order. Physics of the three equations re-derived from the exact
                equations (signs, completeness of the 2nd-order products, dimensionless scales): no change.

To do:
    - ATTENTION: Y00 AND THE DEFINITION OF Am (question for the supervisor)
      Am comes from Moya & Rodriguez-Lopez 2009 (arXiv:0912.4343), Eqs. 1-3: with xi_r/r = 1 at r = R,
      dR/R = A_real, WITHOUT Y00 (they ignore the angular dependence, pp. 6-7). So Am = observed dR/R.
      But in this module every perturbation is written as Am * Y00 * shape (shape: y1 = 1 at the last
      node), so the surface displacement the code REPRESENTS is dR/R = Am * Y00 = Am / sqrt(4 pi) ~ 0.28 Am:
      if Am = observed dR/R, the 2nd-order terms and all the NL/L ratios are UNDERESTIMATED by a factor
      sqrt(4 pi) ~ 3.54 (the 1st-order terms are not affected).
      The two consistent readings (do NOT mix them):
        (a) Am = dR/R as in the paper  -> remove Y00 from the 2nd-order terms (Y_0_0 = 1 in the three terms_*).
        (b) keep Y00                   -> Am is the coefficient of Y00; to compare with observations use
                                          Am = (dR/R) * sqrt(4 pi), and relabel "Am (amplitude ΔR/R)" in the
                                          txt headers (today it is true only with reading (a)).
      Question for the supervisor: "with Y00 and the normalization of Moya & Rodriguez-Lopez,
      dR/R(code) = Am / sqrt(4 pi): is it (a) or (b)?"
    - RECOMMENDED (silent-failure risk): the order dicts of the three terms_* use the literal strings
      '1st order' / '2nd order' instead of config.ORDER_1 / ORDER_2 (imported but not used there). If the
      text in config ever changes, analysis_functions (order[term] == ORDER_1) would find NO term of each
      order and the L / NL totals would be 0 without any error. Same text today: the change gives IDENTICAL.
    - Docstrings of terms_continuity / terms_motion / terms_energy: add "Parameters" (19-28 arguments, with
      their units: cgs or _norm), as in build_terms_for_equation.
    - Simplification (only if wanted; today the user prefers the explicit form): the three terms_* repeat
      the same diagnostics and txt saving -> one shared helper; the commented "KEEP" blocks of old LaTeX
      labels (obsolete since 07-11-2026: delete them).
    - Possible test: for every term, the product of its factors (term_factors_*) equals the term.
    - Momentum: the linear residual is ~1 at the innermost node (central boundary layer of the l = 0
      condition, see solver_bvp_functions To do); x_cut_low avoids it in the diagnostics.

Last check: 08-11-2026
"""
import os                                  # output folder and file names
import numpy as np                         # arrays and maths
from config import ORDER_1, ORDER_2, X_CUT_LOW, X_CUT_SUP   # order labels; default window of the diagnostics

# LaTeX labels of the two optional Gamma1' terms of Energy (only in the *_Gamma1p variants).
Gamma1p_LABELS = {
    'TermEXI':   r"EXI: $-\frac{A}{\sqrt{4\pi}}\Gamma_1' p_0(r) \rho'(r)$",
    'TermEXII':  r"EXII: $-\frac{A}{\sqrt{4\pi}}\Gamma_1' p_0(r) \xi_r \frac{\partial \rho_0(r)}{\partial r}$",
    'TermEXId':  r"EXId: $-\frac{A}{\sqrt{4\pi}}\,\Gamma_1'\,\hat{p}_0\,\hat{\rho}'$",
    'TermEXIId': r"EXIId: $-\frac{A}{\sqrt{4\pi}}\,\Gamma_1'\,\hat{p}_0\,\hat{\xi}_r\,\frac{\partial \hat{\rho}_0}{\partial \hat{r}}$",
}
Gamma1p_KEYS = ("TermEXId", "TermEXIId")   # dimensionless Gamma1' terms (to drop them where Energy must be WITHOUT Gamma1')

# ---------------------------------------------------------------
# NL terms: CV,CVI,CVII
def terms_continuity(
    r_nodes_grid, rho0_in_r_nodes, drho0_dr,
    rhop, drhop_dr, xir, dxir_dr,
    rho0_norm, rhop_norm, drho0_dr_norm, drhop_dr_norm, xir_norm, dxir_dr_norm,
    R_in, omega2, results_directory,Am,x_cut_low, x_cut_sup
):
    """
    Terms of the continuity equation to 2nd order, for a radial mode (l = 0).
 
    Derivation:
      Exact Eulerian equation:  d(rho)/dt + div(rho v) = 0,  rho = rho0 + rho'
        ->  d(rho')/dt + div(rho0 v) + div(rho' v) = 0         (no approximation yet)
      With v = d(xi)/dt = i sigma xi and dividing by i sigma:
        rho' + div(rho0 xi) + div(rho' xi) = 0
      For l = 0:  div(f xi) = xi df/dr + (2/r) f xi + f dxi/dr
      Each perturbation = Am Y00 x shape; dividing by Am Y00, the quadratic terms keep Am Y00.
 
    Terms:
      1st order:  CI = rho'   CII = xi drho0/dr   CIII = (2/r) rho0 xi   CIV = rho0 dxi/dr
      2nd order:  CV = Am Y00 xi drho'/dr   CVI = Am Y00 (2/r) rho' xi   CVII = Am Y00 rho' dxi/dr
      Dimensionless (_d): the whole equation times R^3/M (Basu & Chaplin 2017).
 
    Approximations:
      - Only products of the LINEAR solution: rho'(2) and xi(2) are not computed.
      - v = i sigma xi (the 2nd-order correction between Eulerian velocity and d(xi)/dt is neglected).
      - The quadratic terms oscillate at 2 sigma (plus a constant part); |e^{i sigma t}| = 1 is
        taken as an upper bound.
    Check: the linear residual CI + CII + CIII + CIV = 0 only if rho' and xi satisfy the linear
    continuity equation (a test of the chosen rho' path, Unno or Poisson).
    """
    os.makedirs(results_directory, exist_ok=True)  # output folder for the txt files

    Y_0_0 = 1/np.sqrt(4*np.pi)

    r_safe = np.maximum(r_nodes_grid, 1e-10)              # [cm]
    r_norm = np.maximum(r_nodes_grid / R_in, 1e-10)       # dimensionless r/R
    x_nodes = r_nodes_grid / R_in

    ones = np.ones_like(r_nodes_grid)

     # --- Dimensional terms ---
    TermCI   = rhop
    TermCII  = xir * drho0_dr
    TermCIII = (2/r_safe) * rho0_in_r_nodes * xir
    TermCIV  = rho0_in_r_nodes * dxir_dr
    TermCV   = Am * Y_0_0 * drhop_dr * xir # 2nd order term
    TermCVI  = Am * Y_0_0 * (2/r_safe) * rhop * xir  # 2nd order term
    TermCVII = Am * Y_0_0 * rhop * dxir_dr   # 2nd order term

    # --- Dimensionless terms ---
    TermCId   = rhop_norm
    TermCIId  = xir_norm * drho0_dr_norm
    TermCIIId = (2/r_norm) * rho0_norm * xir_norm
    TermCIVd  = rho0_norm * dxir_dr_norm
    TermCVd   = Am * Y_0_0 * drhop_dr_norm * xir_norm  # 2nd order term
    TermCVId  = Am * Y_0_0 * (2/r_norm) * rhop_norm * xir_norm  # 2nd order term
    TermCVIId = Am * Y_0_0 * rhop_norm * dxir_dr_norm  # 2nd order term

    # --- Dictionaries ---
    terms_continuity_dimensional = {
        'TermCI': TermCI, 'TermCII': TermCII, 'TermCIII': TermCIII, 'TermCIV': TermCIV,
        'TermCV': TermCV, 'TermCVI': TermCVI, 'TermCVII': TermCVII
    }

    terms_continuity_dimensionless = {
        'TermCId': TermCId, 'TermCIId': TermCIId, 'TermCIIId': TermCIIId, 'TermCIVd': TermCIVd,
        'TermCVd': TermCVd, 'TermCVId': TermCVId, 'TermCVIId': TermCVIId
    }

    terms_continuity_order = {
        **{k: '1st order' for k in ['TermCI','TermCII','TermCIII','TermCIV']},
        **{k: '2nd order' for k in ['TermCV','TermCVI','TermCVII']},
        **{k: '1st order' for k in ['TermCId','TermCIId','TermCIIId','TermCIVd']},
        **{k: '2nd order' for k in ['TermCVd','TermCVId','TermCVIId']}
    }

    continuity_latex_labels = {
        'TermCI':   r"CI: $\rho^\prime$",
        'TermCII':  r"CII: $\xi_r \frac{\partial \rho_0}{\partial r}$",
        'TermCIII': r"CIII: $\frac{2}{r} \rho_0 \xi_r$",
        'TermCIV':  r"CIV: $\rho_0 \frac{d \xi_r}{dr}$",
        'TermCV':   r"CV: $\frac{A}{\sqrt{4\pi}} \frac{\partial \rho'}{\partial r} \xi_r$",
        'TermCVI':  r"CVI: $\frac{A}{\sqrt{4\pi}} \frac{2}{r} \rho' \xi_r$",
        'TermCVII': r"CVII: $\frac{A}{\sqrt{4\pi}} \rho^\prime \frac{d \xi_r}{dr}$",


        'TermCId':   r"CId: $\hat{\rho}^\prime$",
        'TermCIId':  r"CIId: $\frac{\partial \hat{\rho}_0}{\partial \hat{r}}\,\hat{\xi}_r$",
        'TermCIIId': r"CIIId: $\hat{\rho}_0\,\hat{\xi}_r\,\frac{2}{\hat{r}}$",
        'TermCIVd':  r"CIVd: $\hat{\rho}_0\,\frac{\partial \hat{\xi}_r}{\partial \hat{r}}$",
        'TermCVd':   r"CVd: $\frac{A}{\sqrt{4\pi}}\frac{\partial \hat{\rho}^\prime}{\partial \hat{r}}\,\hat{\xi}_r$",
        'TermCVId':  r"CVId: $\frac{A}{\sqrt{4\pi}}\frac{2}{\hat{r}}\,\hat{\rho}^\prime\,\hat{\xi}_r$",
        'TermCVIId': r"CVIId: $\frac{A}{\sqrt{4\pi}}\,\hat{\rho}^\prime\,\frac{\partial \hat{\xi}_r}{\partial \hat{r}}$"
    }
 
     # KEEP   
     # 'TermCId':   r"$Term\ CId:\rho'(r)|_{d}$",
     # 'TermCIId':  r"$Term\ CIId: \xi_r \frac{\partial \rho_0}{\partial r}|_{d}$",
     # 'TermCIIId': r"$Term\ CIIId: \frac{2}{r} \rho_0 \xi_r|_{d}$",
     # 'TermCIVd':  r"$Term\ CIVd: \rho_0 \frac{d \xi_r}{dr}|_{d}$",
     # 'TermCVd':   r"$Term\ CVd: A \frac{1}{\sqrt{4\pi}} \frac{\partial \rho'}{\partial r} \xi_r|_{d}\ (\text{2nd order})$",
     # 'TermCVId':  r"$Term\ CVId: A \frac{1}{\sqrt{4\pi}} \frac{2}{r} \rho' \xi_r|_{d}\ (\text{2nd order})$",
     # 'TermCVIId': r"$Term\ CVIId: A \frac{1}{\sqrt{4\pi}} \rho' \frac{d \xi_r}{dr}|_{d}\ (\text{2nd order})$"



    term_factors_continuity_dimensional = {
        'TermCI':   {'rhop': rhop},
        'TermCII':  {'xir': xir, 'drho0_dr': drho0_dr},
        'TermCIII': {'rho0_in_r_nodes': rho0_in_r_nodes, 'xir': xir, '1_r_safe': 1/r_safe, '2': 2*ones},
        'TermCIV':  {'rho0_in_r_nodes': rho0_in_r_nodes, 'dxir_dr': dxir_dr},
        'TermCV':   {'A': Am*ones, 'Y_0_0': Y_0_0*ones, 'drhop_dr': drhop_dr, 'xir': xir}, # 2nd order term
        'TermCVI':  {'A': Am*ones, 'Y_0_0': Y_0_0*ones, 'rhop': rhop, 'xir': xir, '1_r_safe': 1/r_safe, '2': 2*ones}, # 2nd order term
        'TermCVII': {'A': Am*ones, 'Y_0_0': Y_0_0*ones, 'rhop': rhop, 'dxir_dr': dxir_dr} # 2nd order term
    }

    term_factors_continuity_dimensionless = {
        'TermCId':   {'rhop_norm': rhop_norm},
        'TermCIId':  {'xir_norm': xir_norm, 'drho0_dr_norm': drho0_dr_norm},
        'TermCIIId': {'rho0_norm': rho0_norm, 'xir_norm': xir_norm, '1_r_norm': 1/r_norm, '2': 2*ones},
        'TermCIVd':  {'rho0_norm': rho0_norm, 'dxir_dr_norm': dxir_dr_norm},
        'TermCVd':   {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'drhop_dr_norm': drhop_dr_norm, 'xir_norm': xir_norm}, # 2nd order term
        'TermCVId':  {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'rhop_norm': rhop_norm, 'xir_norm': xir_norm, '1_r_norm': 1/r_norm, '2': 2*ones}, # 2nd order term
        'TermCVIId': {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'rhop_norm': rhop_norm, 'dxir_dr_norm': dxir_dr_norm} # 2nd order term
    }

    factor_labels_continuity = {
        "xir": r"$\xi_r$", "xir_norm": r"$\hat{\xi}_r$",
        "dxir_dr": r"$d\xi_r/dr$", "dxir_dr_norm": r"$d\hat{\xi}_r/dr$",
        "drho0_dr": r"$d\rho_0/dr$", "drho0_dr_norm": r"$d\hat{\rho}_0/dr$",
        "rhop": r"$\rho'$", "rhop_norm": r"$\hat{\rho}'$",
        "drhop_dr": r"$d\rho'/dr$", "drhop_dr_norm": r"$d\hat{\rho}'/dr$",
        "rho0_in_r_nodes": r"$\rho_0$", "rho0_norm": r"$\hat{\rho}_0$",
        "1_r_safe": r"$1/r$", "1_r_norm": r"$1/\hat{r}$",
        "2": r"$2$", "Y_0_0": r"$Y_{00}$", "A":r"$A$"
    }

  
    # --- Diagnostics --- 
    res_lin = TermCI + TermCII + TermCIII + TermCIV
    den_lin = np.abs(TermCI) + np.abs(TermCII) + np.abs(TermCIII) + np.abs(TermCIV) + 1e-30

    interior = (x_nodes >= x_cut_low) & (x_nodes <= x_cut_sup)
    mask  = np.isfinite(res_lin) & np.isfinite(den_lin) & (den_lin > 0) & interior

    mag_2nd = np.abs(TermCV) + np.abs(TermCVI) + np.abs(TermCVII)
    mask2 = np.isfinite(mag_2nd) & np.isfinite(den_lin) & (den_lin > 0) & interior

    if np.any(mask):                                                    # at least one valid node in the window
        relative_residual = np.abs(res_lin[mask]) / den_lin[mask]       # |sum of linear terms| / sum of |linear terms|
        max_rel_err = np.max(relative_residual)
        x_worst_residual = x_nodes[mask][np.argmax(relative_residual)]  # x of the node with the largest residual
    else:
        max_rel_err, x_worst_residual = np.nan, np.nan
    if np.any(mask2):
        nl_over_l = mag_2nd[mask2] / den_lin[mask2]                     # sum of |2nd-order| / sum of |1st-order|
        median_ratio = np.median(nl_over_l)
        max_ratio = np.max(nl_over_l)
        x_worst_ratio = x_nodes[mask2][np.argmax(nl_over_l)]            # x of the node with the largest NL/L
    else:
        median_ratio, max_ratio, x_worst_ratio = np.nan, np.nan, np.nan
    # Python note: np.argmax gives the POSITION of the largest value inside the masked array; x_nodes[mask]
    #   are the x of those same nodes, so x_nodes[mask][position] is the x where the maximum happens

    print("Continuity diagnostics")
    print("────────────────────────────────────────────────────────────────────────")
    print(f"  Linear residual (max rel. err) : {max_rel_err:10.3e}   at x = {x_worst_residual:.5f}")
    print(f"  2nd/1st order ratio (median)   : {median_ratio:10.3e}")
    print(f"  2nd/1st order ratio (max)      : {max_ratio:10.3e}   at x = {x_worst_ratio:.5f}")
    print("────────────────────────────────────────────────────────────────────────")

    # --- Save to txt --- 
    dim_file  = os.path.join(results_directory, f"Continuity_dimensional_omega2_{omega2:.4f}_Am_{Am:g}_x_cut_low_{x_cut_low:.4g}_x_cut_sup_{x_cut_sup:.4g}.txt")
    norm_file = os.path.join(results_directory, f"Continuity_dimensionless_omega2_{omega2:.4f}_Am_{Am:g}_x_cut_low_{x_cut_low:.4g}_x_cut_sup_{x_cut_sup:.4g}.txt")

    header_meta = (
        f"Am (amplitude ΔR/R) = {Am:.6g}\n"
        f"x_cut_low= {x_cut_low:.6g}\n"
        f"x_cut_sup= {x_cut_sup:.6g}\n"
        f"omega2 = {float(omega2):.10e}\n"
    )

    header_dim  = header_meta+"\tr\tx\tTerm CI\tTerm CII\tTerm CIII\tTerm CIV\tTerm CV\tTerm CVI\tTerm CVII"
    data_dim    = np.column_stack([r_nodes_grid, x_nodes, TermCI, TermCII, TermCIII, TermCIV, TermCV, TermCVI, TermCVII])
    np.savetxt(dim_file, data_dim, header=header_dim, delimiter='\t', fmt='%.8e')

    header_norm = header_meta+"\tr\tx\tTerm CId\tTerm CIId\tTerm CIIId\tTerm CIVd\tTerm CVd\tTerm CVId\tTerm CVIId"
    data_norm   = np.column_stack([r_nodes_grid, x_nodes, TermCId, TermCIId, TermCIIId, TermCIVd, TermCVd, TermCVId, TermCVIId])
    np.savetxt(norm_file, data_norm, header=header_norm, delimiter='\t', fmt='%.8e')


    return (
        terms_continuity_dimensional,
        terms_continuity_dimensionless,
        term_factors_continuity_dimensional,
        term_factors_continuity_dimensionless,
        terms_continuity_order,
        continuity_latex_labels,
        factor_labels_continuity
    )

#------------------------------------------------------------------------------------------


#-------------------------------------------------------------------------------------------
# NL terms: MII,MIII,MVII
def terms_motion(
    r_nodes_grid, rho0_in_r_nodes, drho0_dr,
    rhop, drhop_dr, xir, dxir_dr, rho0_norm,
    rhop_norm, drho0_dr_norm, drhop_dr_norm, xir_norm, dxir_dr_norm,
    dpp_dr, dphip_dr, dphi0_dr,
    dpp_dr_norm, dphip_dr_norm, dphi0_dr_norm,
    R_in, M_in, omega2, G, results_directory,Am,x_cut_low, x_cut_sup
):
    """
    Terms of the momentum (motion) equation to 2nd order, for a radial mode (l = 0).
 
    Derivation:
      Exact Euler equation (radial):  rho (dv/dt + v dv/dr) = -dp/dr - rho dPhi/dr
      rho = rho0 + rho', p = p0 + p', Phi = Phi0 + Phi'; the equilibrium part
      (0 = -dp0/dr - rho0 dPhi0/dr) cancels. Up to 2nd order:
        (rho0 + rho') dv/dt + rho0 v dv/dr = -dp'/dr - rho0 dPhi'/dr - rho' dPhi0/dr - rho' dPhi'/dr
      With v = i sigma xi:  dv/dt = -sigma^2 xi,  v dv/dr = -sigma^2 xi dxi/dr.
      dPhi0/dr = +g (so that dp0/dr = -rho0 g).
 
    Terms (all on one side, = 0):
      1st order:  MI = sigma^2 rho0 xi   MIV = -dp'/dr   MV = -rho0 dPhi'/dr   MVI = -rho' dPhi0/dr
      2nd order:  MII = Am Y00 sigma^2 rho0 xi dxi/dr   MIII = Am Y00 sigma^2 rho' xi
                  MVII = -Am Y00 rho' dPhi'/dr
      Dimensionless (_d): the whole equation times R^5/(G M^2), with sigma^2 = omega2 G M / R^3.
 
    Approximations:
      - Only products of the LINEAR solution: p'(2) and Phi'(2) are not computed.
      - rho' v dv/dr is 3rd order and is neglected.
      - |e^{i sigma t}| = 1 for the quadratic terms (upper bound; see terms_continuity).
    Check: the linear residual MI + MIV + MV + MVI = 0 only if the eigenfunction satisfies
    the linear momentum equation.
    """
    os.makedirs(results_directory, exist_ok=True)

    Y_0_0 = 1/np.sqrt(4*np.pi)

    ones = np.ones_like(r_nodes_grid)

    omega2_value = float(omega2)
    sigma2_value = (omega2_value * (G * M_in)) / (R_in**3)

    x_nodes_grid = r_nodes_grid / R_in

    # --- Dimensional terms ---
    TermMI   = sigma2_value * rho0_in_r_nodes * xir
    TermMII  = Am * Y_0_0 * rho0_in_r_nodes * sigma2_value * xir * dxir_dr   # 2nd order
    TermMIII = Am * Y_0_0 * sigma2_value * rhop * xir                        # 2nd order
    TermMIV  = -dpp_dr
    TermMV   = -rho0_in_r_nodes * dphip_dr
    TermMVI  = -rhop * dphi0_dr
    TermMVII = - Am * Y_0_0 * rhop * dphip_dr                                 # 2nd order

     # --- Dimensionless terms ---
    TermMId   = omega2_value * rho0_norm * xir_norm
    TermMIId  = Am * Y_0_0 * omega2_value * rho0_norm * xir_norm * dxir_dr_norm  # 2nd order
    TermMIIId = Am * Y_0_0 * omega2_value * rhop_norm * xir_norm                 # 2nd order
    TermMIVd  = -dpp_dr_norm
    TermMVd   = -rho0_norm * dphip_dr_norm
    TermMVId  = -rhop_norm * dphi0_dr_norm
    TermMVIId = -Am * Y_0_0 * rhop_norm * dphip_dr_norm                           # 2nd order

    # --- Dictionaries ---
    terms_motion_dimensional = {
        'TermMI': TermMI, 'TermMII': TermMII, 'TermMIII': TermMIII, 'TermMIV': TermMIV,
        'TermMV': TermMV, 'TermMVI': TermMVI, 'TermMVII': TermMVII
    }

    terms_motion_dimensionless = {
        'TermMId': TermMId, 'TermMIId': TermMIId, 'TermMIIId': TermMIIId, 'TermMIVd': TermMIVd,
        'TermMVd': TermMVd, 'TermMVId': TermMVId, 'TermMVIId': TermMVIId
    }

    terms_motion_order = {
        **{k:'1st order' for k in ['TermMI','TermMIV','TermMV','TermMVI']},
        **{k:'2nd order' for k in ['TermMII','TermMIII','TermMVII']},
        **{k:'1st order' for k in ['TermMId','TermMIVd','TermMVd','TermMVId']},
        **{k:'2nd order' for k in ['TermMIId','TermMIIId','TermMVIId']}
    }

    motion_latex_labels = {
        'TermMI':   r"MI: $\sigma^2 \rho_0\, \xi_r $",
        'TermMII':  r"MII: $\frac{A}{\sqrt{4\pi}}\sigma^2\rho_{0} \xi_r \frac{\partial \xi_r}{\partial r}$",
        'TermMIII': r"MIII: $\frac{A}{\sqrt{4\pi}}\sigma^2 \rho'\,\xi_r$",
        'TermMIV':  r"MIV: $-\frac{\partial p'}{\partial r}$",
        'TermMV':   r"MV: $-\rho_0 \frac{\partial \Phi'}{\partial r}$",
        'TermMVI':  r"MVI: $-\rho'\frac{\partial \Phi_0}{\partial r}$",
        'TermMVII': r"MVII: $-\frac{A}{\sqrt{4\pi}}\rho' \frac{\partial \Phi'}{\partial r}$",

        'TermMId':   r"MId: $\omega^2 \hat{\rho}_0 \hat{\xi}_r$",
        'TermMIId':  r"MIId: $\frac{A}{\sqrt{4\pi}}\omega^2\hat{\rho}_0\hat{\xi}_r\frac{\partial\hat{\xi}_r}{\partial\hat{r}}$",
        'TermMIIId': r"MIIId: $\frac{A}{\sqrt{4\pi}}\omega^2\hat{\rho}'\hat{\xi}_r$",
        'TermMIVd':  r"MIVd: $-\frac{\partial\hat{p}'}{\partial\hat{r}}$",
        'TermMVd':   r"MVd: $-\hat{\rho}_0\frac{\partial\hat{\Phi}'}{\partial\hat{r}}$",
        'TermMVId':  r"MVId: $-\hat{\rho}'\frac{\partial\hat{\Phi}_0}{\partial\hat{r}}$",
        'TermMVIId': r"MVIId: $-\frac{A}{\sqrt{4\pi}}\hat{\rho}'\frac{\partial\hat{\Phi}'}{\partial\hat{r}}$"
    }

    # Keep
    # 'TermMId':   r"$Term\ MId:\ \sigma^2 \rho_0(r)\, \xi_r\ |_{d}$",
    # 'TermMIId':  r"$Term\ MIId:\ A \frac{1}{\sqrt{4\pi}}\sigma^2\rho_{0} \xi_r \frac{\partial \xi_r}{\partial r}|_{d}\ (\text{2nd order})$",
    # 'TermMIIId': r"$Term\ MIIId:\ A \frac{1}{\sqrt{4\pi}}\sigma^2 \rho'(r)\, \xi_r|_{d}\ (\text{2nd order})$",
    # 'TermMIVd':  r"$Term\ MIVd:\ -\frac{\partial p'(r)}{\partial r}|_{d}$",
    # 'TermMVd':   r"$Term\ MVd:\ -\rho_0(r)\frac{\partial \phi'(r)}{\partial r}|_{d}$",
    # 'TermMVId':  r"$Term\ MVId:\ -\rho'(r)\frac{\partial \phi_0(r)}{\partial r}|_{d}$",
    # 'TermMVIId': r"$Term\ MVIId:\ - A \frac{1}{\sqrt{4\pi}}\rho'(r) \frac{\partial \phi'(r)}{\partial r}|_{d}\ (\text{2nd order})$"



    term_factors_motion_dimensional = {
        'TermMI': {
            'sigma2_value': sigma2_value*ones,
            'rho0_in_r_nodes': rho0_in_r_nodes,
            'xir': xir
        },
        'TermMII': {
            'A': Am*ones,
            'Y_0_0': Y_0_0*ones,
            'sigma2_value': sigma2_value*ones,
            'rho0_in_r_nodes': rho0_in_r_nodes,
            'xir': xir,
            'dxir_dr': dxir_dr
        },
        'TermMIII': {
            'A': Am*ones,
            'Y_0_0': Y_0_0*ones,
            'sigma2_value': sigma2_value*ones,
            'rhop': rhop,
            'xir': xir
        },
        'TermMIV': {
            'minus': -1.0*ones,
            'dpp_dr': dpp_dr
        },
        'TermMV': {
            'minus': -1.0*ones,
            'rho0_in_r_nodes': rho0_in_r_nodes,
            'dphip_dr': dphip_dr
        },
        'TermMVI': {
            'minus': -1.0*ones,
            'rhop': rhop,
            'dphi0_dr': dphi0_dr
        },
        'TermMVII': {
            'A':  Am*ones,
            'minus': -1.0*ones,
            'Y_0_0': Y_0_0*ones,
            'rhop': rhop,
            'dphip_dr': dphip_dr
        }
    }

    term_factors_motion_dimensionless = {
        'TermMId': {
            'omega2': omega2_value*ones,
            'rho0_norm': rho0_norm,
            'xir_norm': xir_norm
        },
        'TermMIId': {
            'A': Am*ones,
            'Y_0_0': Y_0_0*ones,
            'omega2': omega2_value*ones,
            'rho0_norm': rho0_norm,
            'xir_norm': xir_norm,
            'dxir_dr_norm': dxir_dr_norm
        },
        'TermMIIId': {
            'A': Am*ones,
            'Y_0_0': Y_0_0*ones,
            'omega2': omega2_value*ones,
            'rhop_norm': rhop_norm,
            'xir_norm': xir_norm
        },
        'TermMIVd': {
            'minus': -1.0*ones,
            'dpp_dr_norm': dpp_dr_norm
        },
        'TermMVd': {
            'minus': -1.0*ones,
            'rho0_norm': rho0_norm,
            'dphip_dr_norm': dphip_dr_norm
        },
        'TermMVId': {
            'minus': -1.0*ones,
            'rhop_norm': rhop_norm,
            'dphi0_dr_norm': dphi0_dr_norm
        },
        'TermMVIId': {
            'A': Am*ones,
            'minus': -1.0*ones,
            'Y_0_0': Y_0_0*ones,
            'rhop_norm': rhop_norm,
            'dphip_dr_norm': dphip_dr_norm
        }
    }

    factor_labels_motion = {
        "Y_0_0": r"$Y_{00}$",
        "sigma2_value": r"$\sigma^{2}$",
        "omega2": r"$\omega^{2}$",
        "minus": r"$-1$",

        "rho0_in_r_nodes": r"$\rho_0$",
        "rho0_norm": r"$\hat{\rho}_0$",
        "rhop": r"$\rho'$",
        "rhop_norm": r"$\hat{\rho}'$",
        "xir": r"$\xi_r$",
        "xir_norm": r"$\hat{\xi}_r$",
        "dxir_dr": r"$d\xi_r/dr$",
        "dxir_dr_norm": r"$d\hat{\xi}_r/dr$",

        "dpp_dr": r"$\partial p'/\partial r$",
        "dpp_dr_norm": r"$\partial \hat{p}'/\partial r$",
        "dphip_dr": r"$\partial \Phi'/\partial r$",
        "dphip_dr_norm": r"$\partial \hat{\Phi}'/\partial r$",
        "dphi0_dr": r"$\partial \Phi_0/\partial r$",
        "dphi0_dr_norm": r"$\partial \hat{\Phi}_0/\partial r$",

        "A": r"$A$"
    }

    # --- Diagnostics --- 
    res_lin = TermMI + TermMIV + TermMV + TermMVI
    den_lin = np.abs(TermMI) + np.abs(TermMIV) + np.abs(TermMV) + np.abs(TermMVI) + 1e-30
    interior = (x_nodes_grid >= x_cut_low) & (x_nodes_grid <= x_cut_sup)
    mask = np.isfinite(res_lin) & np.isfinite(den_lin) & (den_lin > 0) & interior

    mag_2nd = np.abs(TermMII) + np.abs(TermMIII) + np.abs(TermMVII)
    mask2 = np.isfinite(mag_2nd) & np.isfinite(den_lin) & (den_lin > 0) & interior

    if np.any(mask):                                                         # at least one valid node in the window
        relative_residual = np.abs(res_lin[mask]) / den_lin[mask]            # |sum of linear terms| / sum of |linear terms|
        max_rel_err = np.max(relative_residual)
        x_worst_residual = x_nodes_grid[mask][np.argmax(relative_residual)]  # x of the node with the largest residual
    else:
        max_rel_err, x_worst_residual = np.nan, np.nan
    if np.any(mask2):
        nl_over_l = mag_2nd[mask2] / den_lin[mask2]                          # sum of |2nd-order| / sum of |1st-order|
        median_ratio = np.median(nl_over_l)
        max_ratio = np.max(nl_over_l)
        x_worst_ratio = x_nodes_grid[mask2][np.argmax(nl_over_l)]            # x of the node with the largest NL/L
    else:
        median_ratio, max_ratio, x_worst_ratio = np.nan, np.nan, np.nan

    print("\nMomentum diagnostics")
    print("────────────────────────────────────────────────────────────────────────")
    print(f"  Linear residual (max rel. err) : {max_rel_err:10.3e}   at x = {x_worst_residual:.5f}")
    print(f"  2nd/1st order ratio (median)   : {median_ratio:10.3e}")
    print(f"  2nd/1st order ratio (max)      : {max_ratio:10.3e}   at x = {x_worst_ratio:.5f}")
    print("────────────────────────────────────────────────────────────────────────\n")

    # dimensionless 
    res_lin_d = TermMId + TermMIVd + TermMVd + TermMVId
    den_lin_d = np.abs(TermMId) + np.abs(TermMIVd) + np.abs(TermMVd) + np.abs(TermMVId) + 1e-30
    mask_d = np.isfinite(res_lin_d) & np.isfinite(den_lin_d) & (den_lin_d > 0) & interior
    max_rel_err_d = np.max(np.abs(res_lin_d[mask_d]) / (den_lin_d[mask_d] + 1e-30)) if np.any(mask_d) else np.nan   # nan if no node in the window (as the other diagnostics)
    print(f"  Linear residual dimensionless   : {max_rel_err_d:.3e}")

    # --- Save to txt --- 
    dim_file  = os.path.join(results_directory, f"Momentum_dimensional_omega2_{omega2_value:.4f}_Am_{Am:g}_x_cut_low_{x_cut_low:.4g}_x_cut_sup_{x_cut_sup:.4g}.txt")
    norm_file = os.path.join(results_directory, f"Momentum_dimensionless_omega2_{omega2_value:.4f}_Am_{Am:g}_x_cut_low_{x_cut_low:.4g}_x_cut_sup_{x_cut_sup:.4g}.txt")

    header_meta = (
        f"Am (amplitude ΔR/R) = {Am:.6g}\n"
        f"x_cut_low= {x_cut_low:.6g}\n"
        f"x_cut_sup= {x_cut_sup:.6g}\n"
        f"omega2 = {float(omega2):.10e}\n"
    )    

    header_dim  =header_meta+ "\tr\tx\tTermMI\tTermMII\tTermMIII\tTermMIV\tTermMV\tTermMVI\tTermMVII"
    data_dim    = np.column_stack([r_nodes_grid, x_nodes_grid, TermMI, TermMII, TermMIII, TermMIV, TermMV, TermMVI, TermMVII])
    np.savetxt(dim_file, data_dim, header=header_dim, delimiter="\t", fmt="%.8e")

    header_norm = header_meta+"\tr\tx\tTermMId\tTermMIId\tTermMIIId\tTermMIVd\tTermMVd\tTermMVId\tTermMVIId"
    data_norm   = np.column_stack([r_nodes_grid, x_nodes_grid, TermMId, TermMIId, TermMIIId, TermMIVd, TermMVd, TermMVId, TermMVIId])
    np.savetxt(norm_file, data_norm, header=header_norm, delimiter="\t", fmt="%.8e")

    return (
        terms_motion_dimensional,
        terms_motion_dimensionless,
        term_factors_motion_dimensional,
        term_factors_motion_dimensionless,
        terms_motion_order,
        motion_latex_labels,
        factor_labels_motion
    )

#-------------------------------------------------------------------------------------------

#-------------------------------------------------------------------------------------------
# NL: EII,EIV,EV,EVII,EIX,EX
def terms_energy(
    r_nodes_grid, rho0_in_r_nodes, drho0_dr,
    rhop, drhop_dr, xir, dp0_dr, dpp_dr, p0_in_r_nodes,
    rho0_norm, rhop_norm, drho0_dr_norm, drhop_dr_norm, xir_norm,
    dp0_dr_norm, dpp_dr_norm, p0_norm, pp, pp_norm, Gamma10_r,
    R_in, M_in, omega2, G, results_directory,Am,x_cut_low, x_cut_sup,Gamma1p=None
):
    """
    Terms of the adiabatic energy equation to 2nd order, for a radial mode (l = 0).
 
    Derivation:
      Exact adiabatic equation:  rho Dp/Dt = Gamma1 p Drho/Dt,  D/Dt = d/dt + v d/dr
      p = p0 + p', rho = rho0 + rho':
        (rho0 + rho')(dp'/dt + v dp0/dr + v dp'/dr) = Gamma1 (p0 + p')(drho'/dt + v drho0/dr + v drho'/dr)
      With d/dt -> i sigma, v = i sigma xi, dividing by i sigma:
        (rho0 + rho')(p' + xi dp0/dr + xi dp'/dr) = Gamma1 (p0 + p')(rho' + xi drho0/dr + xi drho'/dr)
      Products of three perturbations (rho' xi dp'/dr, p' xi drho'/dr) are 3rd order: neglected.
 
    Terms (all on one side, = 0):
      1st order:  EI = rho0 p'   EIII = rho0 xi dp0/dr   EVI = -Gamma1 p0 rho'   EVIII = -Gamma1 p0 xi drho0/dr
                  (together: rho0 dp - Gamma1 p0 drho = 0, i.e. dp/p0 = Gamma1 drho/rho0, Lagrangian)
      2nd order:  EII = Am Y00 rho' p'   EIV = Am Y00 rho0 xi dp'/dr   EV = Am Y00 rho' xi dp0/dr
                  EVII = -Am Y00 Gamma1 rho' p'   EIX = -Am Y00 Gamma1 p0 xi drho'/dr
                  EX = -Am Y00 Gamma1 p' xi drho0/dr
      Dimensionless (_d): the whole equation times R^7/(G M^3).
 
    Approximations:
      - Only products of the LINEAR solution; 3rd-order products neglected.
      - |e^{i sigma t}| = 1 for the quadratic terms (upper bound; see terms_continuity).
      - Adiabatic, and Gamma1 NOT perturbed, UNLESS Gamma1p is given (with_Gamma1p=True in
        build_terms_for_equation: the *_Gamma1p variants). In the ionization zones Gamma1 changes strongly
        with T and rho, so the perturbation of Gamma1 may matter exactly there. With Gamma1p:
        Gamma1 = Gamma10 + Am Y00 Gamma1', which adds two 2nd-order terms:
            EXI  = -Am Y00 Gamma1' p0 rho'              EXII  = -Am Y00 Gamma1' p0 xi drho0/dr
        (Gamma1' p' products are 3rd order: neglected). Gamma1' comes from solver_grid_variables
        (path "p" of gamma1_prime.py: an ORDER-OF-MAGNITUDE estimate in superadiabatic layers).

    Check: with RHOP_METHOD = "Unno" the linear residual EI + EIII + EVI + EVIII is ZERO BY
    CONSTRUCTION (rho' Unno, Eq. 14.1, comes from the adiabatic relation itself; checked on
    24-09-2026: 1e-10 even with fake eigenfunctions). With "Poisson" it is a real test.
    """
    os.makedirs(results_directory, exist_ok=True)

    x_nodes = r_nodes_grid / R_in
    Y_0_0 = 1/np.sqrt(4*np.pi)

    ones = np.ones_like(r_nodes_grid)
    omega2_value = float(omega2)

    # --- Dimensional terms ---
    TermEI    = rho0_in_r_nodes  * pp
    TermEII   = Am * Y_0_0 * rhop * pp                               # 2nd order
    TermEIII  = rho0_in_r_nodes * xir * dp0_dr
    TermEIV   = Am * Y_0_0 * rho0_in_r_nodes * xir * dpp_dr          # 2nd order
    TermEV    = Am * Y_0_0 * rhop * xir * dp0_dr                     # 2nd order
    TermEVI   = -Gamma10_r * p0_in_r_nodes * rhop
    TermEVII  = - Am * Y_0_0 * Gamma10_r * rhop * pp                  # 2nd order
    TermEVIII = -Gamma10_r * p0_in_r_nodes * xir * drho0_dr
    TermEIX   = -Am * Y_0_0 * Gamma10_r * p0_in_r_nodes * xir * drhop_dr  # 2nd order
    TermEX    = -Am * Y_0_0 * Gamma10_r * pp * xir * drho0_dr              # 2nd order

    # --- Dimensionless terms ---
    TermEId    = rho0_norm  * pp_norm
    TermEIId   = Am * Y_0_0 * rhop_norm * pp_norm                          # 2nd order
    TermEIIId  = rho0_norm * xir_norm * dp0_dr_norm
    TermEIVd   = Am * Y_0_0 * rho0_norm * xir_norm * dpp_dr_norm           # 2nd order
    TermEVd    = Am * Y_0_0 * rhop_norm * xir_norm * dp0_dr_norm           # 2nd order
    TermEVId   = -Gamma10_r * p0_norm * rhop_norm
    TermEVIId  = -Am * Y_0_0 * Gamma10_r * rhop_norm * pp_norm             # 2nd order
    TermEVIIId = -Gamma10_r * p0_norm * xir_norm * drho0_dr_norm
    TermEIXd   = -Am * Y_0_0 * Gamma10_r * p0_norm * xir_norm * drhop_dr_norm  # 2nd order
    TermEXd    = - Am * Y_0_0 * Gamma10_r * pp_norm * xir_norm * drho0_dr_norm   # 2nd order

    # --- Dictionaries ---
    terms_energy_dimensional = {
        'TermEI': TermEI, 'TermEII': TermEII, 'TermEIII': TermEIII, 'TermEIV': TermEIV,
        'TermEV': TermEV, 'TermEVI': TermEVI, 'TermEVII': TermEVII, 'TermEVIII': TermEVIII,
        'TermEIX': TermEIX, 'TermEX': TermEX
    }

    terms_energy_dimensionless = {
        'TermEId': TermEId, 'TermEIId': TermEIId, 'TermEIIId': TermEIIId, 'TermEIVd': TermEIVd,
        'TermEVd': TermEVd, 'TermEVId': TermEVId, 'TermEVIId': TermEVIId, 'TermEVIIId': TermEVIIId,
        'TermEIXd': TermEIXd, 'TermEXd': TermEXd
    }

    terms_energy_order = {
        **{k:'1st order' for k in ['TermEI','TermEIII','TermEVI','TermEVIII']},
        **{k:'2nd order' for k in ['TermEII','TermEIV','TermEV','TermEVII','TermEIX','TermEX']},
        **{k:'1st order' for k in ['TermEId','TermEIIId','TermEVId','TermEVIIId']},
        **{k:'2nd order' for k in ['TermEIId','TermEIVd','TermEVd','TermEVIId','TermEIXd','TermEXd']}
    }

    energy_latex_labels = {
        'TermEI':   r"EI: $\rho_0 p^{\prime}$",
        'TermEII':  r"EII: $\frac{A}{\sqrt{4\pi}}\rho^{\prime} p^{\prime}$",
        'TermEIII': r"EIII: $\rho_0\xi_r \frac{\partial p_0}{\partial r}$",
        'TermEIV':  r"EIV: $\frac{A}{\sqrt{4\pi}} \rho_0 \xi_r \frac{\partial p^{\prime}}{\partial r}$",
        'TermEV':   r"EV: $\frac{A}{\sqrt{4\pi}}\rho^{\prime} \xi_r \frac{\partial p_0}{\partial r}$",
        'TermEVI':  r"EVI: $-\Gamma_{1,0} p_0 \rho^{\prime}$",
        'TermEVII': r"EVII: $-\frac{A}{\sqrt{4\pi}}\Gamma_{1,0} \rho^{\prime} p^{\prime}$",
        'TermEVIII':r"EVIII: $-\Gamma_{1,0} p_0 \xi_r \frac{\partial \rho_0}{\partial r}$",
        'TermEIX':  r"EIX: $-\frac{A}{\sqrt{4\pi}}\Gamma_{1,0} p_0 \xi_r \frac{\partial \rho^{\prime}}{\partial r}$",
        'TermEX':   r"EX: $-\frac{A}{\sqrt{4\pi}}\Gamma_{1,0} p^{\prime} \xi_r \frac{\partial \rho_0}{\partial r}$",

        'TermEId':    r"EId: $\hat{\rho}_0\,\hat{p}'$",
        'TermEIId':   r"EIId: $\frac{A}{\sqrt{4\pi}}\,\hat{\rho}'\,\hat{p}'$",
        'TermEIIId':  r"EIIId: $\hat{\rho}_0\,\hat{\xi}_r\,\frac{\partial \hat{p}_0}{\partial \hat{r}}$",
        'TermEIVd':   r"EIVd: $\frac{A}{\sqrt{4\pi}}\,\hat{\rho}_0\,\hat{\xi}_r\,\frac{\partial \hat{p}'}{\partial \hat{r}}$",
        'TermEVd':    r"EVd: $\frac{A}{\sqrt{4\pi}}\,\hat{\rho}'\,\hat{\xi}_r\,\frac{\partial \hat{p}_0}{\partial \hat{r}}$",
        'TermEVId':   r"EVId: $-\Gamma_{1,0}\,\hat{p}_0\,\hat{\rho}'$",
        'TermEVIId':  r"EVIId: $-\frac{A}{\sqrt{4\pi}}\,\Gamma_{1,0}\,\hat{\rho}'\,\hat{p}'$",
        'TermEVIIId': r"EVIIId: $-\Gamma_{1,0}\,\hat{p}_0\,\hat{\xi}_r\,\frac{\partial \hat{\rho}_0}{\partial \hat{r}}$",
        'TermEIXd':   r"EIXd: $-\frac{A}{\sqrt{4\pi}}\,\Gamma_{1,0}\,\hat{p}_0\,\hat{\xi}_r\,\frac{\partial \hat{\rho}'}{\partial \hat{r}}$",
        'TermEXd':    r"EXd: $-\frac{A}{\sqrt{4\pi}}\,\Gamma_{1,0}\,\hat{p}'\,\hat{\xi}_r\,\frac{\partial \hat{\rho}_0}{\partial \hat{r}}$"
    }


    # KEEP
    # 'TermEId':   r"$Term\ EId:\ \rho_0(r) p^{\prime}(r)|_{d}$",
    #     'TermEIId':  r"$Term\ EIId:\ A \frac{1}{\sqrt{4\pi}}\rho^{\prime}(r) p^{\prime}(r)|_{d}\quad (\text{2nd order})$",
    #     'TermEIIId': r"$Term\ EIIId:\ \rho_0(r)\xi_r \frac{\partial p_0(r)}{\partial r}|_{d}$",
    #     'TermEIVd':  r"$Term\ EIVd:\ A \frac{1}{\sqrt{4\pi}} \rho_0(r) \xi_r \frac{\partial p^{\prime}(r)}{\partial r}|_{d}\quad (\text{2nd order})$",
    # 'TermEVd':   r"$Term\ EVd:\ A \frac{1}{\sqrt{4\pi}}\rho^{\prime}(r) \xi_r \frac{\partial p_0(r)}{\partial r}|_{d}\quad (\text{2nd order})$",
    #  'TermEVId':  r"$Term\ EVId:\ -\Gamma_{10} p_0(r) \rho^{\prime}(r)|_{d}$",
    #  'TermEVIId': r"$Term\ EVIId:\ - A \frac{1}{\sqrt{4\pi}}\Gamma_{10} \rho^{\prime}(r) p^{\prime}(r)|_{d}\quad (\text{2nd order})$",
    #     'TermEVIIId':r"$Term\ EVIIId:\ -\Gamma_{10} p_0(r) \xi_r \frac{\partial \rho_0(r)}{\partial r}|_{d}$",
    #     'TermEIXd':  r"$Term\ EIXd:\ - A \frac{1}{\sqrt{4\pi}}\Gamma_{10} p_0(r) \xi_r \frac{\partial \rho^{\prime}(r)}{\partial r}|_{d}\ (\text{2nd order})$",


    factor_labels_energy = {
        "xir": r"$\xi_r$", "xir_norm": r"$\hat{\xi}_r$",
        "rho0_in_r_nodes": r"$\rho_0$", "rho0_norm": r"$\hat{\rho}_0$",
        "rhop": r"$\rho'$", "rhop_norm": r"$\hat{\rho}'$",
        "drho0_dr": r"$\partial_r \rho_0$", "drho0_dr_norm": r"$\partial_{\hat r}\hat{\rho}_0$",
        "drhop_dr": r"$\partial_r \rho'$", "drhop_dr_norm": r"$\partial_{\hat r}\hat{\rho}'$",
        "p0_in_r_nodes": r"$p_0$", "p0_norm": r"$\hat{p}_0$",
        "pp": r"$p'$", "pp_norm": r"$\hat{p}'$",
        "dp0_dr": r"$\partial_r p_0$", "dp0_dr_norm": r"$\partial_{\hat r}\hat{p}_0$",
        "dpp_dr": r"$\partial_r p'$", "dpp_dr_norm": r"$\partial_{\hat r}\hat{p}'$",
        "Gamma10_r": r"$\Gamma_{1,0}$",
        "Y_0_0": r"$Y_{00}$",
        "A": r"$A$",
    }

    # --- Factors  ---
    term_factors_energy_dimensional = {
        'TermEI':    {'rho0_in_r_nodes': rho0_in_r_nodes, 'pp': pp},
        'TermEII':   {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'rhop': rhop, 'pp': pp},  # 2nd
        'TermEIII':  {'rho0_in_r_nodes': rho0_in_r_nodes, 'xir': xir, 'dp0_dr': dp0_dr},
        'TermEIV':   {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'rho0_in_r_nodes': rho0_in_r_nodes, 'xir': xir, 'dpp_dr': dpp_dr},  # 2nd
        'TermEV':    {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'rhop': rhop, 'xir': xir, 'dp0_dr': dp0_dr},  # 2nd
        'TermEVI':   {'Gamma10_r': -Gamma10_r*ones, 'p0_in_r_nodes': p0_in_r_nodes, 'rhop': rhop},
        'TermEVII':  {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'Gamma10_r':- Gamma10_r*ones, 'rhop': rhop, 'pp': pp},  # 2nd
        'TermEVIII': {'Gamma10_r': -Gamma10_r*ones, 'p0_in_r_nodes': p0_in_r_nodes, 'xir': xir, 'drho0_dr': drho0_dr},
        'TermEIX':   {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'Gamma10_r':- Gamma10_r*ones, 'p0_in_r_nodes': p0_in_r_nodes, 'xir': xir, 'drhop_dr': drhop_dr},  # 2nd
        'TermEX':    {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'Gamma10_r':- Gamma10_r*ones, 'pp': pp, 'xir': xir, 'drho0_dr': drho0_dr}  # 2nd
    }

    term_factors_energy_dimensionless = {
        'TermEId':    {'rho0_norm': rho0_norm, 'pp_norm': pp_norm},
        'TermEIId':   {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'rhop_norm': rhop_norm, 'pp_norm': pp_norm},  # 2nd
        'TermEIIId':  {'rho0_norm': rho0_norm, 'xir_norm': xir_norm, 'dp0_dr_norm': dp0_dr_norm},
        'TermEIVd':   {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'rho0_norm': rho0_norm, 'xir_norm': xir_norm, 'dpp_dr_norm': dpp_dr_norm},  # 2nd
        'TermEVd':    {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'rhop_norm': rhop_norm, 'xir_norm': xir_norm, 'dp0_dr_norm': dp0_dr_norm},  # 2nd
        'TermEVId':   {'Gamma10_r': -Gamma10_r*ones, 'p0_norm': p0_norm, 'rhop_norm': rhop_norm},
        'TermEVIId':  {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'Gamma10_r':- Gamma10_r*ones, 'rhop_norm': rhop_norm, 'pp_norm': pp_norm},  # 2nd
        'TermEVIIId': {'Gamma10_r': -Gamma10_r*ones, 'p0_norm': p0_norm, 'xir_norm': xir_norm, 'drho0_dr_norm': drho0_dr_norm},
        'TermEIXd':   {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'Gamma10_r':- Gamma10_r*ones, 'p0_norm': p0_norm, 'xir_norm': xir_norm, 'drhop_dr_norm': drhop_dr_norm},  # 2nd
        'TermEXd':    {'A': Am*ones,'Y_0_0': Y_0_0*ones, 'Gamma10_r':- Gamma10_r*ones, 'pp_norm': pp_norm, 'xir_norm': xir_norm, 'drho0_dr_norm': drho0_dr_norm}  # 2nd
    }

    # --- Optional Gamma1' terms (only if Gamma1p is given: the *_Gamma1p variants) ---
    # If Gamma1 is not frozen: Gamma1 = Gamma10 + Am Y00 Gamma1'. In the right-hand side of the energy
    # equation, Gamma1 p0 (rho' + xi drho0/dr), this adds two 2nd-order terms (moved to the left, hence
    # the minus sign, same convention as TermEVII / TermEX). Gamma1' is dimensionless, so the SAME
    # array multiplies the dimensional and the dimensionless forms.
    if Gamma1p is not None:
        # dimensional terms
        TermEXI   = -Am * Y_0_0 * Gamma1p * p0_in_r_nodes * rhop                 # 2nd order
        TermEXII  = -Am * Y_0_0 * Gamma1p * p0_in_r_nodes * xir * drho0_dr       # 2nd order
        # dimensionless terms
        TermEXId  = -Am * Y_0_0 * Gamma1p * p0_norm * rhop_norm                  # 2nd order
        TermEXIId = -Am * Y_0_0 * Gamma1p * p0_norm * xir_norm * drho0_dr_norm   # 2nd order

        # add them to the dicts of terms: from here on, every metric of run_model sees them
        terms_energy_dimensional['TermEXI'] = TermEXI
        terms_energy_dimensional['TermEXII'] = TermEXII
        terms_energy_dimensionless['TermEXId'] = TermEXId
        terms_energy_dimensionless['TermEXIId'] = TermEXIId

        # order (both are 2nd order) and LaTeX label of each new term
        for k in ('TermEXI', 'TermEXII', 'TermEXId', 'TermEXIId'):
            terms_energy_order[k] = '2nd order'
            energy_latex_labels[k] = Gamma1p_LABELS[k]

        # factors of each term (the minus sign goes inside Gamma1p, as with 'Gamma10_r': -Gamma10_r)
        term_factors_energy_dimensional['TermEXI'] = {'A': Am*ones, 'Y_0_0': Y_0_0*ones, 'Gamma1p': -Gamma1p,
                                                      'p0_in_r_nodes': p0_in_r_nodes, 'rhop': rhop}
        term_factors_energy_dimensional['TermEXII'] = {'A': Am*ones, 'Y_0_0': Y_0_0*ones, 'Gamma1p': -Gamma1p,
                                                       'p0_in_r_nodes': p0_in_r_nodes, 'xir': xir, 'drho0_dr': drho0_dr}
        term_factors_energy_dimensionless['TermEXId'] = {'A': Am*ones, 'Y_0_0': Y_0_0*ones, 'Gamma1p': -Gamma1p,
                                                         'p0_norm': p0_norm, 'rhop_norm': rhop_norm}
        term_factors_energy_dimensionless['TermEXIId'] = {'A': Am*ones, 'Y_0_0': Y_0_0*ones, 'Gamma1p': -Gamma1p,
                                                          'p0_norm': p0_norm, 'xir_norm': xir_norm, 'drho0_dr_norm': drho0_dr_norm}
        factor_labels_energy['Gamma1p'] = r"$\Gamma_1'$"          # label of the new factor in the factor plots

    # --- Diagnostics  ---
    res_lin = TermEI + TermEIII + TermEVI + TermEVIII
    den_lin = (np.abs(TermEI) + np.abs(TermEIII) + np.abs(TermEVI) + np.abs(TermEVIII) + 1e-30)
    interior = (x_nodes >= x_cut_low) & (x_nodes <= x_cut_sup)
    mask = np.isfinite(res_lin) & np.isfinite(den_lin) & (den_lin > 0) & interior

    mag_2nd = (np.abs(TermEII) + np.abs(TermEIV) + np.abs(TermEV) +
               np.abs(TermEVII) + np.abs(TermEIX) + np.abs(TermEX))
    if Gamma1p is not None:
        mag_2nd = mag_2nd + np.abs(TermEXI) + np.abs(TermEXII)     # the Gamma1' terms also count as 2nd order
    
    mask2 = np.isfinite(mag_2nd) & np.isfinite(den_lin) & (den_lin > 0) & interior

    if np.any(mask):                                                    # at least one valid node in the window
        relative_residual = np.abs(res_lin[mask]) / den_lin[mask]       # |sum of linear terms| / sum of |linear terms|
        max_rel_err = np.max(relative_residual)
        x_worst_residual = x_nodes[mask][np.argmax(relative_residual)]  # x of the node with the largest residual
    else:
        max_rel_err, x_worst_residual = np.nan, np.nan
    if np.any(mask2):
        nl_over_l = mag_2nd[mask2] / den_lin[mask2]                     # sum of |2nd-order| / sum of |1st-order|
        median_ratio = np.median(nl_over_l)
        max_ratio = np.max(nl_over_l)
        x_worst_ratio = x_nodes[mask2][np.argmax(nl_over_l)]            # x of the node with the largest NL/L
    else:
        median_ratio, max_ratio, x_worst_ratio = np.nan, np.nan, np.nan
    # Python note: np.argmax gives the POSITION of the largest value inside the masked array; x_nodes[mask]
    #   are the x of those same nodes, so x_nodes[mask][position] is the x where the maximum happens

    print("\nEnergy diagnostics")
    print("────────────────────────────────────────────────────────────────────────")
    print(f"  Linear residual (max rel. err) : {max_rel_err:10.3e}   at x = {x_worst_residual:.5f}   (zero by construction with rho' Unno: only a test with Poisson)")
    print(f"  2nd/1st order ratio (median)   : {median_ratio:10.3e}")
    print(f"  2nd/1st order ratio (max)      : {max_ratio:10.3e}   at x = {x_worst_ratio:.5f}")
    print("────────────────────────────────────────────────────────────────────────\n")
    
    # --- Save to txt  ---
    dim_file  = os.path.join(results_directory, f"Energy_dimensional_omega2_{omega2_value:.4f}_Am_{Am:g}_x_cut_low_{x_cut_low:.4g}_x_cut_sup_{x_cut_sup:.4g}.txt")
    norm_file = os.path.join(results_directory, f"Energy_dimensionless_omega2_{omega2_value:.4f}_Am_{Am:g}_x_cut_low_{x_cut_low:.4g}_x_cut_sup_{x_cut_sup:.4g}.txt")

    header_meta = (
        f"Am (amplitude ΔR/R) = {Am:.6g}\n"
        f"x_cut_low= {x_cut_low:.6g}\n"
        f"x_cut_sup= {x_cut_sup:.6g}\n"
        f"omega2 = {float(omega2):.10e}\n"
    )      

    header_meta = header_meta + f"Gamma1p_terms = {Gamma1p is not None}\n"     # record of the switch inside the file

    # column names and columns, built side by side so that they can never get out of step
    names_dim = "\tr\tx\tTermEI\tTermEII\tTermEIII\tTermEIV\tTermEV\tTermEVI\tTermEVII\tTermEVIII\tTermEIX\tTermEX"
    cols_dim = [r_nodes_grid, x_nodes,
                TermEI, TermEII, TermEIII, TermEIV, TermEV, TermEVI, TermEVII, TermEVIII, TermEIX, TermEX]
    names_norm = "\tr\tx\tTermEId\tTermEIId\tTermEIIId\tTermEIVd\tTermEVd\tTermEVId\tTermEVIId\tTermEVIIId\tTermEIXd\tTermEXd"
    cols_norm = [r_nodes_grid, x_nodes,
                 TermEId, TermEIId, TermEIIId, TermEIVd, TermEVd, TermEVId, TermEVIId, TermEVIIId, TermEIXd, TermEXd]
    if Gamma1p is not None:                                                    # the 2 Gamma1' columns at the end
        names_dim = names_dim + "\tTermEXI\tTermEXII"
        cols_dim = cols_dim + [TermEXI, TermEXII]
        names_norm = names_norm + "\tTermEXId\tTermEXIId"
        cols_norm = cols_norm + [TermEXId, TermEXIId]

    np.savetxt(dim_file, np.column_stack(cols_dim), header=header_meta + names_dim, delimiter="\t", fmt="%.8e")
    np.savetxt(norm_file, np.column_stack(cols_norm), header=header_meta + names_norm, delimiter="\t", fmt="%.8e")

    return (
        terms_energy_dimensional,
        terms_energy_dimensionless,
        term_factors_energy_dimensional,
        term_factors_energy_dimensionless,
        terms_energy_order,
        energy_latex_labels,
        factor_labels_energy
    )


# ---------------------------------------------------------------
def build_terms_for_equation(eq, *, v, Am, outdir, x_cut_low=None, x_cut_sup=None, with_Gamma1p=False):
    """
    Bridge between the dict v (output of grid_functions.solver_grid_variables) and
    terms_continuity / terms_motion / terms_energy. For Energy, with_Gamma1p=True passes v["Gamma1p"]
    and Energy gets the 2 Gamma1' terms (EXI, EXII); with_Gamma1p=False (default) -> the 10 usual terms.
    This is the ONLY entry point used by run_model.
 
    Parameters
    ----------
    eq : str
        "Continuity", "Momentum" or "Energy".
    v : dict
        Output of solver_grid_variables (cgs, _norm and _meta).
    Am : float
        Surface amplitude (see the ATTENTION note on Y00 and Am in the module docstring).
    outdir : str
        Folder for the txt files of the terms.
    x_cut_low, x_cut_sup : float, optional
        Only used in the internal diagnostics of those functions (the analysis uses masks).
        Default X_CUT_LOW, X_CUT_SUP (config).
    with_Gamma1p : bool, optional
          Only for Energy: True adds the 2 Gamma1' terms EXI, EXII (the *_Gamma1p variants of
          config.VARIANTS). Default False (Gamma1 frozen).
 
    Returns
    -------
    The same 7-tuple as the terms_* functions:
        (terms_dim, terms_dimless, factors_dim, factors_dimless, order, labels, factor_labels)
 
    """
    if x_cut_low is None:
        window_low = X_CUT_LOW
    else:
        window_low = x_cut_low
    if x_cut_sup is None:
        window_high = X_CUT_SUP
    else:
        window_high = x_cut_sup

    meta = v["_meta"]
    common = dict(r_nodes_grid=v["r"], rho0_in_r_nodes=v["rho0"], drho0_dr=v["drho0_dr"],
                  rhop=v["rhop"], drhop_dr=v["drhop_dr"], xir=v["xir"],
                  rho0_norm=v["rho0_norm"], rhop_norm=v["rhop_norm"], drho0_dr_norm=v["drho0_dr_norm"],
                  drhop_dr_norm=v["drhop_dr_norm"], xir_norm=v["xir_norm"],
                  R_in=meta["Rstar"], omega2=meta["omega2"], results_directory=outdir,
                  Am=Am, x_cut_low=window_low, x_cut_sup=window_high)
    if eq == "Continuity":
        return terms_continuity(dxir_dr=v["dxir_dr"], dxir_dr_norm=v["dxir_dr_norm"], **common)
    if eq == "Momentum":
        return terms_motion(dxir_dr=v["dxir_dr"], dxir_dr_norm=v["dxir_dr_norm"],
                            dpp_dr=v["dpp_dr"], dphip_dr=v["dphip_dr"], dphi0_dr=v["dphi0_dr"],
                            dpp_dr_norm=v["dpp_dr_norm"], dphip_dr_norm=v["dphip_dr_norm"], dphi0_dr_norm=v["dphi0_dr_norm"],
                            M_in=meta["Mstar"], G=meta["G"], **common)
    if eq == "Energy":
        if with_Gamma1p:
            Gamma1p = v["Gamma1p"]          # Gamma1' from solver_grid_variables -> 12 Energy terms (10 + EXI, EXII)
        else:
            Gamma1p = None                  # Gamma1 frozen (Gamma1' = 0) -> the 10 usual Energy terms
        return terms_energy(dp0_dr=v["dp0_dr"], dpp_dr=v["dpp_dr"], p0_in_r_nodes=v["p0"],
                            dp0_dr_norm=v["dp0_dr_norm"], dpp_dr_norm=v["dpp_dr_norm"], p0_norm=v["p0_norm"],
                            pp=v["pp"], pp_norm=v["pp_norm"], Gamma10_r=v["Gamma10"], Gamma1p=Gamma1p,
                            M_in=meta["Mstar"], G=meta["G"], **common)
    raise ValueError(f"unknown equation: {eq!r} (use 'Continuity', 'Momentum' or 'Energy')")
 