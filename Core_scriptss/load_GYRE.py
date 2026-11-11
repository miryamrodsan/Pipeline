"""
load_GYRE.py

Purpose:
    Read a pulsation file in GYRE/MESA format (.GYRE) and return the "model
    dict" (same 20 keys as load_MESA and load_CESAM). Everything is already at
    the FACES and in cgs: nothing to interpolate.

File format (GYRE docs, "MESA file format"; MESA calls it 'GYRE' format):
    line 1  : n_points  M  R  L  version
    columns (versions 0.19, 1.00, 1.01, 1.20 share the first 11):
      1 k   2 r   3 M_r (or w = M_r/(M - M_r) in the OLD versions 0.01 and 0.19)   4 L_r
      5 P   6 T   7 rho   8 nabla   9 N^2   10 Gamma_1   11 nabla_ad   ...
    Version 0.01 is NOT supported: no version in line 1, and column 10 is c_V, not Gamma_1.
    Only the versions in KNOWN_VERSIONS are accepted; to add a new one, check its columns first.
    MESA default since r24.03.1: version 1.01 (MESA control gyre_data_schema).
    One line per grid point, centre -> surface. If the file includes the point r = 0, it is dropped.
    All values are at the FACES: MESA interpolates the cell-centre values when it writes
    the file (see the MESA control interpolate_rho_for_pulse_data), so no cell2face here.

Conventions:
    - The file has no G, Teff, age or composition. G is passed as an argument
      (the G of the MESA version that wrote the file); Teff is computed from L
      and R; Age, XC, X_surface, X_initial, Z0. are NaN unless prof_path (the MESA profile of the
      SAME model) is given.
    - The file includes some atmosphere: x_max ~ 1.003.
    - Checked on 24-09-2026 with check_hse_mesa.py (BC I, TIC_274070426): HSE residual
      median 8e-5 (interior) and 2.5e-6 (envelope), so the values ARE at the faces and
      no cell2face is needed. In the atmosphere (x > 1) the residual rises smoothly to
      ~6e-3; X_CUT_SUP = 0.9999 removes those 289 points.
    - Files written with add_double_points_to_pulse_data (repeated r at discontinuities)
      are rejected: r must be strictly increasing.
    - G: the .GYRE has no G, and the .prof of BC I-III has no grav column, so G cannot be measured from
      the files. BC I-III were written by MESA r24.08.1 (CODATA 2018 constants), so the default
      G_NOMINAL is the right G for them (checked 09-10-2026 with check_bc_prof.py). For a .GYRE from an
      older MESA, pass its G explicitly (see G_NOMINAL).

Main functions:
    load_model : read + Unno coefficients + sanity checks.

Depends on:
    numpy, config (VG_SURFACE_MIN, RSUN, LSUN, MSUN, SIGMA_SB), mesa_reader (only if prof_path is given).

Used by:
    run_model.py (MODEL_CODE = "GYRE"), test_models.py.

History:
    2026-08-27  created.
    2026-09-15  simplified to intermediate level: header and columns assigned
                line by line, ternary for Mr -> if/else, asserts -> ValueError.
    2026-09-24  reviewed: comments in English, template docstrings; argsort replaced
                by a check that r increases; Z0 and XC from the MESA header (as load_MESA).
                BUG FIXED: M_r vs w is now decided by the version number. The old test
                (last value <= 1.001 Mstar) was always true, because w is dimensionless
                and Mstar is in grams, so w files (version 0.19) were read as M_r.
    2026-10-08  review: the config imports in one line, with what each constant is used for.
                New check (as in MESA): the first point must have r > 0 and m > 0.
                The reading checks (m never decreases, Mr(surface) = Mstar) moved to step 1,
                as in MESA and CESAM; Mr(surface) = Mstar written as Mr[-1] / Mstar (as CESAM)
                instead of c1[-1] / x[-1]^3 (the same quantity, inverted). To do added.
                No change in the results (check_loader_unchanged: GYRE 3/3 identical).

To do:
    - G_NOMINAL (6.67430e-8, CODATA 2018): check in const_def.f90 from which MESA release it is
      standard_cgrav (the same question as in load_MESA).
    - Tolerances written by hand (Rstar vs r_max 1e-2, Mr(surface) 1e-4, U(centre) 0.05, U(surface) 1e-3,
      .prof vs .GYRE 1e-3). Each loader keeps its own checks and tolerances (decision 08-10-2026).

Last check: 08-11-2026
"""
import numpy as np                                           # arrays and maths
from config import VG_SURFACE_MIN, RSUN, LSUN, MSUN, SIGMA_SB   # common constants of the project (see config.py)
# VG_SURFACE_MIN : minimum Vg near the photosphere (sanity check at the end of load_model)
# LSUN, SIGMA_SB : Lum_Lsun and Teff of the header (only informative)
# RSUN, MSUN     : only with prof_path (to compare the .prof with the .GYRE), and copied into model["const"]
from load_MESA import initial_X_from_history   # same search as load_MESA (one function, written once)

# G is NOT taken from config: it must be the G of the MESA version that wrote the file (argument G of load_model)
G_NOMINAL = 6.67430e-8      # gravitational constant, cm^3 g^-1 s^-2 (CODATA 2018 = MESA >= r12115). For older MESA files pass G=6.67428e-8

# GYRE format versions whose columns were checked in the GYRE docs (24-09-2026).
# In all of them: 2 r, 3 M_r (w in 0.19), 5 P, 6 T, 7 rho, 9 N^2, 10 Gamma_1
KNOWN_VERSIONS = (19, 100, 101, 120)

# ---------------------------------------------------------------
def load_model(path, G=G_NOMINAL, prof_path=None):
    """
    Read a .GYRE file and return the model dict (see the module header).

    Parameters
    ----------
    path : str
        Full path of the .GYRE file.
    G : float, optional
        Gravitational constant used by the MESA version that wrote the file,
        cm^3 g^-1 s^-2. Default G_NOMINAL (MESA >= r12115).
    prof_path : str or None, optional
        The MESA .prof/.data of the SAME model. Only used for the header
        (X_c, X_0, Z_0, age, version); it also checks that M and R match the .GYRE.

    Returns
    -------
    model : dict
        Same 20 keys as load_CESAM.load_model. Extra header keys: x_max,
        gyre_version, const_source (+ mesa_version, num_zones_mesa with prof_path).

    Notes
    -----
    Unno et al. (1989), 2nd ed.: A* = r N2 / g (18.21), Vg and U (18.18), c1 (18.19).
    """
    with open(path) as gyre_file:
        line_1_values = gyre_file.readline().split()   # line 1 only: n_points  M  R  L  version
    if len(line_1_values) < 5:                 # format 0.01 has no version number in line 1
        raise ValueError("no version number in line 1 (GYRE format 0.01?): not supported")
    num_points = int(line_1_values[0])         # number of mesh points
    Mstar = float(line_1_values[1])            # total mass, g
    Rstar = float(line_1_values[2])            # photospheric radius, cm
    Lum = float(line_1_values[3])              # luminosity, erg/s
    version = int(line_1_values[4])            # GYRE file format version (e.g. 100, 101)
    if version not in KNOWN_VERSIONS:          # unknown version: its columns may be in a different order
        raise ValueError(f"GYRE format version {version} not checked: compare its columns with the "
                         f"GYRE docs ('MESA file format') and, if they match, add it to KNOWN_VERSIONS")

    gyre_table = np.loadtxt(path, skiprows=1)   # the whole table of numbers, skipping line 1
    if gyre_table.shape[0] != num_points:
        raise ValueError(f"the header says {num_points} points, the file has {gyre_table.shape[0]}")

    # --- 1) Columns (all at FACES), centre -> surface, without the point r = 0 ---
    if gyre_table[0, 1] == 0:                   # the file starts at the centre (r = 0): drop that point
        gyre_table = gyre_table[1:]
    if not np.all(np.diff(gyre_table[:, 1]) > 0):   # r must always increase (the format is centre -> surface)
        raise ValueError("r is not strictly increasing: repeated points (add_double_points_to_pulse_data?) or wrong order")
    rstar = gyre_table[:, 1]              # col 2: r, cm
    mass_column = gyre_table[:, 2]        # col 3: M_r, or w = M_r/(M - M_r) in the OLD versions 0.01 and 0.19
    p0 = gyre_table[:, 4]                 # col 5: P, dyn/cm^2
    T0 = gyre_table[:, 5]                 # col 6: T, K
    rho0 = gyre_table[:, 6]               # col 7: rho, g/cm^3
    brunt2 = gyre_table[:, 8]             # col 9: N^2, s^-2
    Gamma10 = gyre_table[:, 9]            # col 10: Gamma_1

    if version < 100:                        # version 0.19: column 3 is w = M_r/(M - M_r)
        Mr = Mstar * mass_column / (1 + mass_column)       # solving for M_r: M_r = M w / (1 + w)
    else:                                    # versions 1.00 and later: column 3 is already M_r, g
        Mr = mass_column

    if not (rstar[0] > 0 and Mr[0] > 0):     # the innermost point must not be r = 0 or m = 0 (g, U, c1 divide by r and m)
        raise ValueError("the first point has r = 0 or m = 0 after dropping the centre: check the file")
    if np.any(np.diff(Mr) < 0):              # M_r may stay constant in the atmosphere (its mass is below the printed precision), but never decrease
        raise ValueError("M_r decreases outwards: check the mass column (M_r or w?)")
    # Mstar comes from line 1 and Mr from column 3: this checks that the mass column ends at the total mass
    if abs(Mr[-1] / Mstar - 1) >= 1e-4:
        raise ValueError(f"Mr(surface) / Mstar = {Mr[-1] / Mstar:.6f}, expected 1: check the mass column (M_r or w?)")

    x = rstar / Rstar                        # fractional radius x = r/R
    if abs(Rstar / rstar[-1] - 1) >= 1e-2:   # the .GYRE includes some atmosphere (x_max ~ 1.003), so 1 % tolerance
        raise ValueError(f"R / r_max = {Rstar / rstar[-1]:.6f}, expected ~1")

    # --- 2) Scalars (only informative: they do not enter any calculation) ---
    header = dict(
        Age              = np.nan,                    # age, yr: the .GYRE has none (filled from the .prof below)
        XC               = np.nan,                    # X at the centre (from the .prof below)
        X_surface        = np.nan,                    # X at the surface (from the .prof below)
        X_initial        = np.nan,                    # initial X (from the history next to the .prof, or X_surface)
        X_initial_source = "none (no prof_path)",     # where X_initial came from
        Z0               = np.nan,                    # initial Z (from the .prof below)
        Lum_Lsun         = Lum / LSUN,                # luminosity, Lsun (line 1 of the .GYRE)
        Teff             = (Lum / (4 * np.pi * SIGMA_SB * Rstar**2)) ** 0.25,   # K, from L = 4 pi R^2 sigma Teff^4
        num_zones        = len(rstar),                # points in the .GYRE (without r = 0)
        x_max            = rstar[-1] / Rstar,         # last point / Rstar (~1.003: the file includes atmosphere)
        gyre_version     = version,                   # GYRE file format version
        const_source     = f"G argument ({G:.6e})",   # which G was used (the .GYRE has none)
    )

    if prof_path is not None:
        # Composition and age from the MESA profile of the same model.
        # The import is here on purpose (not at the top of the file): mesa_reader is
        # only needed with prof_path, so this module works without mesa_reader installed.
        import mesa_reader as mr
        profile = mr.MesaData(file_name=prof_path, file_type="log")
        X_H1 = np.flip(profile.data("x_mass_fraction_H"))                 # hydrogen mass fraction, centre -> surface
        X_initial, history_file = initial_X_from_history(prof_path, profile.header("model_number"), profile.header("star_age"))
        if X_initial is None:                                          # no history of this run next to the .prof
            X_initial, X_initial_source = X_H1[-1], "surface (no history of this run found)"
        else:
            X_initial_source = f"history ({history_file})"
        header.update(XC=profile.header("center_h1"),                  # X at the centre (same source as load_MESA)
                      X_surface=X_H1[-1],                              # X at the SURFACE, today
                      X_initial=X_initial,                             # INITIAL X: first model of the history, or X_surface if none
                      X_initial_source=X_initial_source,               # where X_initial came from
                      Z0=profile.header("initial_z"),                  # INITIAL Z (same as load_MESA and load_CESAM)
                      Age=profile.header("star_age"),                  # age, yr
                      mesa_version=profile.header("version_number"),   # MESA release
                      num_zones_mesa=profile.header("num_zones"))      # MESA interior zones (no atmosphere)
        # Safety: the profile and the .GYRE must describe the same star (0.1 % in M and R)
        if abs(profile.header("star_mass") * MSUN / Mstar - 1) >= 1e-3:
            raise ValueError("the .prof and the .GYRE are not the same model (different M)")
        if abs(profile.header("photosphere_r") * RSUN / Rstar - 1) >= 1e-3:
            raise ValueError("the .prof and the .GYRE are not the same model (different R)")

    # --- 3) Gravity and dimensionless Unno coefficients (Unno et al. 1989, 2nd ed.) ---
    g0   = G * Mr / rstar**2                  # local gravity, cm/s^2
    phi0 = -G * Mr / rstar                    # NOT the true interior potential; only informative (the equations use dphi0/dr = g0, which is exact)
    c2   = Gamma10 * p0 / rho0                # sound speed squared, cm^2/s^2
    Vg   = g0 * rstar / c2                    # Unno Vg  (18.18)
    As   = rstar * brunt2 / g0                # Unno A* = r N2 / g  (18.21). The file gives N2, so A* is derived (like load_MESA)
    U    = 4 * np.pi * rho0 * rstar**3 / Mr   # Unno U   (18.18)
    c1   = (rstar / Rstar)**3 / (Mr / Mstar)  # Unno c1  (18.19): mean density of the star / mean density inside r
    sigmadyn = np.sqrt(G * Mstar / Rstar**3)  # dynamical frequency scale, rad/s

    # --- 4) Sanity checks of the physics (as in the other loaders, each with its own tolerances) ---
    if not np.all(rho0 > 0):
        raise ValueError("density not positive")
    if not np.all(p0 > 0):
        raise ValueError("pressure not positive")
    if not np.all(Gamma10 > 0):
        raise ValueError("Gamma1 not positive")
    if not np.all(T0 > 0):
        raise ValueError("temperature not positive")
    if not np.all(np.isfinite([rstar, Mr, rho0, p0, T0, Gamma10, brunt2, g0, c2, Vg, As, U, c1])):
        raise ValueError("NaN or inf in the profiles")
    # Points just below the photosphere (0.99 <= x <= 1): in a .GYRE the last ~289 points are atmosphere (x > 1)
    near_photosphere = (x >= 0.99) & (x <= 1.0)
    if not np.all(Vg[near_photosphere] > VG_SURFACE_MIN):
        raise ValueError(f"Vg near the photosphere must be > {VG_SURFACE_MIN} (config.VG_SURFACE_MIN)")
    if abs(U[0] - 3.0) >= 0.05:                     # near the centre Mr = (4/3) pi rho r^3, so U -> 3
        raise ValueError(f"U(centre) = {U[0]:.4f}, expected 3 (Unno 18.22)")
    if U[-1] >= 1e-3:                               # at the surface rho -> 0, so U -> 0 (CESAM uses 1e-4)
        raise ValueError(f"U(surface) = {U[-1]:.2e}, expected -> 0")

    return dict(
        header=header, const=dict(G=G, RSUN=RSUN, MSUN=MSUN, LSUN=LSUN),
        rstar=rstar, Rstar=Rstar, Mr=Mr, Mstar=Mstar, x=x,
        rho0=rho0, p0=p0, T0=T0, Gamma10=Gamma10, brunt2=brunt2,
        g0=g0, phi0=phi0, c2=c2, Vg=Vg, As=As, U=U, c1=c1, sigmadyn=sigmadyn,
    )
# ---------------------------------------------------------------
