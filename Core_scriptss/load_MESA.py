"""
load_MESA.py

Purpose:
    Read a MESA profile (.data or .profile) and return the "model dict": the
    standard dictionary of the project (same 20 keys as load_CESAM and load_GYRE).


Input:
    - A MESA profile (.data / .profile), given by its path.
    - Optional: the history file(s) of the SAME run, in the folder of the profile (history*.data, *.hist),
      only to read the initial X (initial_X_from_history).

Output:
    No files. load_model returns the model dict.

How to run:
    Not run by itself: import it.
        from load_MESA import load_model
        model = load_model("/path/to/profile.data")
    run_model.py calls it when config.MODEL_CODE = "MESA".

Conventions:
    - Profiles go centre -> surface, cgs units.
    - MESA stores some variables at the cell FACE and others at the cell CENTRE:
        FACE (outer edge of the cell) : r, m, L, grav, brunt_N2, gradT -> used as they are
        CELL CENTRE (mass-weighted)   : rho, P, T, gamma1, csound, X_i -> moved to the face with cell2face
      brunt_N2 is ALREADY at the face (MESA I eq. 18; MESA II eq. 8): do NOT pass it through cell2face.
    - GOLDEN RULE: cell2face works in MESA ORDER (index 0 = surface).
      First cell2face, THEN flip. If you flip first, everything shifts by one
      cell (hydrostatic equilibrium breaks by ~30 % in the atmosphere).
    - cell2face is a LINEAR interpolation in mass (each cell weighted by the mass of the other one).
      With dm_is_m=True, np.diff gives NEGATIVE cell masses (m decreases in MESA order); the sign cancels
      in the ratio, so the result is the same. Checked 08-11-2026: exact for a profile linear in m, and
      equal with positive or np.diff masses.
    - Constants: G, r and m are read from the profile if the columns grav, radius_cm and mass_grams exist.
      If not: G = G_NOMINAL (CODATA 2018), r = radius * RSUN, m = mass * MSUN (config, IAU 2015).
      Rstar = photosphere_r * RSUN ALWAYS. NONE of the 5282 MESA profiles of the project has grav,
      radius_cm or mass_grams (check_mesa_constants.py, 08-11-2026): today G, r, m and Rstar always come
      from these constants. Their headers give msun, rsun, lsun identical to config (see To do).

Main functions:
    cell2face              : move a cell-centred quantity to the outer face of each cell.
    initial_X_from_history : initial X of the run, from the history file of the same run (also used by load_GYRE).
    load_model             : read + cell -> face + Unno coefficients + sanity checks.

Depends on:
    glob, os, numpy, mesa_reader, config (VG_SURFACE_MIN, RSUN, LSUN, MSUN).

Used by:
    run_model.py, mesa_grid.py,
    load_GYRE.py (initial_X_from_history).


Last check: 08-12-2026

STATUS:STABLE
"""
import glob                                           
import os                                             
import numpy as np                                    
import mesa_reader as mr                              
from config import VG_SURFACE_MIN, RSUN, LSUN, MSUN   # common constants of the project (see config.py)
# G is NOT taken from config: it is read from the 'grav' column (the G MESA really used)
G_NOMINAL = 6.67430e-8      # gravitational constant, cm^3 g^-1 s^-2 (CODATA 2018 = MESA >= r12115)

# ---------------------------------------------------------------
def cell2face(val, dm, dm_is_m=False, m_center=0):
    """
    Interpolate a cell-centred MESA quantity to the outer face of each cell.

    Some quantities in MESA are defined at the centre of the cell, some at the
    outer boundary. This routine computes model quantities at the outer meshpoint
    rather than the centre of the cell (mass-weighted average of neighbouring
    cells). Necessary for some derivatives — fix provided by Walter van Rossem
    (MESA mailing list, 18/10/2019).

    MESA ORDER: index 0 = surface, centre last

    dm_is_m : if True, `dm` is the cumulative mass m and the cell masses are
              rebuilt with np.diff (appending m_center at the inner edge).
    """
    if dm_is_m:
        dm = np.diff(dm, append=m_center)
    face = np.zeros_like(val)
    face[0] = val[0]                  # surface face keeps the surface cell value
    face[1:] = (val[:-1] * dm[1:] + val[1:] * dm[:-1]) / (dm[1:] + dm[:-1])
    return face
# ---------------------------------------------------------------
# ---------------------------------------------------------------
# ---------------------------------------------------------------
HISTORY_PATTERNS = ("history*.data", "*.hist")   

def initial_X_from_history(profile_path, model_number, star_age):
    """
    Initial X of the MESA run: surface_h1 of the FIRST row of the history file of the same run.

    The profile header has no initial X, and the history header has no initial_mass / initial_z
    (only version, compiler, date...), so the history of the SAME run is recognised by its CONTENT:
    it must contain the model of the profile (a row with the same model_number and star_age).
    Searched in the folder of the profile, with the names of HISTORY_PATTERNS.

    Parameters
    ----------
    profile_path : str
        Full path of the MESA profile.
    model_number : int
        model_number of the profile header.
    star_age : float
        star_age of the profile header, yr.

    Returns
    -------
    X_initial : float or None
        None if no history of this run is found (the caller then uses the surface X).
    history_file : str or None
        Name of the history file used (None if none).
    """
    folder = os.path.dirname(os.path.abspath(profile_path))         
    candidate_paths = []
    for pattern in HISTORY_PATTERNS:                                 
        candidate_paths += glob.glob(os.path.join(folder, pattern))
    for history_path in sorted(candidate_paths):
        history = mr.MesaData(file_name=history_path, file_type="log")
        if not all(name in history.bulk_names for name in ("model_number", "star_age", "surface_h1")):
            continue                                                 
        rows_of_this_model = np.where(history.data("model_number") == model_number)[0]
        if rows_of_this_model.size == 0:
            continue                                                
        if not np.isclose(history.data("star_age")[rows_of_this_model[-1]], star_age, rtol=1e-6):
            continue                                                
        return float(history.data("surface_h1")[0]), os.path.basename(history_path)   # first row = initial X
    return None, None                                               
# ---------------------------------------------------------------                                            
# ---------------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------

def load_model(profile_path):
    """
    Read a MESA profile and return the model dict (see the module header).
 
    Parameters
    ----------
    profile_path : str
        Full path of the MESA profile (.data or .profile).
        To see the available columns: mr.MesaData(profile_path).bulk_names
 
    Returns
    -------
    model : dict
        Same 20 keys as load_CESAM.load_model. Extra header keys:
        x_max, mesa_version, const_source.
 
    Notes
    -----
    Unno et al. (1989), 2nd ed.: A* = r N2 / g (18.21), Vg and U (18.18), c1 (18.19).
    """
    profile = mr.MesaData(file_name=profile_path, file_type="log")   
    column_names = profile.bulk_names                                          
 
    def column_mesa_order(*names):
        for name in names:                      
            if name in column_names:
                values = profile.data(name)             
                if name.startswith("log"):      
                    return 10 ** values          
                return values                    
        raise KeyError(f"the profile has none of {names}: add one to profile_columns.list")
 
    def column_centre_to_surface(*names):
        """Face variable in centre -> surface order (column_mesa_order + flip)."""
        return np.flip(column_mesa_order(*names))
 
    # --- 1) Radius and mass (FACE variables), cgs. From the profile if possible ---
    if "radius_cm" in column_names and "mass_grams" in column_names:
        rstar = column_centre_to_surface("radius_cm")               
        Mr = column_centre_to_surface("mass_grams")                 
        constants_source = "profile"
    else:
        rstar = column_centre_to_surface("radius", "logR") * RSUN   
        Mr = column_centre_to_surface("mass") * MSUN                
        constants_source = "nominal IAU 2015"
    if not (rstar[0] > 0 and Mr[0] > 0):       
        raise ValueError("the profile includes r = 0: drop that layer, as load_CESAM does")
    if not np.all(np.diff(rstar) > 0):         
        raise ValueError("r is not strictly increasing: repeated faces or wrong order")
    if np.any(np.diff(Mr) < 0):               
        raise ValueError("m decreases outwards: check the mass column")
 
    # --- 2) G actually used by MESA: grav = G m / r^2 (all FACE variables). If there is no 'grav', the nominal G ---
    if "grav" in column_names:
        G_at_each_face = column_centre_to_surface("grav") * rstar**2 / Mr     
        G = float(np.median(G_at_each_face))            
        if (np.max(G_at_each_face) - np.min(G_at_each_face)) / G >= 1e-6:
            raise ValueError("grav r^2 / m is not constant: check the columns")
    else:
        G = G_NOMINAL
 
    Rstar = profile.header("photosphere_r") * RSUN   # Rstar = photospheric radius (header, in Rsun)
    Mstar = Mr[-1]                                # total mass = mass at the outermost face, g
    x = rstar / Rstar                             # fractional radius x = r/R
    if abs(Rstar / rstar[-1] - 1) >= 1e-3:        # the outermost face must be at Rstar (0.1 % tolerance)
        raise ValueError(f"photosphere_r / r_max = {Rstar / rstar[-1]:.6f}, expected 1")
 
    # --- 3) CELL-CENTRE variables -> face (cell2face in MESA order) -> flip (centre -> surface) ---
    m_mesa = np.flip(Mr)                          # cumulative mass back in MESA order (surface -> centre): the weights of cell2face
 
    def cellcentertoface(v):
        """Cell-centred value -> face (in MESA order), THEN flip to centre -> surface."""
        return np.flip(cell2face(v, m_mesa, dm_is_m=True))
 
    rho_cellcenter = column_mesa_order("Rho", "rho", "logRho")           # density at cell centres, MESA order; reused below for Gamma1
    p_cellcenter = column_mesa_order("P", "pressure", "logP")            # pressure at cell centres, MESA order; reused below for Gamma1
    rho0 = cellcentertoface(rho_cellcenter)                # density at faces, g/cm^3
    p0   = cellcentertoface(p_cellcenter)                  # pressure at faces, dyn/cm^2
    T0   = 10 ** cellcentertoface(np.log10(column_mesa_order("temperature", "logT")))     # temperature at faces, K (interpolated in log10 T)
    if "gamma1" in column_names:                                   # MESA gives Gamma1 directly
        Gamma10 = cellcentertoface(column_mesa_order("gamma1"))          # first adiabatic exponent at faces
    else:                                                  # no 'gamma1' column: Gamma1 = c_s^2 rho / P, all three at cell centres
        Gamma10 = cellcentertoface(column_mesa_order("csound") ** 2 * rho_cellcenter / p_cellcenter)
 
    # --- 4) FACE variables: used as they are ---
    if "brunt_N2" in column_names:                                      # MESA gives N2 directly
        brunt2 = column_centre_to_surface("brunt_N2")                                # N2, s^-2. Already at the face: do NOT pass it through cell2face
    else:                                                       # no 'brunt_N2' column: N2 = structure term + composition term
        brunt2 = column_centre_to_surface("brunt_N2_structure_term") + column_centre_to_surface("brunt_N2_composition_term")
 
    # --- 5) Scalars  ---
    X_H1 = column_centre_to_surface("x_mass_fraction_H", "h1")   # hydrogen mass fraction at every point, centre -> surface
    X_initial, history_file = initial_X_from_history(profile_path, profile.header("model_number"), profile.header("star_age"))
    if X_initial is None:                                         # no history of this run next to the profile
        X_initial, X_initial_source = X_H1[-1], "surface (no history of this run found)"
    else:
        X_initial_source = f"history ({history_file})"
    header = dict(
        Age              = profile.header("star_age"),         # age, yr
        XC               = profile.header("center_h1"),        # X at the CENTRE (MESA header)
        X_surface        = X_H1[-1],                           # X at the SURFACE (last point)
        X_initial        = X_initial,                          # INITIAL X: first model of the history, or X_surface if none
        X_initial_source = X_initial_source,                   # where X_initial came from (history file or surface)
        Z0               = profile.header("initial_z"),        # INITIAL Z (inlist parameter)
        Lum_Lsun         = profile.header("photosphere_L"),    # photospheric luminosity, Lsun
        Teff             = profile.header("Teff"),             # effective temperature, K
        num_zones        = profile.header("num_zones"),        # number of MESA cells
        x_max            = rstar[-1] / Rstar,                  # outermost face / Rstar (can be > 1)
        mesa_version     = profile.header("version_number"),   # MESA release
        const_source     = constants_source,                   # where r and m came from: "profile" or "nominal IAU 2015"
    )
    # --- 6) Gravity and dimensionless Unno coefficients (Unno et al. 1989, 2nd ed.) ---
    g0   = G * Mr / rstar**2                  # local gravity, cm/s^2
    phi0 = -G * Mr / rstar                    
    c2   = Gamma10 * p0 / rho0                # sound speed squared, cm^2/s^2
    Vg   = g0 * rstar / c2                    # Unno Vg  (18.18)
    As   = rstar * brunt2 / g0                # Unno A* = r N2 / g  (18.21)
    U    = 4 * np.pi * rho0 * rstar**3 / Mr   # Unno U   (18.18)
    c1   = (rstar / Rstar)**3 / (Mr / Mstar)  # Unno c1  (18.19): mean density of the star / mean density inside r
    sigmadyn = np.sqrt(G * Mstar / Rstar**3)  # dynamical frequency scale, rad/s
 
    # Cross-check: if MESA gives both gamma1 and csound, c2 = Gamma1 P / rho must match csound^2 (0.1 % tolerance)
    if "gamma1" in column_names and "csound" in column_names:
        if not np.allclose(c2, cellcentertoface(column_mesa_order("csound")) ** 2, rtol=1e-3):
            raise ValueError("c2 = Gamma1 P / rho does not match MESA csound^2")
 
    # --- 7) Sanity checks---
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
    if not np.all(Vg[-50:-1] > VG_SURFACE_MIN):     
        raise ValueError(f"Vg near the photosphere must be > {VG_SURFACE_MIN} (config.VG_SURFACE_MIN)")
    if abs(U[0] - 3.0) >= 0.05:                     # so U -> 3
        raise ValueError(f"U(centre) = {U[0]:.4f}, expected 3 (Unno 18.22)")
    if U[-1] >= 1e-3:                               # at the surface rho -> 0, so U -> 0
        raise ValueError(f"U(surface) = {U[-1]:.2e}, expected -> 0")
    if profile.in_header("star_mass"):                 # total mass: last face vs MESA header 
        mass_ratio = Mstar / (profile.header("star_mass") * MSUN)
        if abs(mass_ratio - 1) >= 1e-4:
            raise ValueError(f"Mstar / star_mass = {mass_ratio:.6f}, expected 1: check the mass column")
 
    return dict(
        header=header, const=dict(G=G, RSUN=RSUN, MSUN=MSUN, LSUN=LSUN),
        rstar=rstar, Rstar=Rstar, Mr=Mr, Mstar=Mstar, x=x,
        rho0=rho0, p0=p0, T0=T0, Gamma10=Gamma10, brunt2=brunt2,
        g0=g0, phi0=phi0, c2=c2, Vg=Vg, As=As, U=U, c1=c1, sigmadyn=sigmadyn,
    )
 
# ---------------------------------------------------------------
