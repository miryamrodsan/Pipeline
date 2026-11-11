"""
load_CESAM.py

Purpose:
    Read a CESAM stellar model (.osc file) and return the "model dict": the
    standard dictionary that the rest of the project expects (same keys as
    load_MESA and load_GYRE). Two formats: "2k" (adiabatic) and "5k_nad"
    (non-adiabatic).

Conventions:
    - Profiles go centre -> surface, cgs units.
    - The central layer (r = 0, m = 0) is dropped: g, U and c1 divide by r or m.
    - N2 is not in the file: it is derived from A* with N2 = A* g / r
      (Unno 18.21 inverted).

Main functions:
    _read_2k     : read a raw 2k file (no physics).
    _read_5k_nad : read a raw 5k_nad file (no physics).
    _READERS     : registry {version: reader function}.
    CESAM_LAYOUT : column index of each physical variable, per version.
    load_model   : read + Unno coefficients + sanity checks. The only public function.

Depends on:
    numpy, config (VG_SURFACE_MIN, RSUN, LSUN, MSUN, SIGMA_SB).

Used by:
    run_model.py, test_models.py, compare_models.py, diag_dedalus.py,
    diag2_dedalus.py, check_newton_dedalus.py.

History:
    2026-09-24  CESAM_G measured with check_G.py from hydrostatic equilibrium: one G per format
                (2k: ESTA Task 1 value; 5k_nad: CODATA 1986).
    2026-10-05  check_loader_unchanged.py against the project copies of 01-10: CESAM 9/9 identical.
                Equation numbers checked with Unno et al. 1989: A* = r N2 / g is (18.21), not 17.21.
    2026-10-08  review: the config imports in one line, with what each constant is used for
                (RSUN and MSUN enter no calculation here: CESAM gives Rstar and Mstar in cgs).
                Header: History added, "TO DO" -> "To do". No change in the results.

To do:
    - If possible, confirm the exact G values of CESAM_G in the CESAM configuration of the models.
    - Confirm CESAM age units (assumed Myr).
    - num_zones = layers IN THE FILE (len(rstar) + 1, the central layer counts), while MESA and
      GYRE give len(rstar): make them equal? (only informative, but changes the header value)
    - Tolerances written by hand (Rstar vs r_max 1e-3, Mr(surface) 1e-4, U(centre) 0.05, U(surface) 1e-4,
        c1(surface) 5e-3). Each loader keeps its own checks and tolerances (decision 08-10-2026).


Last check: 12-10-2026
"""

import numpy as np                                               # arrays and maths
from config import VG_SURFACE_MIN, RSUN, LSUN, MSUN, SIGMA_SB    # common constants of the project (see config.py)
# VG_SURFACE_MIN : minimum Vg near the photosphere (sanity check at the end of load_model)
# LSUN, SIGMA_SB : Lum_Lsun and Teff of the header (only informative)
# RSUN, MSUN     : only copied into model["const"] (CESAM gives Rstar and Mstar in cgs)

# G is NOT taken from config: each model must be analysed with the G it was computed with. One G per format
# ON PURPOSE: a single common G would break the hydrostatic equilibrium of the models computed with another G
# and shift their frequencies (Moya et al. 2008, Ap&SS 316, 231).
# It depends on the CESAM configuration, which here goes with the file format.
# Measured with check_G.py (24-09-2026) from hydrostatic equilibrium; see History and To do in the header.
CESAM_G = {
    "2k":     6.6716823e-8,   # cm^3 g^-1 s^-2, ESTA Task 1 value (models I, II)
    "5k_nad": 6.67259e-8,     # cm^3 g^-1 s^-2, CODATA 1986 (models III to IX)
}
# Column index of each physical variable in the CESAM file, per version 
CESAM_LAYOUT = {
    "2k":     dict(r=0, lnm=1, T=2, P=3, rho=4, Gamma1=9, As=14),
    "5k_nad": dict(r=0, lnm=1, T=2, P=3, rho=4, Gamma1=9, As=14),
}


# ---------------------------------------------------------------
def _read_2k(path):
    """
    Read a CESAM 2k file (adiabatic format). No physics, only reading.

    File layout:
        lines 1-5 : header text (not used)
        line 6    : counts -> num_layers, num_glob, num_var, num_elem
        line 7+   : numbers: first the num_glob global scalars, then the layers

    Parameters
    ----------
    path : str
        Full path of the .osc file.

    Returns
    -------
    global_scalars : dict
        Global scalars (cgs): Mstar, Rstar, Lum, Z0, X_ini, alpha, X_conv, Age, num_zones.
    layers : np.ndarray, shape (num_layers, num_columns)
        Layer data exactly as in the file (order: surface -> centre).
    num_elem : int
        Number of chemical elements (the last num_elem columns of layers).
    """
    with open(path, encoding="latin-1") as f:     # latin-1 accepts any byte: odd characters in the header never crash
        lines = f.readlines()                      # list of strings, one per line

    counts     = lines[5].split()                  # line 6 (index 5): the four counts
    num_layers = int(counts[0])                    # number of layers
    num_glob   = int(counts[1])                    # number of global scalars
    num_var    = int(counts[2])                    # number of physical variables per layer
    num_elem   = int(counts[3])                    # number of chemical elements

    element_names = lines[4].split()[1:]           # line 5: skip the first value (the count), keep the names
    if element_names[0].upper() != "H1":           # load_model takes X from the first composition column
        raise ValueError(f"H1 expected as first element, found {element_names[0]}")

    # All numbers from line 7 on, in one long list. Fortran writes exponents with "D" (1.5D+03); Python needs "E"
    text = " ".join(lines[6:]).replace("D", "E").replace("d", "E").split()
    values = np.array(text, dtype=float)         # list of strings -> array of floats

    glob_values = values[:num_glob]                # first num_glob values: global scalars
    layer_values        = values[num_glob:]                # the rest: layer data, flattened
    if layer_values.size % num_layers != 0:
        raise ValueError("layer data is not a multiple of the number of layers: check the header")
    num_columns = layer_values.size // num_layers                # number of columns per layer
    if num_columns != num_var + num_elem:
        raise ValueError(f"num_columns = {num_columns} != num_var + num_elem = {num_var + num_elem}")
    layers = layer_values.reshape(num_layers, num_columns)       # flat list -> table, one row per layer

    # Global scalars of the 2k format (CESAM glob(k) -> Python index k-1)
    global_scalars = dict(
        Mstar=glob_values[0], Rstar=glob_values[1], Lum=glob_values[2],
        Z0=glob_values[3], X_ini=glob_values[4], alpha=glob_values[5],
        X_conv=glob_values[6],       # X in the convective zone: it is NOT the central X_c
        Age=glob_values[10],         # see the To do on age units in the module header
        num_zones=num_layers,        # layers IN THE FILE (load_model then drops the central one)
    )
    return global_scalars, layers, num_elem

# ---------------------------------------------------------------


# ---------------------------------------------------------------
def _read_5k_nad(path):
    """
    Read a CESAM 5k non-adiabatic file (.osc). No physics, only reading.

    File layout:
        lines 1-4 : header text (not used)
        line 5    : number of elements and their names (H1 must be the first one)
        line 6    : counts -> num_layers (1st value), num_elem (5th value)
        line 7    : Mstar Rstar Lum Z0 X_ini
        line 8    : alpha ...
        line 9    : ... Age (3rd value) ... rot (last value)
        line 10+  : layer data

    Parameters
    ----------
    path : str
        Full path of the .osc file.

    Returns
    -------
    global_scalars, layers, num_elem : same meaning as in _read_2k.
        Differences: X_conv is NaN (not in this format) and global_scalars has the extra key "rot".
    """
    with open(path, encoding="latin-1") as f:     # latin-1 accepts any byte: odd characters in the header never crash
        lines = f.readlines()                      # list of strings, one per line

    element_names = lines[4].split()[1:]           # line 5: skip the first value (the count), keep the names
    if element_names[0].upper() != "H1":           # load_model takes X from the first composition column
        raise ValueError(f"H1 expected as first element, found {element_names[0]}")
    
   
    counts     = lines[5].split()                  # line 6: counts
    num_var    = int(counts[2])                    # number of physical variables per layer (same position as in 2k)
    num_layers = int(counts[0])                    # number of layers
    num_elem   = int(counts[4])                    # number of chemical elements
    

    line7 = lines[6].split()                       # line 7: Mstar Rstar Lum Z0 X_ini
    Mstar = float(line7[0])                        # stellar mass, g
    Rstar = float(line7[1])                        # stellar radius, cm
    Lum   = float(line7[2])                        # luminosity, erg/s
    Z0    = float(line7[3])                        # initial metallicity
    X_ini = float(line7[4])                        # initial hydrogen mass fraction

    alpha = float(lines[7].split()[0])             # line 8: first value = mixing-length parameter alpha
    line9 = lines[8].split()                       # line 9: ... Age ... rot
    Age   = float(line9[2])                        # 3rd value (see the To do on age units in the module header)
    rot   = float(line9[-1])                       # last value: rotation

    # All lines from line 10 on, joined in one text. Fortran writes exponents with "D" (1.5D+03); Python needs "E"
    text   = " ".join(lines[9:]).replace("D", "E").replace("d", "E")
    values = np.array(text.split(), dtype=float)   # split the text into single numbers and convert text -> float
    if values.size % num_layers != 0:
        raise ValueError("layer data is not a multiple of the number of layers: check the header")
    layers = values.reshape(num_layers, values.size // num_layers)   # flat list -> table, one row per layer
    
    global_scalars = dict(Mstar=Mstar, Rstar=Rstar, Lum=Lum, Z0=Z0, X_ini=X_ini, alpha=alpha,
                X_conv=np.nan,               # not in the 5k format
                Age=Age,
                num_zones=num_layers,        # layers IN THE FILE (load_model then drops the central one)
                rot=rot)                     # read but not used by load_model
    return global_scalars, layers, num_elem
# ---------------------------------------------------------------


# ---------------------------------------------------------------
# Registry: maps each version string to its reader function (add new formats here)
_READERS = {"2k": _read_2k, "5k_nad": _read_5k_nad}


def load_model(path, version="2k"):
    """
    Read a CESAM model and return the model dict (see the module header).

    Parameters
    ----------
    path : str
        Full path of the .osc file.
    version : str, optional
        CESAM format: "2k" (default) | "5k_nad".

    Returns
    -------
    model : dict
        A FLAT dictionary (no sub-dictionaries), with the same 20 keys as load_MESA and load_GYRE:
          header, const                  : dicts of scalars (header only informative; const = G, RSUN, MSUN, LSUN)
          rstar, Mr, x                   : radius (cm), mass inside r (g), x = r/R
          rho0, p0, T0, Gamma10, brunt2  : equilibrium profiles (cgs; brunt2 = N2 in s^-2)
          g0, phi0, c2                   : gravity, potential (only informative), sound speed squared
          Vg, As, U, c1                  : Unno coefficients (dimensionless)
          Rstar, Mstar, sigmadyn         : scalars (cm, g, rad/s)
        All profiles go centre -> surface, WITHOUT the central layer. Use them as model["Vg"], model["rho0"], ...
        
    Notes
    -----
    Unno et al. (1989), 2nd ed.: N2 = A* g / r (18.21 inverted), Vg and U (18.18), c1 (18.19).
    """
    if version not in _READERS:                         # clear error instead of a cryptic KeyError
        raise ValueError(f"unknown CESAM version '{version}': use one of {list(_READERS)}")
    global_scalars, layers, num_elem = _READERS[version](path)    # read the raw file with the right reader
    column_index = CESAM_LAYOUT[version]                         # column index of each variable for this version
    if layers.shape[1] <= max(column_index.values()):  # every column named in CESAM_LAYOUT must exist in the file (any format)
        raise ValueError(f"the file has {layers.shape[1]} columns, but CESAM_LAYOUT['{version}'] uses column "
                         f"{max(column_index.values())}: check the file format")
    G = CESAM_G[version]                                # the G CESAM used for this format (see CESAM_G)
    Rstar, Mstar = global_scalars["Rstar"], global_scalars["Mstar"]         # stellar radius (cm) and mass (g)

    # (1) Physical columns: flip to centre -> surface and drop the central layer (r = 0) ---
    def profile_centre_to_surface(name):
        """Column `name` of layers, in centre -> surface order, central layer (r = 0) dropped."""
        return np.flip(layers[:, column_index[name]])[1:]
    
    r_central_layer = layers[-1, column_index["r"]]   # the file goes surface -> centre: the LAST row is the central layer
    if r_central_layer != 0:                          # profile_centre_to_surface drops it assuming r = 0
        raise ValueError(f"the last layer of the file has r = {r_central_layer:.3e} cm, not 0: "
                         f"a real layer would be dropped as the centre (check the file)")

    rstar   = profile_centre_to_surface("r")                        # radius, cm
    Mr      = np.exp(profile_centre_to_surface("lnm")) * Mstar      # mass inside r, g (the file stores ln(m/Mstar))
    T0      = profile_centre_to_surface("T")                        # temperature, K
    p0      = profile_centre_to_surface("P")                        # pressure, dyn/cm^2
    rho0    = profile_centre_to_surface("rho")                      # density, g/cm^3
    Gamma10 = profile_centre_to_surface("Gamma1")                   # first adiabatic exponent, dimensionless
    As      = profile_centre_to_surface("As")                       # A* (Unno), dimensionless
    X_H1    = np.flip(layers[:, -num_elem])      # H1 mass fraction (first composition column); KEEPS the central layer
    x       = rstar / Rstar                      # fractional radius x = r/R
    if abs(Rstar / rstar[-1] - 1) >= 1e-3:       # the last layer must be at r = Rstar (0.1 % tolerance)
        raise ValueError(f"Rstar / r(surface) = {Rstar / rstar[-1]:.6f}, expected 1")
    if not np.all(np.diff(rstar) > 0):           # r must always increase
        raise ValueError("repeated radius points (CZ boundary): see Gabriel et al. 2014, sect. 6")
    if np.any(np.diff(Mr) < 0):                  # m may stay equal between two layers (printed precision), but never decrease
        raise ValueError("m decreases outwards: check the lnm column")
    if abs(Mr[-1] / Mstar - 1) >= 1e-4:          # the last layer holds the whole mass: ln(m/Mstar) = 0 there
        raise ValueError(f"Mr(surface) / Mstar = {Mr[-1] / Mstar:.6f}, expected 1: check the lnm column")

    # (2) Scalars (only informative: they do not enter any calculation) ---
    header = dict(
        Age       = global_scalars["Age"] * 1e6,           # age, yr (assumes CESAM gives Myr: see To do in the module header)
        XC        = X_H1[0],                     # X at the centre (this is why X_H1 keeps the central layer)
        X_surface        = X_H1[-1],                    # X at the SURFACE, today
        X_initial        = global_scalars["X_ini"],     # INITIAL X, written in the .osc file
        X_initial_source = "file (X_ini)",              # where X_initial came from
        Z0        = global_scalars["Z0"],                  # initial metallicity
        Lum_Lsun  = global_scalars["Lum"] / LSUN,          # luminosity, solar units
        Teff      = (global_scalars["Lum"] / (4 * np.pi * SIGMA_SB * Rstar**2)) ** 0.25,   # effective temperature, K (L = 4 pi R^2 sigma Teff^4)
        num_zones = global_scalars["num_zones"],           # layers in the file (the profiles have num_zones - 1 points)
        alpha     = global_scalars["alpha"],               # mixing-length parameter
        X_conv    = global_scalars["X_conv"],              # X in the convective zone (NaN for 5k_nad); NOT the central X
    )
    # (3) Gravity and dimensionless Unno coefficients (Unno et al. 1989, 2nd ed.) ---
    g0       = G * Mr / rstar**2                # local gravity, cm/s^2
    brunt2   = As * g0 / rstar                  # Brunt-Vaisala frequency squared N2, s^-2  (18.21 inverted)
    phi0     = -G * Mr / rstar                  # NOT the true interior potential; only informative (the equations use dphi0/dr = g0, which is exact)
    c2       = Gamma10 * p0 / rho0              # sound speed squared, cm^2/s^2
    Vg       = g0 * rstar / c2                  # Unno Vg  (18.18)
    U        = 4 * np.pi * rho0 * rstar**3 / Mr # Unno U   (18.18)
    c1       = (rstar / Rstar)**3 / (Mr / Mstar)  # Unno c1  (18.19): mean density of the star / mean density inside r
    sigmadyn = np.sqrt(G * Mstar / Rstar**3)    # dynamical frequency scale, rad/s

    # (4) Sanity checks: if one fails, the model (or the constants) is not physical ---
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
    if not np.all(Vg[-50:-1] > VG_SURFACE_MIN):     # ~50 points below the photosphere, excluding the very last one
        raise ValueError(f"Vg near the photosphere must be > {VG_SURFACE_MIN} (config.VG_SURFACE_MIN)")
    if abs(U[0] - 3.0) >= 0.05:                     # near the centre Mr = (4/3) pi rho r^3, so U -> 3
        raise ValueError(f"U(centre) = {U[0]:.4f}, expected 3 (Unno 18.22)")
    if U[-1] >= 1e-4:                               # at the surface rho -> 0, so U -> 0
        raise ValueError(f"U(surface) = {U[-1]:.2e}, expected -> 0")

    return dict(
        header=header, const=dict(G=G, RSUN=RSUN, MSUN=MSUN, LSUN=LSUN),
        rstar=rstar, Rstar=Rstar, Mr=Mr, Mstar=Mstar, x=x,
        rho0=rho0, p0=p0, T0=T0, Gamma10=Gamma10, brunt2=brunt2,
        g0=g0, phi0=phi0, c2=c2, Vg=Vg, As=As, U=U, c1=c1, sigmadyn=sigmadyn,
    )
# ---------------------------------------------------------------
