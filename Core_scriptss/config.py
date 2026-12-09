
"""
config.py
 
Purpose:
    Central configuration of the project. It defines the stellar model to
    analyse (paths and evolution code), the run options, the thresholds for
    the model checks, the mode search settings, the cuts and windows in
    x = r/R, and the colours of the figures. Every other module reads its
    settings from here.
 
 
Input:
    No files. It reads the NL_* environment variables if a launcher sends them;
    otherwise the defaults written below are used.
 
Output:
    Creates the folder DIR_RESULT (os.makedirs, at every import: see To do) and sets
    the global font sizes of matplotlib. It writes no files.
 
How to run:
    This file is not run by itself: the other modules import it.
    (a) MANUAL (one model): edit the defaults in MODEL AND PATHS and run
        `python run_model.py`. Remember FAST_CHECK (section RUN): True = only a smoke test.
Sections:
    PHYSICAL CONSTANTS, MODEL AND PATHS, RUN, MODEL CHECKS, MODES, RHO' DERIVATIVE AND NL/L RATIO,
    SANITIZATION CUTS AND WINDOWS, FIGURES, FAST_CHECK OVERRIDE.
 
Depends on:
    os, matplotlib.pyplot (only plt.rcParams, to set the global font sizes).
 
Used by:
    Almost every module (via `from config import ...`).
 
Last check: 08-11-2026

STATUS: STABLe
"""
import os                          # paths and environment variables
import matplotlib.pyplot as plt    # only used in FIGURES, to set font sizes
 
 
# ---------------------------------------------------------------
# PHYSICAL CONSTANTS (cgs)   -- written ONLY here; every module imports them
# ---------------------------------------------------------------
RSUN     = 6.957e10                  # solar radius, cm (IAU 2015 nominal)
LSUN     = 3.828e33                  # solar luminosity, erg/s (IAU 2015 nominal)
MSUN     = 1.9884098706980504e33     # solar mass, g = IAU 2015 nominal GM_sun (1.3271244e26 cm^3 s^-2) / G (6.67430e-8, CODATA 2018, as G_NOMINAL of load_MESA), exactly as MESA >= r12115: see To do
SIGMA_SB = 5.670374419e-5            # Stefan-Boltzmann constant, erg cm^-2 s^-1 K^-4 (CODATA 2018, exact; for Teff)
 
 
# ---------------------------------------------------------------
# MODEL AND PATHS
# ---------------------------------------------------------------
DIR_DATA    = os.environ.get("NL_DIR_DATA", "...")  # EDIT (manual): folder of the model
NAME_MODEL  = os.environ.get("NL_NAME_MODEL", "model name")                                  # EDIT (manual): model name, no extension
MODEL_LABEL = os.environ.get("NL_MODEL_LABEL", NAME_MODEL)   # name in the figure titles; run_all_models.py sends the tag (e.g. "CESAM VI")
MODEL_CODE  = os.environ.get("NL_MODEL_CODE", "CESAM")       # EDIT (manual): "MESA" | "CESAM" | "GYRE" (run_grid.py always sends "MESA")
 
PROFILE    = os.environ.get("NL_PROFILE", os.path.join(DIR_DATA, NAME_MODEL + ".osc"))         # model file; EDIT extension (manual): ".osc" | ".data" (MESA) | ".GYRE" 
DIR_RESULT = os.environ.get("NL_DIR_RESULT", os.path.join(DIR_DATA, "results_" + NAME_MODEL))  # output folder
 
os.makedirs(DIR_RESULT, exist_ok=True)                     # create the output folder if it does not exist 
 
PROF_MESA     = os.path.join(DIR_DATA, NAME_MODEL + ".prof")   # MESA profile of a GYRE model (Xc, Z0, age), same folder and name as the .GYRE: used by run_model (GYRE)
CESAM_VERSION = os.environ.get("NL_CESAM_VERSION", "2k")        # EDIT (manual), only for CESAM files: "2k" | "5k_nad" (column "CESAM" of the table below); run_all_models.py sends it for every CESAM model
 
# ---------------------------------------------------------------
# RUN
# ---------------------------------------------------------------
FAST_CHECK = True   # edit by hand: True = smoke test (only the first Am, only F), False = full run
if os.environ.get("NL_FAST_CHECK") == "False":   # run_grid.py always sends it; run_all_models.py when FAST_CHECK_RUN = False
    FAST_CHECK = False
PLOTS = True    # edit by hand: True = figures + txt, False = only .txt files and tables
if os.environ.get("NL_PLOTS") == "False":   # a launcher can only switch it OFF
    PLOTS = False
DEDALUS_CHECK = False    # edit by hand: True = blind cross-check of the modes with Dedalus (STEP 3, slow). Off by default.
if os.environ.get("NL_DEDALUS") == "True":    
    DEDALUS_CHECK = True
if os.environ.get("NL_DEDALUS") == "False":   
    DEDALUS_CHECK = False
CHECK_P_RATIO = False    
EQUATIONS     = ["Continuity", "Momentum", "Energy"]   # equations to evaluate 
ORDER_1, ORDER_2 = "1st order", "2nd order"   # order labels, used by equations_functions, analysis_functions, plots and run_model
AM_LIST       = [0.002]  # surface amplitudes Am 
if "NL_AM_LIST" in os.environ:                                
    AM_LIST = [float(amplitude_text) for amplitude_text in os.environ["NL_AM_LIST"].split(",")]  
OSC_TERM_MAX  = 0.15   
HF_TERM_MAX   = 0.15  
TERMS_EXCLUDE = {"TermCV", "TermCVd", "TermEIX", "TermEIXd"}   # "ugly" terms: the only ones with d(rho')/dr
# Analysis variants
VARIANTS = [("all",                    set(),         False),   # every term, Gamma1' = 0
            ("excluded_terms",         TERMS_EXCLUDE, False),   # without the d(rho')/dr terms, Gamma1' = 0
            ("all_Gamma1p",            set(),         True),    # every term + the 2 Gamma1' terms of Energy (EXI, EXII)
            ("excluded_terms_Gamma1p", TERMS_EXCLUDE, True)]    # without the d(rho')/dr terms, + the 2 Gamma1' terms
 
 
# ---------------------------------------------------------------
# MODEL CHECKS
# ---------------------------------------------------------------
VG_SURFACE_MIN          = 100     # minimum Vg near the photosphere 
EPS_BRUNT2              = 1e-20   # a mesh point is convective if N2 < -EPS_BRUNT2, s^-2 (all loaders give N2). In practice the sign of N2.
MIN_NODES_CZ            = 3       # minimum number of consecutive convective MESH POINTS to count as a convection zone (CZ)
THRESHOLD_GAMMA1        = float(os.environ.get("NL_THRESHOLD_GAMMA1", 1.60))   # Gamma1 < threshold -> partial ionization zone (ideal gas: Gamma1 = 5/3)
N2_NOISE                = 1e-8    # s^-2, only PPMSTAR
MIN_WIDTH_IONIZATION    = 1e-3    # ionization zones narrower than this (in x = r/R) are numerical ripples (ionization_zones)
SPLIT_PROMINENCE_GAMMA1 = 0.02    # min prominence (in units of Gamma1) of an inner Gamma1 peak to split two ionization valleys (ionization_zones)
 
 
# ---------------------------------------------------------------
# MODES
# ---------------------------------------------------------------
L_VALUE                = 0        # spherical degree l
MAX_HARMONIC           = 4        # modes searched: F, 1H, ... up to the MAX_HARMONIC-th 
if "NL_MAX_HARMONIC" in os.environ:          
    MAX_HARMONIC = int(os.environ["NL_MAX_HARMONIC"])   
# OMEGA2_HINT: first guess of the dimensionless omega^2
OMEGA2_HINT            = float(os.environ.get("NL_OMEGA2_HINT", 10))   
BVP_TOL                = 1e-7     # tolerance of scipy solve_bvp (tol): maximum relative residual of the 4 ODEs on each mesh interval
BVP_MAXNODES           = int(os.environ.get("NL_BVP_MAXNODES", 500000)) # maximum number of MESH POINTS of solve_bvp 
BVP_BC_TOL             = 1e-6     # max residual of the boundary conditions to ACCEPT a mode 
MODE_SEARCH_N_GRID     = 80       # trial omega2 values per sweep (find_modes)
MODE_SEARCH_MAX_ROUNDS = 6        # times the omega2 range is widened if a mode is not found (find_modes)
NODE_SEARCH_N_DENSE    = 4001     # points of the fine grid used to bracket the zeros (nodes) of xi_r = x y1 (count_nodes, scuflaire_osaki_n)
X_MIN_NODE             = 1e-3     # zeros (nodes) of xi_r = x y1 with x < X_MIN_NODE are not counted 
 

# ---------------------------------------------------------------
# RHO' AND ITS DERIVATIVE   (per-mode variables, on BOTH grids: solver and model)
# ---------------------------------------------------------------
RHOP_METHOD  = "Unno"   # which rho' path fills rhop / drhop_dr in the terms. BOTH paths are always computed and kept
                        #   (keys *_unno, *_poisson of solver_grid_variables):
                        #   "Unno"    rho' = p'/c2 + rho A* y1 (Unno et al. 1989, 2nd ed., eq. 14.1). 
                        #   "Poisson" rho' = (1/4 pi G) [d2Phi'/dr2 + (2/r) dPhi'/dr], with dPhi'/dr = g y4: rho' needs
                        #             dy4/dr and d(rho')/dr needs d2y4/dr2 (from the spline of solve_bvp: noisier)
                        #   compare_rhop_paths (robustness_functions, STEP 4) compares both
SMOOTH_DRHOP = False    # smoothing of d(rho')/dr: False = never | True = always 
if os.environ.get("NL_SMOOTH_DRHOP") == "True":  
    SMOOTH_DRHOP = True
SMOOTH_ALPHA = 3e-3     # dimensionless: allowed residual s = alpha N sigma^2 of the of the smoothing spline
NOISE_MAX    = 0.05     # threshold of the relative noise of d(rho')/dr

# ---------------------------------------------------------------
# SANITIZATION CUTS AND WINDOWS   (all values in x = r/R)
# ---------------------------------------------------------------
X_CUT_LOW = 0.001    # inner edge of the working window XLIM. None: use the cut suggested by the noise (suggest_cut).
X_CUT_SUP = 0.9999   # outer edge of the working window XLIM
X_ZOOM    = (0.1, 1) # zoom window for figures
X_ENV     = (0.8, 1) # outer envelope for figures 
X_WINDOWS = {"full": None, "zoom": X_ZOOM, "env": X_ENV}   # figure windows: name -> (x_min, x_max); None = whole star

# ---------------------------------------------------------------
# FIGURES
# ---------------------------------------------------------------
# Colour of each equation
EQ_COLORS = {"Continuity": "#0072B2",   
             "Momentum":   "#E69F00",   
             "Energy":     "0.25"}      
# Colour of each term. "...d" = dimensionless form of the same term, drawn with the same colour.
TERM_COLORS = {
    # --- CONTINUITY (7 terms) ---
    "TermCI":    "#1f77b4",  "TermCId":    "#1f77b4",
    "TermCII":   "#ff7f0e",  "TermCIId":   "#ff7f0e",
    "TermCIII":  "#2ca02c",  "TermCIIId":  "#2ca02c",
    "TermCIV":   "#d62728",  "TermCIVd":   "#d62728",
    "TermCV":    "#9467bd",  "TermCVd":    "#9467bd",
    "TermCVI":   "#8c564b",  "TermCVId":   "#8c564b",
    "TermCVII":  "#17becf",  "TermCVIId":  "#17becf",

    # --- MOMENTUM (7 terms) ---
    "TermMI":    "#1f9e89",  "TermMId":    "#1f9e89",
    "TermMII":   "#e377c2",  "TermMIId":   "#e377c2",
    "TermMIII":  "#7f7f7f",  "TermMIIId":  "#7f7f7f",
    "TermMIV":   "#bcbd22",  "TermMIVd":   "#bcbd22",
    "TermMV":    "#5254a3",  "TermMVd":    "#5254a3",
    "TermMVI":   "#ffbb78",  "TermMVId":   "#ffbb78",
    "TermMVII":  "#8dd3c7",  "TermMVIId":  "#8dd3c7",

    # --- ENERGY (10 terms, +2 Gamma1' terms in the *_Gamma1p variants) ---
    "TermEI":    "#98df8a",  "TermEId":    "#98df8a",
    "TermEII":   "#ff9896",  "TermEIId":   "#ff9896",
    "TermEIII":  "#c5b0d5",  "TermEIIId":  "#c5b0d5",
    "TermEIV":   "#aec7e8",  "TermEIVd":   "#aec7e8",
    "TermEV":    "#8c6d31",  "TermEVd":    "#8c6d31",
    "TermEVI":   "#c49c94",  "TermEVId":   "#c49c94",
    "TermEVII":  "#9edae5",  "TermEVIId":  "#9edae5",
    "TermEVIII": "#f7b6d2",  "TermEVIIId": "#f7b6d2",
    "TermEIX":   "#dbdb8d",  "TermEIXd":   "#dbdb8d",
    "TermEX":    "#c7e9c0",  "TermEXd":    "#c7e9c0",
    "TermEXI":   "#31a354",  "TermEXId":   "#31a354",   # Gamma1' term (only in the *_Gamma1p variants)
    "TermEXII":  "#006d2c",  "TermEXIId":  "#006d2c",   # Gamma1' term (only in the *_Gamma1p variants)
}

# Global font sizes for every figure
plt.rcParams.update({"font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})


# ---------------------------------------------------------------
# FAST_CHECK OVERRIDE   (must stay at the END: it needs AM_LIST and MAX_HARMONIC)
# ---------------------------------------------------------------
if FAST_CHECK:
    AM_LIST = AM_LIST[:1]    # keep only the first amplitude (as a list)
    MAX_HARMONIC = 0         # only the fundamental mode F
