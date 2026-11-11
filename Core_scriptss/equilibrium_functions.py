"""
equilibrium_functions.py

Purpose:
    Functions that work on the loaded equilibrium model (the model dict of
    load_MESA / load_CESAM / load_GYRE): global parameters, convective zones,
    ionization zones, and the regions and masks used to split the analysis.

Input:
    - The model dict of a loader (in memory).
    - read_zones_file: a CZ_<model>.txt written by run_model (STEP 2).

Output:
    - save_parameters: <outdir>/Physics_parameters_model_<name_model>.txt (and the same table on screen).
    - The other functions only return values and print (WARNINGs of dropped zones, overlaps).

How to run:
    Not run by itself: import it.
        from equilibrium_functions import find_convective_zones, region_masks
        conv_zones, nonconv_zones = find_convective_zones(model["brunt2"], model["x"])
        masks = region_masks(model["x"], conv_zones, nonconv_zones, (0.001, 0.9999))
    run_model.py calls it in STEP 2 (zones) and STEPS 5-6 (regions, masks). Exact tests: unit_tests.py.

Main functions:
    save_parameters          txt table + print of M, R, L, Teff, age, X_surf, X_ini, Xc, Z0
    group_consecutive        groups consecutive indices into segments (used in zones and nl_regions)
    find_convective_zones    segments with N2 < -eps and their complement, in x = r/R
    mass_in_zones            % of the stellar mass inside each convective zone
    IONIZATION_SPECIES       table (label, logT_low, logT_high) of the species: add a species here
    ionization_species       species label of an ionization valley from its logT
    ionization_zones         valleys with Gamma1 < threshold, species labelled by logT
    ionization_vs_convection overlap between ionization zones and CZs (print + lines for CZ_<model>.txt)
    read_zones_file          reads CZ_<model>.txt (run_model STEP 2): the ONE reader of that file
    build_regions            {name: (x0, x1)}       ALL, CZ_i, NCZ_i        -> figures, transitions
    region_windows           {name: [(a, b), ...]}  WS, CZ_all, CZ_i, ...   -> budgets (integrals)
    region_masks             {name: mask}           WS, CZ_all, CZ_i, ...   -> orders, dominance

Depends on:
    os, numpy, scipy.signal (find_peaks), config (EPS_BRUNT2, MIN_NODES_CZ, THRESHOLD_GAMMA1,
    MIN_WIDTH_IONIZATION, SPLIT_PROMINENCE_GAMMA1).

Used by:
    run_model.py, analysis_functions.py (group_consecutive), test_coherence.py,
    test_models.py, test_synthetic.py, unit_tests.py.

References:
    Gabriel, Noels, Montalban & Miglio 2014, A&A 569, A63: "Proper use of Schwarzschild Ledoux criteria
        in stellar evolution computations" (convective boundaries: convective side, no interpolation
        across a discontinuity, double mesh points).

History:
    2026-09-24  reviewed: comments in English, template docstrings, references for the
                ionization zones. region_masks fixed (see its History). The key 'specie'
                of ionization_zones renamed to 'species'.
    2026-10-05  print of logT_min + logT_median in ionization_vs_convection; check "nodes_without_zone"
                in region_masks; the 1e-8 of the centre kept (not eps), checked with check_centre_brunt2.py;
                MIN_GAP_WIDTH_CZ, MIN_WIDTH_IONIZATION, SPLIT_PROMINENCE_GAMMA1 moved to config;
                long names and Python notes in every function (each checked with a toy run).
    2026-10-09  find_convective_zones without min_gap_width: every gap between two CZs is an NCZ,
                however thin (before, a gap narrower than 1e-6 was dropped and its nodes would have been
                left without a zone). Same zones for CESAM I. References: Gabriel et al. 2014 (zone edges
                are nodes; boundary node -> CZ; semi-convective layers counted as non-convective).
    2026-10-12  save_parameters: header["X0"] -> header["X_surface"], new row X_ini, printed check
                X_initial - X_surface (diffusion?). No change in the zones or masks.
    2026-11-07  find_convective_zones: runs shorter than MIN_NODES_CZ dropped there with a WARNING;
                ionization_zones: WARNING for every segment / valley left out and for shallow valleys;
                read_zones_file: reader of the new CZ_<model>.txt format (CZ / NCZ / ION lines).
                Same zones as before (toy runs).
    2026-11-08  review: Author, Created, Input, Output, How to run; History of 07-11 brought up from the
                functions; os and unit_tests.py in Depends on / Used by; save_parameters: repeated
                X_difference line removed. Physics of every function re-checked: no change.

Last check: 08-11-2026

To do:
    - MIN_WIDTH_IONIZATION = 1e-3 may drop a real but thin H / He I zone near the surface: check it in
      the models with a very thin outer ionization zone.
    - The logT ranges of ionization_species are approximate (they depend on density, Saha); the upper
      edge 5.4 of the Fe bump may be short for some opacity tables (Miglio et al. 2007).
    - Argument order: ionization_vs_convection(ion, conv) but plot_ionization_vs_convection(conv, ion):
      unify in the review of plot_functions (run_model calls both).
    - The outer H / He I valley is labelled "Other" in CESAM III, V, VI and MESA_DS (13-10-2026,
      ionization_overlap.py): its logT_min falls in the 4.25-4.5 gap. Check logT_min in those CZ files;
      if it is ~4.3-4.4 (He I ionization), consider widening "H / He I" to 4.4 (decide BEFORE rerunning:
      the label is written in CZ_<model>.txt and used by STEP 7 and the figures).
"""
import os                                   # paths of the output files
import numpy as np                          # arrays and maths
from scipy.signal import find_peaks         # local maxima of a curve (to split merged valleys)
from config import EPS_BRUNT2, MIN_NODES_CZ, THRESHOLD_GAMMA1, MIN_WIDTH_IONIZATION, SPLIT_PROMINENCE_GAMMA1   # thresholds (see config.py)

# Ionization species and their logT ranges, at the bottom (minimum of Gamma1) of a valley.
# Used by ionization_species (references there). To add a species: one more line (label, logT_low, logT_high).
IONIZATION_SPECIES = [
    ("H / He I",    3.9, 4.25),
    ("He II",       4.5, 4.8),
    ("Fe (Z-bump)", 5.0, 5.4),
]

# ---------------------------------------------------------------
def save_parameters(model, name_model, outdir):
    """
    Write a txt table and print the global parameters of the model.

    Parameters
    ----------
    model : dict
        Model dict from load_model (any loader).
    name_model : str
        Model name, used in the file name.
    outdir : str
        Folder where the table is written.

    Output
    ------
    <outdir>/Physics_parameters_model_<name_model>.txt, and the same table on screen.
    """
    header = model["header"]                # scalars of the model (informative)
    constants = model["const"]              # constants used by the loader
    rows = [("Mass (Msun)", model["Mstar"] / constants["MSUN"]),
            ("Radius (Rsun)", model["Rstar"] / constants["RSUN"]),
            ("Luminosity (Lsun)", header["Lum_Lsun"]),
            ("Teff (K)", header["Teff"]),
            ("Age (Myr)", header["Age"] / 1e6),     # header Age is in yr (CESAM: converted from Myr by the loader, see its To do)
            ("X_surf", header["X_surface"]),    # surface X today (header key "X_surface"; it was "X0" until 12-10-2026)
            ("X_ini", header["X_initial"]),     # initial X (header["X_initial_source"] says where it came from)
            ("X_c", header["XC"]),
            ("Z_0", header["Z0"]),                  # INITIAL metallicity in every loader (MESA initial_z, CESAM Z0 of line 7)
            ("Shells", header["num_zones"])]
    # Python note: rows is a list of tuples (name, value). A tuple is like a list that cannot be changed;
    #   here each one is a row of the table.
    if "num_zones_mesa" in header:          # only GYRE models loaded with prof_path have it
        rows.append(("Shells MESA", header["num_zones_mesa"]))
    # Python note: np.savetxt writes the table; fmt="%s" writes each value as text (the rows mix text and
    #   numbers), and comments="" stops numpy from putting "# " in front of the header line.
    np.savetxt(os.path.join(outdir, f"Physics_parameters_model_{name_model}.txt"), rows,
               fmt="%s", delimiter="\t", header="Parameter\tValue", comments="")
    print(f"Parameters for the model {name_model}:\n" + "=" * 45)
    for name, value in rows:
        print(f"{name:<30}{value:>15.6f}")  # name left-aligned in 30 characters, value right-aligned with 6 decimals
    print("=" * 45)
    # Check: initial X vs surface X. They differ if the model has diffusion / settling of elements.
    X_difference = header["X_initial"] - header["X_surface"]
        # Check: initial X vs surface X. They differ if the model has diffusion / settling of elements.
    print(f"X_initial from: {header['X_initial_source']}")
    if header["X_initial_source"].startswith("surface"):         # no real initial X: the difference is 0 by construction
        print("  X_initial = X_surface (no independent initial X: this is NOT a check)")
    else:
        X_difference = header["X_initial"] - header["X_surface"]  # > 0 if hydrogen sank (settling) from the surface
        print(f"  X_initial - X_surface = {X_difference:+.2e}")
        if abs(X_difference) > 1e-3:                             # more than 0.001: the surface composition changed
            print("  WARNING: the surface X differs from the initial X: diffusion / settling? Do not quote X_surface as initial X.")
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def group_consecutive(indices_or_mask, min_nodes=1):
    """
    Group consecutive indices into segments (i_first, i_last), both INCLUSIVE.

    Parameters
    ----------
    indices_or_mask : array of int or array of bool
        Indices (e.g. [3, 4, 5, 9, 10]) or a mask (True where the condition holds).
    min_nodes : int, optional
        Segments with fewer nodes are dropped. Default 1 (keep all).

    Returns
    -------
    segments : list of tuple of int
        e.g. [3, 4, 5, 9, 10] -> [(3, 5), (9, 10)].
    """
    indices = np.asarray(indices_or_mask)                  # accept lists too
    # Python note: np.asarray turns a list into a numpy array (if it is already an array, it is not copied).
    if indices.dtype == bool:
        indices = np.where(indices)[0]                 # mask -> indices of the True values
        # Python note: np.where(mask) returns a TUPLE with one array per dimension; [0] takes the
        #   only one we have (x is 1D). E.g. [False, True, True] -> (array([1, 2]),) -> array([1, 2])
    if indices.size == 0:
        return []                                      # nothing to group
    break_positions = np.where(np.diff(indices) != 1)[0] + 1   # positions where the run of consecutive indices breaks
    # Python note: np.diff gives the jumps between neighbours. E.g. [3, 4, 5, 9, 10] -> [1, 1, 4, 1]:
    #   the jump 4 (position 2) breaks the run, so the cut is at position 2 + 1 = 3 (before the 9).
    segments = []
    for run_of_indices in np.split(indices, break_positions):   # one group per run of consecutive indices
        # Python note: np.split cuts the array at those positions: [3, 4, 5, 9, 10] -> [3, 4, 5] and [9, 10]
        if run_of_indices.size >= min_nodes:
            segments.append((int(run_of_indices[0]), int(run_of_indices[-1])))   # (first, last) of the run
            # Python note: int(...) turns numpy integers into plain Python integers (cleaner to print and save)
    return segments
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def find_convective_zones(brunt2, x, eps=EPS_BRUNT2, min_nodes=MIN_NODES_CZ):
    """
    Convective zones (N2 < -eps) and their complement (non-convective zones), in x = r/R.

    Parameters
    ----------
    brunt2 : np.ndarray
        Brunt-Vaisala frequency squared N2, s^-2. Callers pass model["brunt2"] (MESA, GYRE, and CESAM,
        where the loader derives it from A*), or model["brunt2"] - N2_NOISE for the 3D PPMSTAR models
        (run_model.py, test_ppmstar.py): the shift makes the 3D noise around N2 = 0 count as convective.
        EPS_BRUNT2 is calibrated for N2.
    x : np.ndarray
        Fractional radius x = r/R, centre -> surface.
    eps : float, optional
        A node is convective if N2 < -eps (a small margin, so numerical noise around 0 does
        not create fake zones). Default EPS_BRUNT2 (config).
    min_nodes : int, optional
        A convective zone needs at least this many consecutive nodes; shorter runs are dropped
        with a WARNING on screen (their nodes go to the NCZ). Default MIN_NODES_CZ (config).

    Returns
    -------
    convective_zones : list of tuple of float
        Convective zones (x_in, x_out).

    non_convective_zones : list of tuple of float
        The gaps between them (x_in, x_out), EVERY gap however thin (a gap holds at least one
        non-convective node, so it must have its own zone: region_masks checks that no node of the
        window is left without a zone). Neighbouring zones share their edge.

    Notes
    -----
    If N2 at the central node is ~0 and the first convective node is node 1, the centre is
    included in the zone (a convective core starts at the centre).
    Checked 05-10-2026 (check_centre_brunt2.py): in the 12 test models N2(centre) < 0,
    so node 0 is already convective and this branch is not used.
    The zone edges are mesh NODES: N2 is never interpolated across a boundary. N2 can be discontinuous
    at a convective boundary with a chemical discontinuity, and an interpolation across it misplaces the
    boundary (Gabriel et al. 2014, A&A 569, A63, Sect. 4).
    N2 includes the composition term, so N2 < 0 is a Ledoux-type criterion: semi-convective layers
    (grad_ad < grad_rad < grad_Ledoux) are counted as non-convective.
    The boundaries are recomputed here from the sign of N2 (Ledoux-type). They coincide with those of the
    evolution code where there is no composition gradient; at the edge of a convective core they can differ
    if the code used the Schwarzschild criterion for mixing (CESAM: namelist LEDOUX = F).

    History:
        2026-11-07  runs shorter than min_nodes are dropped HERE (not inside group_consecutive) with a
                    WARNING on screen. Same zones as before (checked with a toy run).
    """
    convective_nodes = np.where(brunt2 < -eps)[0]       # positions of the convective nodes

    # Convective core: if the first convective node is node 1 and N2 at the centre is ~0,
    # the zone really starts at the centre, so the central node (0) is added too
    if convective_nodes.size > 0:                       # there is at least one convective node
        core_from_node_1 = convective_nodes[0] == 1     # True if the first convective node is node 1
        centre_is_zero   = abs(brunt2[0]) <= 1e-8       # True if N2 at the centre is ~0 (it must be: g -> 0), s^-2.
                                                        # NOT eps: eps (1e-20) asks "is it negative?"; this asks "is it ~0?",
                                                        # and numerical noise at the centre can have either sign
        if core_from_node_1 and centre_is_zero:
            convective_nodes = np.insert(convective_nodes, 0, 0)   # add node 0 at the beginning
            # Python note: np.insert(array, position, value) returns a NEW array with value placed at position

    convective_zones = []
    for first_node, last_node in group_consecutive(convective_nodes):   # EVERY run of convective nodes, short ones too
        n_nodes = last_node - first_node + 1                             # nodes in this run (first and last included)
        if n_nodes < min_nodes:                                          # too short to be a zone: dropped, but not silently
            print(f"WARNING CZ dropped: x=[{x[first_node]:.6f}, {x[last_node]:.6f}]  {n_nodes} node(s) with N2 < -eps "
                  f"(< MIN_NODES_CZ = {min_nodes}): counted as NCZ")
            continue
        convective_zones.append((x[first_node], x[last_node]))          # the zone in x = r/R

    non_convective_zones = []                    # the complement: the gaps between convective zones
    gap_start = x[0]                             # start of the current gap (moves outwards)
    for x_in, x_out in convective_zones:         # edges of each convective zone
        if x_in > gap_start:                     # a real gap before this zone, however thin (no gap only for a core CZ that starts at x[0])
            non_convective_zones.append((gap_start, x_in))
        gap_start = x_out                        # the next gap starts where this zone ends
    if x[-1] > gap_start:                        # the last gap, up to the surface (none if the last CZ reaches x[-1])
        non_convective_zones.append((gap_start, x[-1]))

    return convective_zones, non_convective_zones
    # Python note: "return a, b" returns a TUPLE of two things; the caller unpacks it with
    #   conv_zones, no_conv_zones = find_convective_zones(...)
# ---------------------------------------------------------------



# ---------------------------------------------------------------

# ---------------------------------------------------------------
# ---------------------------------------------------------------
def mass_in_zones(x, Mr, convective_zones):
    """
    Print AND return the percentage of the stellar mass inside each convective zone.

    Parameters
    ----------
    x : np.ndarray
        Fractional radius x = r/R, centre -> surface.
    Mr : np.ndarray
        Mass inside r, g.
    convective_zones : list of tuple of float
        The convective zones (x_in, x_out) of find_convective_zones (the print labels them "CZ").
        Only caller: run_model.py (STEP 2, conv_zones).

    Returns
    -------
    mass_percentages : list of tuple of float
        One (x_in, x_out, % of M*) per convective zone, in the same order as convective_zones
        (run_model writes them in CZ_<model>.txt).
    """
    total_mass = Mr[-1]                                   # mass inside the last node = M* (GYRE: + the tiny atmosphere mass), g
    mass_percentages = []                                 # (x_in, x_out, % of M*) of each zone, returned at the end
    for x_in, x_out in convective_zones:
        mass_in_zone = np.interp(x_out, x, Mr) - np.interp(x_in, x, Mr)   # Mr at the outer edge - Mr at the inner edge, g
        # Python note: np.interp(x_new, x, y) gives y at x_new by straight-line interpolation between the two
        #   nodes around it. Here the zone edges ARE nodes (find_convective_zones takes them from x), so it
        #   just returns Mr at those nodes.
        percentage = 100 * mass_in_zone / total_mass                      # % of M* inside this zone
        mass_percentages.append((x_in, x_out, percentage))
        print(f"CZ x=[{x_in:.4f}, {x_out:.4f}]  dr/R={x_out - x_in:.4f}  ->  "
              f"Mass = {percentage:6.3f}% of M*")
    return mass_percentages
# ---------------------------------------------------------------
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def ionization_species(logT):
    """
    Species label of an ionization valley, from logT at its minimum of Gamma1.

    Ranges (IONIZATION_SPECIES, top of the module): H / He I 3.9-4.25 | He II 4.5-4.8 | Fe (Z-bump) 5.0-5.4.
    The gaps between the ranges are labelled "Other" on purpose (not forced into a species).

    Notes
    -----
    - The ranges are approximate: the ionization temperature also depends on density
      (Saha equation), so they are valid for typical stellar envelopes.
    - "Fe (Z-bump)" means that the Gamma1 valley lies at the temperature of the iron-group
      OPACITY bump (T ~ 2e5 K, logT ~ 5.3). The Z-bump is an opacity maximum, not a Gamma1
      dip: in massive stars radiation pressure also lowers Gamma1 (see THRESHOLD_GAMMA1 in config).

    References
    ----------
    Ionization and Gamma1:
        Kippenhahn, Weigert & Weiss 2012, Stellar Structure and Evolution, 2nd ed., Springer:
            Sect. 14.4 (ionization energies: H 13.598 eV, He I 24.587 eV, He II 54.418 eV) and
            Fig. 14.1, p. 135 (Sun: the H and He I zones overlap in one valley of nabla_ad,
            the He II zone is a separate one) -> the labels "H / He I" and "He II".
        Cox 1980, The Theory of Stellar Pulsation, Princeton University Press
    Temperatures of the zones in A and B pulsators (they support the logT ranges):
        H + He I, one combined thin zone, T ~ 14 000 K (logT ~ 4.15) in delta Scuti:
            Antoci et al. 2013 (arXiv:1307.7589); Antoci et al. 2014 (arXiv:1411.0931)
        He II, T ~ 40 000 - 50 000 K (logT ~ 4.60 - 4.70) in delta Scuti:
            Antoci et al. 2014 (arXiv:1411.0931); Antoci et al. 2013 (arXiv:1307.7589)
        He II opacity rise at logT ~ 4.65, Z-bump at logT ~ 5.3 (M-shell of Fe), in beta Cep models:
            Walczak et al. 2015, A&A (doi:10.1051/0004-6361/201526824)
        Fe secondary feature at logT ~ 5.06 (delta Scuti): Balona, Daszynska-Daszkiewicz &
            Pamyatnykh 2015, MNRAS (arXiv:1505.07216)
        Z-bump up to ~3e5 K (logT ~ 5.5) with the OP tables: Miglio, Montalban & Dupret 2007,
            MNRAS (arXiv:astro-ph/0610789) -> the upper edge 5.4 may be short for some opacity tables.
    He II zone (delta Scuti, HADS, Cepheids):
        Baker & Kippenhahn 1962, Z. Astrophys. 54, 114
    Fe opacity bump (beta Cephei):
        Iglesias, Rogers & Wilson 1992, ApJ 397, 717
        Dziembowski & Pamyatnykh 1993, MNRAS 262, 204
        Gautschy & Saio 1993, MNRAS 262, 213
    Excitation in each class of pulsator:
        Aerts, Christensen-Dalsgaard & Kurtz 2010, Asteroseismology, Springer
    Signature of the He ionization zone in the frequencies:
        Houdek & Gough 2007, MNRAS 375, 861
    """
    for species, logT_low, logT_high in IONIZATION_SPECIES:   # the ranges, from the coolest to the hottest
        if logT_low <= logT <= logT_high:                     # logT inside this range (edges included)
            return species
    return "Other"                                            # in a gap between the ranges, or outside all of them
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def ionization_zones(x, Gamma1, T, threshold=THRESHOLD_GAMMA1, min_width=MIN_WIDTH_IONIZATION,
                     split_prominence=SPLIT_PROMINENCE_GAMMA1):
    """
    Partial ionization zones: segments where Gamma1 < threshold.

    If a segment has inner peaks of Gamma1 (prominence > split_prominence), it is split at them:
    each valley is one zone. The species is decided with logT AT THE MINIMUM of the valley
    (its bottom). Two valleys split at a peak share that peak node as their common edge.
    Everything that is left out is printed as a WARNING: segments and valleys narrower than
    min_width, and shallow valleys (a clear minimum of Gamma1 that stays above threshold).

    Parameters
    ----------
    x : np.ndarray
        Fractional radius x = r/R.
    Gamma1 : np.ndarray
        First adiabatic exponent.
    T : np.ndarray
        Temperature, K.
    threshold : float, optional
        Gamma1 below this -> partial ionization. Default THRESHOLD_GAMMA1 (config).
    min_width : float, optional
        Zones narrower than this in x are numerical ripples and are skipped. Default MIN_WIDTH_IONIZATION (config).
    split_prominence : float, optional
        Minimum prominence of an inner Gamma1 peak to split two valleys, and of a minimum of Gamma1 to be
        reported as a shallow valley. Default SPLIT_PROMINENCE_GAMMA1 (config).

    Returns
    -------
    zones : list of dict
        One dict per zone: x_start, x_end, Gamma1_min, logT_med (log10 of the MEDIAN T), logT_min, species.

    History:
        2026-09-17  Fe (Z-bump) + splitting of merged valleys + logT_min (beta Cep came out 'Other').
        2026-09-24  key 'specie' renamed to 'species' ('specie' means coins in English).
        2026-11-07  WARNING on screen for everything left out (narrow segments, narrow valleys, shallow
                    valleys above threshold). Same zones as before (checked with a toy run).
    """
    zones = []
    for segment_start, segment_end in group_consecutive(Gamma1 < threshold):   # first and last node of each segment below the threshold
        # Python note: "continue" jumps straight to the next turn of the loop (the next segment)
        if x[segment_end] - x[segment_start] < min_width:      # too narrow: numerical ripple, skip (with a warning)
            print(f"WARNING ionization segment dropped: x=[{x[segment_start]:.6f}, {x[segment_end]:.6f}]  "
                  f"width={x[segment_end] - x[segment_start]:.2e} < MIN_WIDTH_IONIZATION = {min_width:.0e}  "
                  f"Gamma1_min={np.min(Gamma1[segment_start:segment_end + 1]):.4f}")
            continue

        inner_peaks, _ = find_peaks(Gamma1[segment_start:segment_end + 1], prominence=split_prominence)
        # Python note: find_peaks returns (positions of the peaks, a dict of their properties); we only need the
        #   positions, so the dict goes to "_" (the usual name for "not used"). The positions are counted from
        #   the start of the SLICE, not of the whole array: that is why segment_start is added below.
        # Python note: the slice a[i:j + 1] includes node j (a slice stops BEFORE its end index).

        # Valley edges: start of the segment, each inner peak, end of the segment.
        #   E.g. no inner peak -> [start, end] (one valley); one peak -> [start, peak, end] (two valleys).
        #   Two neighbouring valleys share the peak node (zero width in x: no double counting in an interval).
        valley_edges = [segment_start]
        for peak in inner_peaks:
            valley_edges.append(segment_start + int(peak))     # position in the slice -> position in the whole array
        valley_edges.append(segment_end)

        for valley_number in range(len(valley_edges) - 1):     # one turn per valley (N edges -> N - 1 valleys)
            valley_start = valley_edges[valley_number]
            valley_end = valley_edges[valley_number + 1]
            valley_bottom = valley_start + int(np.argmin(Gamma1[valley_start:valley_end + 1]))   # node where this valley is deepest
            # Python note: np.argmin gives the POSITION of the smallest value (np.min would give the value itself)
            logT_min = np.log10(T[valley_bottom])               # log10 T at the bottom: decides the species
            if x[valley_end] - x[valley_start] < min_width:    # this valley alone is too narrow: skip it (with a warning)
                print(f"WARNING ionization valley dropped: x=[{x[valley_start]:.6f}, {x[valley_end]:.6f}]  "
                      f"width={x[valley_end] - x[valley_start]:.2e} < MIN_WIDTH_IONIZATION = {min_width:.0e}  "
                      f"Gamma1_min={Gamma1[valley_bottom]:.4f}  logT_min={logT_min:.4f}")
                continue
            zones.append(dict(x_start=x[valley_start], x_end=x[valley_end],
                              Gamma1_min=Gamma1[valley_bottom],
                              logT_med=np.log10(np.median(T[valley_start:valley_end + 1])),   # log10 of the MEDIAN T of the valley
                              logT_min=logT_min,
                              species=ionization_species(logT_min)))

    # Shallow valleys: a clear minimum of Gamma1 (prominence >= split_prominence) that never goes below
    #   threshold, so it is in no zone. Only reported, never added to the zones.
    #   Prominence, not a second fixed level: with strong radiation pressure Gamma1 is a bit below 5/3 in the
    #   whole star, and a fixed level would flag all of it.
    minima_of_Gamma1, _ = find_peaks(-Gamma1, prominence=split_prominence)   # minima of Gamma1 = peaks of -Gamma1
    for minimum in minima_of_Gamma1:
        if Gamma1[minimum] >= threshold:                       # this minimum stays above the threshold: no zone there
            print(f"WARNING shallow Gamma1 valley (not a zone): x={x[minimum]:.6f}  Gamma1_min={Gamma1[minimum]:.4f} "
                  f">= THRESHOLD_GAMMA1 = {threshold:.2f}  logT={np.log10(T[minimum]):.4f}")
    return zones
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def ionization_vs_convection(ionization_zone_list, convective_zones):
    """
    Overlap in x of each ionization zone with the convective zones. Prints it AND returns the same
    text (list of lines), so that run_model can save it in CZ_<model>.txt.

    Parameters
       ----------
       ionization_zone_list : list of dict
           Output of ionization_zones.
       convective_zones : list of tuple of float
           Convective zones (x_in, x_out), output of find_convective_zones.

    Returns
    -------
       lines : list of str
           The same text that is printed, one line per item (run_model writes it in CZ_<model>.txt).
    
    """
    lines = []
    for zone_number, zone in enumerate(ionization_zone_list, 1):    # zone_number = 1, 2, ... (not 0, 1, ...)
        x_start = zone["x_start"]
        x_end = zone["x_end"]
        lines.append(f"Ionization #{zone_number}: x in [{x_start:.4f}, {x_end:.4f}]  Gamma1_min={zone['Gamma1_min']:.3f}  "
                     f"logT_min={zone['logT_min']:.2f} (decides the species)  logT_median={zone['logT_med']:.2f}  -> {zone['species']}")
        n_overlaps = 0
        for cz_start, cz_end in convective_zones:
            overlap_width = min(x_end, cz_end) - max(x_start, cz_start)   # length of the intersection (negative = no overlap)
            if overlap_width > 0:                # Python note: two intervals [a1, b1] and [a2, b2] overlap from max(a1, a2) to min(b1, b2);
               #   if that "end" is before that "start", the difference is negative: they do not touch.
                n_overlaps = n_overlaps + 1
                lines.append(f"  overlaps CZ [{cz_start:.4f}, {cz_end:.4f}]  width={overlap_width:.4f}  "
                             f"({100 * overlap_width / (x_end - x_start):.0f}% ioniz, {100 * overlap_width / (cz_end - cz_start):.0f}% CZ)")
        if n_overlaps == 0:
            lines.append("  No overlap with any CZ")
    print("\n".join(lines))
    return lines
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def read_zones_file(path):
    """
    Read a CZ_<model>.txt written by run_model (STEP 2, format of 07-11-2026). The ONE reader of that file:
    every script that needs the zones uses it.

    Parameters
    ----------
    path : str
        Path of the CZ_<model>.txt file.

    Returns
    -------
    convective_zones : list of tuple of float
        (x_in, x_out) of each CZ, the same as find_convective_zones.
    non_convective_zones : list of tuple of float
        (x_in, x_out) of each NCZ, the same as find_convective_zones.
    ionization_zone_list : list of dict
        x_start, x_end, Gamma1_min, logT_min, logT_med, species: the same keys as ionization_zones.

    Notes
    -----
    n_nodes, mass_% and logT at the edges of the CZ lines, and the OVERLAP lines, are only for the
    reader of the file: they are not returned.
    An old CZ file (Python lists written as text, before 07-11-2026) has no CZ / NCZ lines: it stops
    with an error instead of returning empty zones (a figure would lose its shading without saying it).

    Example
    -------
    >>> conv_zones, nonconv_zones, ion_zones = read_zones_file("results_X/CZ_X.txt")
    """
    convective_zones = []
    non_convective_zones = []
    ionization_zone_list = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            words = line.split()                       # the columns, split by spaces
            # Python note: line.split() with no argument splits at any run of spaces and drops the "\n"
            if not words:                              # empty line
                continue
            if words[0] == "CZ":
                convective_zones.append((float(words[1]), float(words[2])))
            elif words[0] == "NCZ":
                non_convective_zones.append((float(words[1]), float(words[2])))
            elif words[0] == "ION":
                ionization_zone_list.append(dict(x_start=float(words[1]), x_end=float(words[2]),
                                                 Gamma1_min=float(words[3]), logT_min=float(words[4]),
                                                 logT_med=float(words[5]),
                                                 species=" ".join(words[6:])))   # the rest of the line: "H / He I" has spaces
                # Python note: " ".join(list) glues the words back with one space: ["H", "/", "He", "I"] -> "H / He I"
    if not convective_zones and not non_convective_zones:   # every star has at least one zone: this is not the new format
        raise ValueError(f"{path}: no CZ / NCZ lines. Old format (before 07-11-2026)? Run run_model again for this model")
    return convective_zones, non_convective_zones, ionization_zone_list
# ---------------------------------------------------------------
def build_regions(x, convective_zones, non_convective_zones):
    """
    Regions as {name: (x0, x1)}: ALL, CZ_1..n, NCZ_1..m. For figures and to label transitions.

    Parameters
    ----------
    x : np.ndarray
        Fractional radius x = r/R.
    convective_zones, non_convective_zones : list of tuple of float
        Output of find_convective_zones.

    Returns
    -------
    regions : dict
        {"ALL": (x[0], x[-1]), "CZ_1": (x_in, x_out), ..., "NCZ_1": ...}
    """
    regions = {"ALL": (x[0], x[-1])}                               # the whole star
    for zone_number, zone in enumerate(convective_zones, 1):       # CZ_1, CZ_2, ... numbered from the centre outwards
        regions[f"CZ_{zone_number}"] = zone
    for zone_number, zone in enumerate(non_convective_zones, 1):   # NCZ_1, NCZ_2, ...
        regions[f"NCZ_{zone_number}"] = zone
    # Python note: regions[new_key] = value adds a new entry to the dict. Since Python 3.7 a dict keeps the
    #   order in which the keys were added, so the regions come out as ALL, CZ_1, CZ_2, ..., NCZ_1, ...
    return regions
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def region_windows(convective_zones, non_convective_zones, xlim):
    """
    Integration windows, {name: [(a, b), ...]}, clipped to xlim: WS, CZ_all, CZ_i, NCZ_all, NCZ_i.

    Neighbouring windows share their edge on purpose: in an integral a single point has zero
    measure. The strict no-double-counting of nodes is the job of region_masks.
    Zones that do not touch xlim are left out, so the names keep the numbering of the whole
    star (e.g. there may be CZ_2 without CZ_1), the same as in build_regions.

    Parameters
    ----------
    convective_zones, non_convective_zones : list of tuple of float
        Output of find_convective_zones.
    xlim : tuple of float
        (x_min, x_max) of the working window.

    Returns
    -------
    windows : dict
        {"WS": [xlim], "CZ_all": [...], "CZ_1": [(a, b)], ..., "NCZ_all": [...], "NCZ_1": ...}
    """
    windows = {"WS": [xlim]}                                    # the whole working window
    for family_name, zones in (("CZ", convective_zones), ("NCZ", non_convective_zones)):
        # Python note: this loop runs twice, once per family; each turn unpacks a pair (name, list of zones)
        windows_per_zone = {}                                   # {"CZ_1": [window], ...}
        family_windows = []                                     # all the windows of this family together
        for zone_number, (zone_start, zone_end) in enumerate(zones, 1):
            # Python note: enumerate gives (number, zone) and the zone is itself a pair, so it is unpacked
            #   with a second set of brackets: zone_number, (zone_start, zone_end)
            overlaps_window = zone_end > xlim[0] and zone_start < xlim[1]   # True if the zone overlaps the working window (even partly)
            if overlaps_window:
                part_in_window = (max(zone_start, xlim[0]), min(zone_end, xlim[1]))   # the part of the zone inside xlim
                windows_per_zone[f"{family_name}_{zone_number}"] = [part_in_window]
                family_windows.append(part_in_window)
        windows[f"{family_name}_all"] = family_windows
        windows.update(windows_per_zone)                        # add the single zones after the family
        # Python note: dict.update(other_dict) copies every entry of other_dict into this dict
    return windows
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def region_masks(x, convective_zones, non_convective_zones, xlim):
    """
    Node masks, {name: mask over x}, restricted to xlim: WS, CZ_all, CZ_1..n, NCZ_all, NCZ_1..m.

    Every node belongs to one zone only. The convective zones are built FIRST with closed
    intervals [a, b]: their edge nodes are convective (N2 < -eps). The NCZs are closed too,
    but they give up any node already taken by a CZ, so a boundary node always goes to the CZ.
    This follows the idea that a convective boundary is defined from the convective side
    (Gabriel et al. 2014, A&A 569, A63, Sect. 2 and conclusion 1).

    Two zones of the same family never share a node: find_convective_zones builds each CZ from
    CONSECUTIVE convective nodes, so two CZs always have at least one radiative node between them.
    If zones are ever built another way, the check on 'zones_claiming_each_node' stops the program
    instead of counting a node twice.

    Parameters
    ----------
    x : np.ndarray
        Fractional radius x = r/R.
    convective_zones, non_convective_zones : list of tuple of float
        Output of find_convective_zones.
    xlim : tuple of float
        (x_min, x_max) of the working window.

    Returns
    -------
    masks : dict
        {"WS": mask, "CZ_all": mask, "CZ_1": mask, ..., "NCZ_all": mask, "NCZ_1": ...}

    History:
        2026-09-24  closed intervals for all zones + check on 'claims'. Before, zones were
                    half-open [a, b) except the last of each family, so the OUTER edge node of
                    every CZ except the last (a convective node) went to the NCZ.
        2026-10-05  check that no node of the window is left without a zone.
    """
    in_window = (x >= xlim[0]) & (x <= xlim[1])                 # nodes inside the working window
    masks = {"WS": in_window}
    for family_name, zones in (("CZ", convective_zones), ("NCZ", non_convective_zones)):   # CZ first, then NCZ
        masks_per_zone = {}
        for zone_number, (zone_start, zone_end) in enumerate(zones, 1):
            nodes_in_zone = (x >= zone_start) & (x <= zone_end) & in_window   # closed interval [start, end], inside the window
            if family_name == "NCZ":
                nodes_in_zone = nodes_in_zone & ~masks["CZ_all"]  # a node already in a CZ stays in the CZ
            masks_per_zone[f"{family_name}_{zone_number}"] = nodes_in_zone
        if masks_per_zone:                                      # Python note: an empty dict counts as False
            zones_claiming_each_node = np.sum(list(masks_per_zone.values()), axis=0)   # how many zones of this family claim each node
            # Python note: np.sum(list of masks, axis=0) adds the masks node by node (True = 1, False = 0)
            if np.any(zones_claiming_each_node > 1):            # impossible today (see docstring), a guard for the future
                raise ValueError(f"a node belongs to two {family_name} zones at the same time: the zones overlap")
            masks[f"{family_name}_all"] = np.any(list(masks_per_zone.values()), axis=0)   # True if the node is in ANY zone of the family
        else:
            masks[f"{family_name}_all"] = np.zeros_like(in_window)   # no zones of this family: all False
            # Python note: np.zeros_like(a) makes an array of the same shape and type as a, full of zeros (False here)
        masks.update(masks_per_zone)
    if np.any(masks["CZ_all"] & masks["NCZ_all"]):              # safety check: no node in both families
        raise ValueError("Mesh points in CZ and NCZ at the same time")
    # Safety check: every node of the working window belongs to one family (CZ or NCZ), none is left out
    nodes_without_zone = masks["WS"] & ~masks["CZ_all"] & ~masks["NCZ_all"]
    if np.any(nodes_without_zone):
        raise ValueError(f"{np.sum(nodes_without_zone)} nodes of the window are in no zone, "
                         f"first one at x = {x[nodes_without_zone][0]:.6f}")
    return masks
# ---------------------------------------------------------------