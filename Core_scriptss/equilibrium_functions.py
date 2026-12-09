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
    run_model.py calls it in STEP 2 (zones) and STEPS 5-6 (regions, masks). 
Main functions:
    save_parameters          txt table + print of M, R, L, Teff, age, X_surf, X_ini, Xc, Z0
    group_consecutive        groups consecutive indices into segments (used in zones and nl_regions)
    find_convective_zones    segments with N2 < -eps and their complement, in x = r/R
    mass_in_zones            % of the stellar mass inside each convective zone
    IONIZATION_SPECIES       table (label, logT_low, logT_high) of the species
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
    run_model.py, analysis_functions.py 
    

References:
    Gabriel, Noels, Montalban & Miglio 2014, A&A 569, A63: "Proper use of Schwarzschild Ledoux criteria
        in stellar evolution computations" (convective boundaries: convective side, no interpolation
        across a discontinuity, double mesh points).
Last check: 08-11-2026

STATUS: STABLE

"""
import os                                   
import numpy as np                          
from scipy.signal import find_peaks         
from config import EPS_BRUNT2, MIN_NODES_CZ, THRESHOLD_GAMMA1, MIN_WIDTH_IONIZATION, SPLIT_PROMINENCE_GAMMA1  

# Ionization species and their logT ranges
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
    header = model["header"]                
    constants = model["const"]             
    rows = [("Mass (Msun)", model["Mstar"] / constants["MSUN"]),
            ("Radius (Rsun)", model["Rstar"] / constants["RSUN"]),
            ("Luminosity (Lsun)", header["Lum_Lsun"]),
            ("Teff (K)", header["Teff"]),
            ("Age (Myr)", header["Age"] / 1e6),     
            ("X_surf", header["X_surface"]),    
            ("X_ini", header["X_initial"]),     
            ("X_c", header["XC"]),
            ("Z_0", header["Z0"]),                  
            ("Shells", header["num_zones"])]
    if "num_zones_mesa" in header:          
        rows.append(("Shells MESA", header["num_zones_mesa"]))
    np.savetxt(os.path.join(outdir, f"Physics_parameters_model_{name_model}.txt"), rows,
               fmt="%s", delimiter="\t", header="Parameter\tValue", comments="")
    print(f"Parameters for the model {name_model}:\n" + "=" * 45)
    for name, value in rows:
        print(f"{name:<30}{value:>15.6f}")  
    print("=" * 45)
    X_difference = header["X_initial"] - header["X_surface"]
    print(f"X_initial from: {header['X_initial_source']}")
    if header["X_initial_source"].startswith("surface"):         
        print("  X_initial = X_surface (no independent initial X: this is NOT a check)")
    else:
        X_difference = header["X_initial"] - header["X_surface"]  
        print(f"  X_initial - X_surface = {X_difference:+.2e}")
        if abs(X_difference) > 1e-3:                             
            print("  WARNING: the surface X differs from the initial X")
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def group_consecutive(indices_or_mask, min_nodes=1):
    """
    Group consecutive indices into segments (i_first, i_last), both INCLUSIVE.

    Parameters
    ----------
    indices_or_mask : array of int or array of bool
    min_nodes : int, optional
        Segments with fewer nodes are dropped. 

    Returns
    -------
    segments : list of tuple of int
    """
    indices = np.asarray(indices_or_mask)                  
    if indices.dtype == bool:
        indices = np.where(indices)[0]                 
    if indices.size == 0:
        return []                                      
    break_positions = np.where(np.diff(indices) != 1)[0] + 1   
    segments = []
    for run_of_indices in np.split(indices, break_positions):   
        if run_of_indices.size >= min_nodes:
            segments.append((int(run_of_indices[0]), int(run_of_indices[-1])))   
    return segments
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def find_convective_zones(brunt2, x, eps=EPS_BRUNT2, min_nodes=MIN_NODES_CZ):
    """
    Convective zones (N2 < -eps) and their complement (non-convective zones), in x = r/R.

    Parameters
    ----------
    brunt2 : np.ndarray
        Brunt-Vaisala frequency squared N2, s^-2. 
    x : np.ndarray
        Fractional radius x = r/R, centre -> surface.
    eps : float, optional
        A node is convective if N2 < -eps (a small margin, so numerical noise around 0 does
        not create fake zones). Default EPS_BRUNT2 (config).
    min_nodes : int, optional
        A convective zone needs at least this many consecutive nodes

    Returns
    -------
    convective_zones : list of tuple of float
        Convective zones (x_in, x_out).

    non_convective_zones : list of tuple of float
        The gaps between them (x_in, x_out), EVERY gap however thin (a gap holds at least one
        non-convective node, so it must have its own zone: region_masks checks that no node of the
        window is left without a zone). Neighbouring zones share their edge.
    """
    convective_nodes = np.where(brunt2 < -eps)[0]       
    if convective_nodes.size > 0:                       
        core_from_node_1 = convective_nodes[0] == 1     
        centre_is_zero   = abs(brunt2[0]) <= 1e-8       
        if core_from_node_1 and centre_is_zero:
            convective_nodes = np.insert(convective_nodes, 0, 0)   
    convective_zones = []
    for first_node, last_node in group_consecutive(convective_nodes):   
        n_nodes = last_node - first_node + 1                             
        if n_nodes < min_nodes:                                          
            print(f"WARNING CZ dropped: x=[{x[first_node]:.6f}, {x[last_node]:.6f}]  {n_nodes} node(s) with N2 < -eps "
                  f"(< MIN_NODES_CZ = {min_nodes}): counted as NCZ")
            continue
        convective_zones.append((x[first_node], x[last_node]))          

    non_convective_zones = []                   
    gap_start = x[0]                             
    for x_in, x_out in convective_zones:         
        if x_in > gap_start:                     
            non_convective_zones.append((gap_start, x_in))
        gap_start = x_out                        
    if x[-1] > gap_start:                        
        non_convective_zones.append((gap_start, x[-1]))

    return convective_zones, non_convective_zones
# ---------------------------------------------------------------



# ---------------------------------------------------------------

# ---------------------------------------------------------------
# ---------------------------------------------------------------
def mass_in_zones(x, Mr, convective_zones):
    """
    Print and return the percentage of the stellar mass inside each convective zone.

    Parameters
    ----------
    x : np.ndarray
        Fractional radius x = r/R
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
    total_mass = Mr[-1]                                   
    mass_percentages = []                                 
    for x_in, x_out in convective_zones:
        mass_in_zone = np.interp(x_out, x, Mr) - np.interp(x_in, x, Mr)   
        percentage = 100 * mass_in_zone / total_mass                      #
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
    The gaps between the ranges are labelled "Other" 
    """
    for species, logT_low, logT_high in IONIZATION_SPECIES:  
        if logT_low <= logT <= logT_high:                     
            return species
    return "Other"                                           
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
    """
    zones = []
    for segment_start, segment_end in group_consecutive(Gamma1 < threshold):   
        if x[segment_end] - x[segment_start] < min_width:      
            print(f"WARNING ionization segment dropped: x=[{x[segment_start]:.6f}, {x[segment_end]:.6f}]  "
                  f"width={x[segment_end] - x[segment_start]:.2e} < MIN_WIDTH_IONIZATION = {min_width:.0e}  "
                  f"Gamma1_min={np.min(Gamma1[segment_start:segment_end + 1]):.4f}")
            continue

        inner_peaks, _ = find_peaks(Gamma1[segment_start:segment_end + 1], prominence=split_prominence)
        valley_edges = [segment_start]
        for peak in inner_peaks:
            valley_edges.append(segment_start + int(peak))     
        valley_edges.append(segment_end)

        for valley_number in range(len(valley_edges) - 1):     
            valley_start = valley_edges[valley_number]
            valley_end = valley_edges[valley_number + 1]
            valley_bottom = valley_start + int(np.argmin(Gamma1[valley_start:valley_end + 1]))   
            logT_min = np.log10(T[valley_bottom])              
            if x[valley_end] - x[valley_start] < min_width:   
                print(f"WARNING ionization valley dropped: x=[{x[valley_start]:.6f}, {x[valley_end]:.6f}]  "
                      f"width={x[valley_end] - x[valley_start]:.2e} < MIN_WIDTH_IONIZATION = {min_width:.0e}  "
                      f"Gamma1_min={Gamma1[valley_bottom]:.4f}  logT_min={logT_min:.4f}")
                continue
            zones.append(dict(x_start=x[valley_start], x_end=x[valley_end],
                              Gamma1_min=Gamma1[valley_bottom],
                              logT_med=np.log10(np.median(T[valley_start:valley_end + 1])),  
                              logT_min=logT_min,
                              species=ionization_species(logT_min)))
    minima_of_Gamma1, _ = find_peaks(-Gamma1, prominence=split_prominence)   
    for minimum in minima_of_Gamma1:
        if Gamma1[minimum] >= threshold:                      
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
            overlap_width = min(x_end, cz_end) - max(x_start, cz_start)  
            if overlap_width > 0:               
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
    Read a CZ_<model>.txt written by run_model (
    """
    convective_zones = []
    non_convective_zones = []
    ionization_zone_list = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            words = line.split()                       
            if not words:                              
                continue
            if words[0] == "CZ":
                convective_zones.append((float(words[1]), float(words[2])))
            elif words[0] == "NCZ":
                non_convective_zones.append((float(words[1]), float(words[2])))
            elif words[0] == "ION":
                ionization_zone_list.append(dict(x_start=float(words[1]), x_end=float(words[2]),
                                                 Gamma1_min=float(words[3]), logT_min=float(words[4]),
                                                 logT_med=float(words[5]),
                                                 species=" ".join(words[6:])))  
    if not convective_zones and not non_convective_zones:  
        raise ValueError(f"{path}: no CZ / NCZ lines. Run run_model again for this model")
    return convective_zones, non_convective_zones, ionization_zone_list
# ---------------------------------------------------------------
def build_regions(x, convective_zones, non_convective_zones):
    """
    Regions as {name: (x0, x1)}: ALL, CZ_1..n, NCZ_1..m. For figures and to label transitions.
    """
    regions = {"ALL": (x[0], x[-1])}                              
    for zone_number, zone in enumerate(convective_zones, 1):      
        regions[f"CZ_{zone_number}"] = zone
    for zone_number, zone in enumerate(non_convective_zones, 1):  
        regions[f"NCZ_{zone_number}"] = zone

    return regions
# ---------------------------------------------------------------

# ---------------------------------------------------------------
def region_windows(convective_zones, non_convective_zones, xlim):
    """
    Integration windows, {name: [(a, b), ...]}, clipped to xlim: WS, CZ_all, CZ_i, NCZ_all, NCZ_i.
    """
    windows = {"WS": [xlim]}                                   
    for family_name, zones in (("CZ", convective_zones), ("NCZ", non_convective_zones)):
        windows_per_zone = {}                                 
        family_windows = []                                    
        for zone_number, (zone_start, zone_end) in enumerate(zones, 1):
            overlaps_window = zone_end > xlim[0] and zone_start < xlim[1]  
            if overlaps_window:
                part_in_window = (max(zone_start, xlim[0]), min(zone_end, xlim[1]))   
                windows_per_zone[f"{family_name}_{zone_number}"] = [part_in_window]
                family_windows.append(part_in_window)
        windows[f"{family_name}_all"] = family_windows
        windows.update(windows_per_zone)                        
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
    """
    in_window = (x >= xlim[0]) & (x <= xlim[1])                 
    masks = {"WS": in_window}
    for family_name, zones in (("CZ", convective_zones), ("NCZ", non_convective_zones)):   
        masks_per_zone = {}
        for zone_number, (zone_start, zone_end) in enumerate(zones, 1):
            nodes_in_zone = (x >= zone_start) & (x <= zone_end) & in_window   
            if family_name == "NCZ":
                nodes_in_zone = nodes_in_zone & ~masks["CZ_all"]  
            masks_per_zone[f"{family_name}_{zone_number}"] = nodes_in_zone
        if masks_per_zone:                                     
            zones_claiming_each_node = np.sum(list(masks_per_zone.values()), axis=0)  
            if np.any(zones_claiming_each_node > 1):           
                raise ValueError(f"a node belongs to two {family_name} zones at the same time: the zones overlap")
            masks[f"{family_name}_all"] = np.any(list(masks_per_zone.values()), axis=0)  
        else:
            masks[f"{family_name}_all"] = np.zeros_like(in_window) 
        masks.update(masks_per_zone)
    if np.any(masks["CZ_all"] & masks["NCZ_all"]):             
        raise ValueError("Mesh points in CZ and NCZ at the same time")
    nodes_without_zone = masks["WS"] & ~masks["CZ_all"] & ~masks["NCZ_all"]
    if np.any(nodes_without_zone):
        raise ValueError(f"{np.sum(nodes_without_zone)} nodes of the window are in no zone, "
                         f"first one at x = {x[nodes_without_zone][0]:.6f}")
    return masks
# ---------------------------------------------------------------
