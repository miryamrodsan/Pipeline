"""
noise_cut.py

Purpose:
    Find where the numerical profiles of one mode are NOISY, and suggest how many nodes to cut at
    the centre and at the surface so that the analysis does not see that noise. It also ranks the
    terms of the equations by their noise (a help to choose config.TERMS_EXCLUDE).
    It only SUGGESTS: the window really used by the analysis is X_CUT_LOW, X_CUT_SUP in config.py.

How "noisy" is measured (two meters, both on a piece of a profile):
    osc  = fraction of TURNING POINTS: the fraction of steps where the curve changes direction
           (up -> down or down -> up). A smooth, well-sampled curve gives ~0; pure noise gives ~2/3.
           (Brockwell & Davis 2002, Sect. 1.6; Kendall 1976). 
    hf   = high-frequency content: std(profile - its 5-point running mean) / std(profile).
           Posteriori noise estimators of Czesla, Molle & Schmitt 2018, which include the
           DER_SNR algorithm (Stoehr et al. 2008) as a special case. 
    A piece is NOISY if osc > 0.15 or hf > 0.15. The 0.15 thresholds and the window sizes are
    practical choices (tested on the project models)
How the cut is decided (dynamic_cut), separately at each edge (centre and surface):
    (a) CLEANING    : the nodes that the noisiest "propagating" variable needs to remove;
    (b) MINIMUM     : a fixed hygiene cut (2 nodes by default);
    (c) STANDARD    : a fixed window in x (x >= 1e-4 by default), so that models are comparable.
    The LARGEST of the three wins . The report says which one won at each edge.

Main functions:
    osc               the turning-point meter (module level: shared by the two scans)
    noisy_terms       the worst oscillation of each TERM, by boxes -> suggestion for TERMS_EXCLUDE
    dynamic_cut       the engine: cut + report (screen, and a txt file if save_path is given)
    suggest_cut       the wrapper used by run_model: standard test dict, silent
    
References:
    Kendall, M. G. 1976, Time-Series, 2nd ed., Griffin (the turning point test).
    Czesla, S., Molle, T. & Schmitt, J. H. M. M. 2018, A&A 609, A39: a posteriori noise estimation in
        variable data sets.
    Stoehr, F., White, R., Smith, M., et al. 2008, ASP Conf. Ser. 394, 505: the DER_SNR algorithm.

Depends on:
    numpy, config (OSC_TERM_MAX) (and io, contextlib, datetime from the standard library).

Used by:
    run_model.py (suggest_cut, noisy_terms)
    
STATUS: TO IMPROVE
Last check: 08-12-2026.

"""
import io                                    
import numpy as np                          
from contextlib import redirect_stdout      
from datetime import datetime                
from config import OSC_TERM_MAX, HF_TERM_MAX   


NUMBER_OF_BOXES = 40  
CONSTANT_RTOL = 1e-12  

# ---------------------------------------------------------------
def osc(profile):
    """
    Fraction of turning points of a piece of profile: 0 = monotonic pieces (smooth),
    ~2/3 = pure noise, 1 = perfect zigzag (every step changes direction).
    """
    profile = np.asarray(profile)
    profile = profile[np.isfinite(profile)]              
    if profile.size < 4:
        return 0.0                                     
    step_signs = np.sign(np.diff(profile))             
    # Python note: np.diff gives the steps between neighbours, np.sign keeps only their direction
    step_signs = step_signs[step_signs != 0]             
    if step_signs.size < 2:
        return 0.0                                       
    number_of_changes = 0
    for i in range(1, step_signs.size):                  
        if step_signs[i] != step_signs[i - 1]:          
            number_of_changes = number_of_changes + 1
    return number_of_changes / (step_signs.size - 1)     
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def noisy_terms(terms, x, mask, number_of_boxes=NUMBER_OF_BOXES):
    """
    Worst oscillation of each term inside mask, with the same meter (osc) and the same
    40 boxes as the interior scan of dynamic_cut. A help to choose config.TERMS_EXCLUDE.

    Parameters
    ----------
    terms : dict
        {term name: array on x}.
    x : np.ndarray
        Fractional radius of the nodes.
    mask : np.ndarray of bool
        The nodes to look at (e.g. the working window).
    number_of_boxes : int, optional
        Number of boxes of equal width in x. Default NUMBER_OF_BOXES (40)..

    Returns
    -------
    rows : list of tuple
        (name, worst osc, x of the centre of that box), sorted from the noisiest to the cleanest.
    """
    x = np.asarray(x)
    if not np.any(mask):
        raise ValueError("noisy_terms: the mask has no node")
    box_edges = np.linspace(x[mask].min(), x[mask].max(), number_of_boxes + 1)     
    rows = []
    for name, profile in terms.items():
        profile = np.asarray(profile)
        worst_osc = 0.0
        x_of_worst_box = np.nan
        for box_number in range(number_of_boxes):
            in_box = mask & (x >= box_edges[box_number]) & (x < box_edges[box_number + 1])
            # (x < right edge: the very last node, x = box_edges[-1], falls in no box; one node of thousands,
            #  harmless for a meter of noise, and the same rule as the interior scan of dynamic_cut)
            if in_box.sum() < 6:                     
                continue
            box_osc = osc(profile[in_box])
            if box_osc > worst_osc:
                worst_osc = box_osc
                x_of_worst_box = 0.5 * (box_edges[box_number] + box_edges[box_number + 1])
        rows.append((name, worst_osc, x_of_worst_box))

    def osc_of_row(row):
        return row[1]

    rows.sort(key=osc_of_row, reverse=True)              

    return rows
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def dynamic_cut(x, variables, *, tag="", save_path=None,
                minimum_cut_nodes=2, x_low_standard=1e-4, x_high_standard=None,
                control_variables=('d2y4_dr2', 'drhop_dr_poisson', 'rhop_poisson',
                                   'drhop_dr_unno', 'rhop_unno', 'Gamma1p', 'dGamma10_dr'),
                osc_threshold=OSC_TERM_MAX, hf_threshold=HF_TERM_MAX,
                x_surface_zone=0.999, x_core_max=0.05, core_window_nodes=30, max_surface_nodes=50):
    """
    Explore EVERY 1D profile of the dict and apply, at each edge, the most prudent cut among three
    criteria (see the module docstring): (a) cleaning, (b) minimum, (c) standard window.
        i_low  = max(a_centre, b, c_centre)
        i_high = n - max(a_surface, b, c_surface)

    Parameters
    ----------
    x : np.ndarray
        Fractional radius of the nodes (increasing).
    variables : dict
        Profiles on x (usually the dict of grid_functions.solver_grid_variables).
    tag : str, optional
        Name written in the report.
    save_path : str or None, optional
        If given, the report is also written to this txt file.
    minimum_cut_nodes : int, optional
        Criterion (b): nodes always cut at each edge. Default 2: hygiene against the edge effects
        (one-sided derivatives of the PCHIP / solver splines at the first and last node, the 2 badly
        defined points at each end of the 5-point mean of hf, the BCs at the last node). It does NOT
        remove the central boundary layer of the l = 0 condition (see solver_bvp_functions To do):
        that layer scales with x0 (the first node), not with a number of nodes (~10 x0 for 0.3 %).
    x_low_standard, x_high_standard : float or None, optional
        Criterion (c): fixed window x >= x_low_standard (default 1e-4) and x <= x_high_standard
        (default None: no fixed cut at the surface).
    control_variables : tuple of str, optional
        Profiles that are watched but do NOT decide the cut (also their "_norm" versions).
    osc_threshold, hf_threshold : float, optional
        A piece is noisy if osc > osc_threshold or hf > hf_threshold. Defaults config.OSC_TERM_MAX (0.15,
                the same threshold as noisy_terms in run_model STEP 10) and config.HF_TERM_MAX (0.15).
    x_surface_zone : float, optional
        The surface scan looks at the nodes with x >= x_surface_zone. Default 0.999.
    x_core_max : float, optional
        Nodes beyond this x are never cut at the centre. Default 0.05.
    core_window_nodes : int, optional
        Size of the small window that moves outwards in the centre scan. Default 30.
    max_surface_nodes : int, optional
        At most this many nodes are cut at the surface by cleaning. Default 50.

    Returns
    -------
    (i_low, i_high, info)
        The kept nodes are i_low .. i_high - 1. info = dict(i_low, i_high, reason_low, reason_high,
        table, interior_features, report).
    """
    x = np.asarray(x)
    number_of_nodes = x.size
    first_surface_node = int(np.searchsorted(x, x_surface_zone))   
    core_cut_limit = int(np.searchsorted(x, x_core_max))           

    report_lines = []

    def emit(text=""):
        print(text)
        report_lines.append(text)

    # ---------- noise meters ----------
    def hf(profile):
        """
        High-frequency content: std of the residual (profile minus its 5-point running mean)
        divided by the std of the profile. ~0 smooth, ~0.89 pure noise.
        """
        profile = np.asarray(profile)
        if profile.size < 7:
            return 0.0
        running_mean = np.convolve(profile, np.ones(5) / 5, mode="same")   
        total_std = np.std(profile)
        if total_std == 0:
            total_std = 1e-300                       
        return float(np.std((profile - running_mean)[2:-2]) / total_std)

    def is_noisy(profile):
        return osc(profile) > osc_threshold or hf(profile) > hf_threshold

    def is_worth_exploring(value):
        """True for a 1D array of the length of x, with some finite value, and not constant (round-off included)."""
        array = np.asarray(value)
        if array.ndim != 1 or array.size != number_of_nodes:
            return False
        array = array[np.isfinite(array)]
        if array.size == 0:
            return False
        return np.ptp(array) > CONSTANT_RTOL * np.max(np.abs(array))

    # ---------- which profiles are explored, and which ones decide ----------
    explored = []
    for name, value in variables.items():
        if is_worth_exploring(value):
            explored.append(name)

    propagating = []                                 
    for name in explored:
        if name in control_variables:
            continue
        if name.removesuffix("_norm") in control_variables:
            continue
        propagating.append(name)

    # ---------- how many nodes each profile needs to cut ----------
    def nodes_needed(profile):
        profile = np.asarray(profile)
        i_high = number_of_nodes
        nodes_removed = 0
        while nodes_removed < max_surface_nodes and i_high > first_surface_node + 4:   
            if not is_noisy(profile[first_surface_node:i_high]):
                break
            i_high = i_high - 1
            nodes_removed = nodes_removed + 1
        i_low = 0
        while i_low < core_cut_limit:
            if not is_noisy(profile[i_low:min(i_low + core_window_nodes, number_of_nodes)]):
                break
            i_low = i_low + 1
        return i_low, number_of_nodes - i_high

    def interior_feature(profile):

        number_of_boxes = NUMBER_OF_BOXES                               
        box_edges = np.linspace(x.min(), x.max(), number_of_boxes + 1)
        worst_osc = 0.0
        x_of_worst_box = np.nan
        profile = np.asarray(profile)
        for box_number in range(number_of_boxes):
            in_box = (x >= box_edges[box_number]) & (x < box_edges[box_number + 1])
            if in_box.sum() < 6:
                continue
            box_osc = osc(profile[in_box])
            box_centre = 0.5 * (box_edges[box_number] + box_edges[box_number + 1])
            if box_osc > osc_threshold and box_osc > worst_osc and 0.05 < box_centre < 0.99:
                worst_osc = box_osc
                x_of_worst_box = box_centre
        return worst_osc, x_of_worst_box

    table = {}
    for name in explored:
        centre_nodes, surface_nodes = nodes_needed(variables[name])
        interior_osc, interior_x = interior_feature(variables[name])
        is_control = name not in propagating             
        table[name] = (centre_nodes, surface_nodes, interior_osc, interior_x, is_control)

    # ---------- the largest need among a group of profiles ----------
    def largest_need(names):
        centre_nodes, surface_nodes = 0, 0
        centre_culprit, surface_culprit = None, None
        for name in names:
            centre_needed, surface_needed = table[name][0], table[name][1]   
            if centre_needed > centre_nodes:
                centre_nodes, centre_culprit = centre_needed, name
            if surface_needed > surface_nodes:
                surface_nodes, surface_culprit = surface_needed, name
        return centre_nodes, surface_nodes, centre_culprit, surface_culprit

    cleaning_centre, cleaning_surface, cleaning_centre_culprit, cleaning_surface_culprit = largest_need(propagating)

    # ---- criterion (c) in nodes ----
    if x_low_standard is not None:
        standard_centre = int(np.searchsorted(x, x_low_standard))       
    else:
        standard_centre = 0
    if x_high_standard is not None:
        standard_surface = number_of_nodes - int(np.searchsorted(x, x_high_standard))   
    else:
        standard_surface = 0

    # ---- combine the three criteria at each edge and see which one wins ----
    # candidates: (nodes to cut, reason, active?). The largest active one wins
    centre_candidates = [
        (cleaning_centre, f"cleaning (needed by {cleaning_centre_culprit})", cleaning_centre > 0),
        (minimum_cut_nodes, f"minimum ({minimum_cut_nodes})", True),
        (standard_centre, f"standard window x>={x_low_standard}", x_low_standard is not None)]
    surface_candidates = [
        (cleaning_surface, f"cleaning (needed by {cleaning_surface_culprit})", cleaning_surface > 0),
        (minimum_cut_nodes, f"minimum ({minimum_cut_nodes})", True),
        (standard_surface, f"standard window x<={x_high_standard}", x_high_standard is not None)]

    i_low = None
    reason_low = None
    for nodes, reason, active in centre_candidates:
        if not active:
            continue
        if i_low is None or nodes > i_low:
            i_low = nodes
            reason_low = reason

    surface_nodes_cut = None
    reason_high = None
    for nodes, reason, active in surface_candidates:
        if not active:
            continue
        if surface_nodes_cut is None or nodes > surface_nodes_cut:
            surface_nodes_cut = nodes
            reason_high = reason
    i_high = number_of_nodes - surface_nodes_cut

    # ---------- report ----------
    emit(f"{'=' * 72}")
    if tag:
        emit(f"DYNAMIC CUT REPORT — {tag}")
    else:
        emit("DYNAMIC CUT REPORT ")
    emit(f"date: {datetime.now():%Y-%m-%d %H:%M}  |  n_nodes={number_of_nodes}  |  explored={len(explored)} profiles")
    emit(f"thresholds osc>{osc_threshold} hf>{hf_threshold} | x_surface_zone={x_surface_zone} | minimum={minimum_cut_nodes}"
         f" | x_low_standard={x_low_standard} | x_high_standard={x_high_standard}")
    emit(f"{'=' * 72}")

    rows = []
    for name in explored:
        centre_nodes, surface_nodes, interior_osc, interior_x, is_control = table[name]
        if centre_nodes or surface_nodes or interior_osc > 0:
            rows.append((name, centre_nodes, surface_nodes, interior_osc, interior_x, is_control))

    def row_priority(row):
        name, centre_nodes, surface_nodes, interior_osc, interior_x, is_control = row
        return centre_nodes + surface_nodes + 10 * interior_osc

    rows.sort(key=row_priority, reverse=True)            
    emit("Profiles that would need an edge cut or have an interior feature:")
    emit(f"  {'profile':<20}{'n_centre':>9}{'n_surface':>10}{'interior(osc@x)':>20}  role")
    if rows:
        for name, centre_nodes, surface_nodes, interior_osc, interior_x, is_control in rows:
            if interior_osc > 0:
                interior_text = f"{interior_osc:.2f}@{interior_x:.3f}"
            else:
                interior_text = "-"
            if is_control:
                role = "CONTROL"
            else:
                role = "PROPAGATES"
            emit(f"  {name:<20}{centre_nodes:>9}{surface_nodes:>10}{interior_text:>20}  {role}")
    else:
        emit("  (none)")

    emit("")
    emit("CUT APPLIED (largest of cleaning, minimum and standard window):")
    emit(f"  centre:  {i_low} node(s)   [won: {reason_low}]")
    emit(f"  surface: {surface_nodes_cut} node(s)   [won: {reason_high}]")
    emit(f"  => CUT: x in [{x[i_low]:.6f}, {x[i_high - 1]:.6f}]   (nodes {i_low}..{i_high - 1} of {number_of_nodes})")
    emit(f"  centre  -> cleaning:{cleaning_centre}  minimum:{minimum_cut_nodes}  standard:{standard_centre}")
    emit(f"  surface -> cleaning:{cleaning_surface}  minimum:{minimum_cut_nodes}  standard:{standard_surface}")

    interior_features = []
    for name in explored:
        centre_nodes, surface_nodes, interior_osc, interior_x, is_control = table[name]
        if interior_osc > 0:
            interior_features.append((name, interior_x, interior_osc))
    if interior_features:
        emit("")
        emit("INTERIOR FEATURES (not cut; audit / smooth):")

        def largest_osc_first(feature):
            """Sort key: the minus sign puts the largest osc first."""
            return -feature[2]

        for name, interior_x, interior_osc in sorted(interior_features, key=largest_osc_first):
            if table[name][4]:                           
                note = "(CONTROL, not used)"
            else:
                note = "(PROPAGATES <-- check)"
            emit(f"  {name:<20} osc={interior_osc:.2f} at x~{interior_x:.3f}  {note}")
    emit(f"{'=' * 72}")

    if save_path:
        with open(save_path, "w", encoding="utf-8") as report_file:
            report_file.write("\n".join(report_lines) + "\n")
        print(f"[report saved in: {save_path}]")

    return i_low, i_high, dict(i_low=i_low, i_high=i_high, reason_low=reason_low, reason_high=reason_high,
                               table=table, interior_features=interior_features, report="\n".join(report_lines))
# ---------------------------------------------------------------


# ---------------------------------------------------------------
def suggest_cut(variables, tag=""):
    x = variables["x"]
    with redirect_stdout(io.StringIO()):                     
        i_low, i_high, info = dynamic_cut(x, variables, tag=tag)
    # Python note: inside "with redirect_stdout(...)" every print goes to the StringIO instead of the screen
    return dict(name="suggested cut", passed=None, value=(float(x[i_low]), float(x[i_high - 1])),
                threshold=None, detail=info["report"], i_low=i_low, i_high=i_high)
# ---------------------------------------------------------------
