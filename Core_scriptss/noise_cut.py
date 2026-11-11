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
           Why 2/3: for three independent values a, b, c (continuous distribution), b is the largest
           or the smallest of the three in 4 of the 6 possible orderings, so it is a turning point
           with probability 4/6 = 2/3. This is the turning point test of randomness: for n independent
           values the number of turning points T has mean 2(n - 2)/3 and variance (16 n - 29)/90
           (Brockwell & Davis 2002, Sect. 1.6; Kendall 1976). Here only the FRACTION is used, as a
           meter of noise; the statistical test itself is not applied.
    hf   = high-frequency content: std(profile - its 5-point running mean) / std(profile).
           A smooth curve gives ~0. Pure noise of std sigma gives sqrt(0.8) ~ 0.89, because the residual
           e_i - (e_{i-2} + e_{i-1} + e_i + e_{i+1} + e_{i+2}) / 5 = (4/5) e_i - (1/5) (4 neighbours)
           has variance (16/25 + 4 x 1/25) sigma^2 = 0.8 sigma^2.
           The idea (remove the smooth signal with a local weighted sum: what is left is noise) is the
           one of the a posteriori noise estimators of Czesla, Molle & Schmitt 2018, which include the
           DER_SNR algorithm (Stoehr et al. 2008) as a special case. It is NOT the same estimator: they
           estimate the noise sigma itself, while hf is a RATIO (noise / total size of the profile), so
           it does not depend on the units of the profile.
    A piece is NOISY if osc > 0.15 or hf > 0.15. The 0.15 thresholds and the window sizes are
    practical choices (tested on the project models), NOT taken from a paper: see To do.
    These two meters decide the CUT; noise_level (robustness_functions) decides the SMOOTHING.
    They are two different estimators on purpose: do not mix them.
How the cut is decided (dynamic_cut), separately at each edge (centre and surface):
    (a) CLEANING    : the nodes that the noisiest "propagating" variable needs to remove;
    (b) MINIMUM     : a fixed hygiene cut (2 nodes by default);
    (c) STANDARD    : a fixed window in x (x >= 1e-4 by default), so that models are comparable.
    The LARGEST of the three wins (the most prudent). The report says which one won at each edge.
    "Propagating" variables = every 1D profile of the dict except the CONTROL ones: the extra copies of
    rho' and drho'/dr by the two paths, d2y4/dr2, and Gamma1p, dGamma10_dr (Gamma1' is only used in the
    *_Gamma1p variants, so its noise must not decide the window of all of them). Control profiles are
    only watched: they appear in the report, but they do not decide.

        centre                                                         surface
        |xxx|----------------------- working window -----------------------|xx|
         ^                                                                   ^
        i_low = nodes cut at the centre              n - i_high = nodes cut at the surface

Main functions:
    osc               the turning-point meter (module level: shared by the two scans)
    noisy_terms       the worst oscillation of each TERM, by boxes -> suggestion for TERMS_EXCLUDE
    dynamic_cut       the engine: cut + report (screen, and a txt file if save_path is given)
    suggest_cut       the wrapper used by run_model: standard test dict, silent
    
References:
    Brockwell, P. J. & Davis, R. A. 2002, Introduction to Time Series and Forecasting, 2nd ed., Springer,
        Sect. 1.6: tests of randomness, the turning point test (page to check in the edition at hand).
    Kendall, M. G. 1976, Time-Series, 2nd ed., Griffin (the turning point test).
    Czesla, S., Molle, T. & Schmitt, J. H. M. M. 2018, A&A 609, A39: a posteriori noise estimation in
        variable data sets.
    Stoehr, F., White, R., Smith, M., et al. 2008, ASP Conf. Ser. 394, 505: the DER_SNR algorithm.

Depends on:
    numpy, config (OSC_TERM_MAX) (and io, contextlib, datetime from the standard library).

Used by:
    run_model.py (suggest_cut, noisy_terms), test_synthetic.py (dynamic_cut, suggest_cut).

History:
    2026-10-06  renamed corte_worst.py -> noise_cut.py by the user.
    2026-10-06  core-module review: translated to English (comments, names, report); corte_dinamico_worst
                -> dynamic_cut, its arguments and the keys of the info dict renamed; the unused argument
                R_in removed; the meters explained (turning point test, Czesla et al. 2018); Python notes.
                BUG FIXED: x_low_standard=None crashed (the report formatted None with :g).
                Checked: the same cuts, tables and term rankings as the old version (only the text of
                the report changes, translated).
    2026-10-08  is_control written in the table (also the "_norm" copies of control profiles), and the
                interior features use table[name][4] (the same rule as the table).
    2026-10-09  review round 2: osc_threshold defaults to config.OSC_TERM_MAX (one 0.15, shared with
                noisy_terms in run_model); Gamma1p and dGamma10_dr are CONTROL (they no longer decide the
                window of the 4 variants); NUMBER_OF_BOXES = 40 shared by noisy_terms and the interior scan;
                minimum_cut_nodes documented. No change in the cut while X_CUT_LOW / X_CUT_SUP are fixed.

To do:
    - The thresholds (osc 0.15 = config.OSC_TERM_MAX, hf 0.15) and window sizes (core_window_nodes = 30,
      NUMBER_OF_BOXES = 40, 5-point mean...) are practical choices: justify them with a sensitivity test (vary
      them and show that delta omega2 and NL/L do not change).
    - The central boundary layer of the l = 0 condition reaches ~5-10 x0 (x0 = first node; CESAM I:
      x0 ~ 0.005 -> x ~ 0.025-0.05), inside the window X_CUT_LOW = 0.001. Neither the minimum (2 nodes)
      nor the standard window (1e-4) removes it: decide with the supervisor whether X_CUT_LOW should be
      set in units of x0 (e.g. 10 x0), or whether it is fixed in the solver (the l = 0 central condition).
    - Move the other parameters of dynamic_cut to config.py, if they are ever tuned per model.
    - Look for other estimators of noise.
    - Both meters can miss noise riding on a steep trend (near the surface the profiles fall by orders of
      magnitude): osc sees no change of direction and hf is normalized by a std dominated by the trend.
      A detrended meter (residual of a local linear fit, divided by the noise of that residual) would not.

Last check: 06-11-2026.

"""
import io                                    # io.StringIO: an in-memory "sheet" where the silenced prints go
import numpy as np                           # arrays and maths
from contextlib import redirect_stdout       # to silence the prints of dynamic_cut inside suggest_cut
from datetime import datetime                # date and time written in the report
from config import OSC_TERM_MAX, HF_TERM_MAX   # the two thresholds of a "noisy" piece, written once (see config.py)


NUMBER_OF_BOXES = 40   # the same NUMBER of boxes of equal width in x for noisy_terms and the interior scan
                       # (their edges differ: noisy_terms spans its mask, the interior scan the whole grid)
CONSTANT_RTOL = 1e-12  # a profile with max - min <= CONSTANT_RTOL * max|value| is constant (only round-off): not explored

# ---------------------------------------------------------------
def osc(profile):
    """
    Fraction of turning points of a piece of profile: 0 = monotonic pieces (smooth),
    ~2/3 = pure noise, 1 = perfect zigzag (every step changes direction).

    Example: [1, 2, 1, 2, 1] -> steps [+, -, +, -] -> the direction changes 3 times out of 3 -> 1.0
             [1, 2, 3, 2, 1] -> steps [+, +, -, -] -> it changes once out of 3              -> 0.33
    Module level (it was inside the cut function) so that noisy_terms uses the same meter.
    """
    profile = np.asarray(profile)
    profile = profile[np.isfinite(profile)]              # ignore nan and inf
    if profile.size < 4:
        return 0.0                                       # too few points to judge: "clean"
    step_signs = np.sign(np.diff(profile))               # +1 going up, -1 going down, 0 flat
    # Python note: np.diff gives the steps between neighbours, np.sign keeps only their direction
    step_signs = step_signs[step_signs != 0]             # exactly flat steps do not vote
    if step_signs.size < 2:
        return 0.0                                       # one step (or none): no change of direction possible
    number_of_changes = 0
    for i in range(1, step_signs.size):                  # compare each step with the previous one
        if step_signs[i] != step_signs[i - 1]:           # up -> down or down -> up: a turning point
            number_of_changes = number_of_changes + 1
    return number_of_changes / (step_signs.size - 1)     # fraction of the possible changes that happened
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
    box_edges = np.linspace(x[mask].min(), x[mask].max(), number_of_boxes + 1)     # number_of_boxes boxes -> number_of_boxes + 1 edges
    rows = []
    for name, profile in terms.items():
        profile = np.asarray(profile)
        worst_osc = 0.0
        x_of_worst_box = np.nan
        for box_number in range(number_of_boxes):
            in_box = mask & (x >= box_edges[box_number]) & (x < box_edges[box_number + 1])
            # (x < right edge: the very last node, x = box_edges[-1], falls in no box; one node of thousands,
            #  harmless for a meter of noise, and the same rule as the interior scan of dynamic_cut)
            if in_box.sum() < 6:                     # too few points to judge a zigzag
                continue
            box_osc = osc(profile[in_box])
            if box_osc > worst_osc:
                worst_osc = box_osc
                x_of_worst_box = 0.5 * (box_edges[box_number] + box_edges[box_number + 1])
        rows.append((name, worst_osc, x_of_worst_box))

    def osc_of_row(row):
        """Sort key: the worst osc of the row (its 2nd value)."""
        return row[1]

    rows.sort(key=osc_of_row, reverse=True)              # from the noisiest to the cleanest
    # Python note: list.sort(key=f, reverse=True) sorts the list IN PLACE by the value f(element), from the
    #   largest to the smallest. Rows with the same value keep their original order.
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
    The report (screen + txt if save_path) says WHICH criterion won at each edge.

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

    Python note: the * in the arguments means that everything after it must be passed BY NAME
      (tag=..., save_path=...): with so many arguments, nobody can mix up their order.
    """
    x = np.asarray(x)
    number_of_nodes = x.size
    first_surface_node = int(np.searchsorted(x, x_surface_zone))   # first node with x >= x_surface_zone
    core_cut_limit = int(np.searchsorted(x, x_core_max))           # never cut more centre nodes than this
    # Python note: np.searchsorted(x, value) gives the position where value would go in the sorted x,
    #   i.e. the index of the first node with x >= value

    report_lines = []

    def emit(text=""):
        """Print one line of the report and keep it for the txt file."""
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
        running_mean = np.convolve(profile, np.ones(5) / 5, mode="same")   # 5-point running mean
        # Python note: np.convolve with [0.2, 0.2, 0.2, 0.2, 0.2] averages each point with its 4 neighbours;
        #   mode="same" keeps the length, but the 2 points at each end are badly defined: hence [2:-2] below
        total_std = np.std(profile)
        if total_std == 0:
            total_std = 1e-300                       # constant profile: avoid dividing by 0
        return float(np.std((profile - running_mean)[2:-2]) / total_std)

    def is_noisy(profile):
        """True if the piece goes over any of the two noise thresholds."""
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
        # Python note: np.ptp ("peak to peak") = max - min; compared with the size of the values, so that
        #   5/3 +- 4e-16 (round-off) counts as constant: osc and hf are ratios and would call it pure noise

    # ---------- which profiles are explored, and which ones decide ----------
    explored = []
    for name, value in variables.items():
        if is_worth_exploring(value):
            explored.append(name)

    propagating = []                                 # the ones that decide the cut (not control)
    for name in explored:
        if name in control_variables:
            continue
        if name.removesuffix("_norm") in control_variables:
            continue
        # Python note: "rhop_unno_norm".removesuffix("_norm") -> "rhop_unno" (and nothing changes if
        #   the text does not end with "_norm"), so the dimensionless copies of control profiles are control too
        propagating.append(name)

    # ---------- how many nodes each profile needs to cut ----------
    def nodes_needed(profile):
        """
        Nodes to cut at each edge so that what is left stops being noisy.
        Surface: shrink the piece [first_surface_node, i_high) from the top, one node at a time,
                 up to max_surface_nodes.
        Centre : move i_low outwards while the small window of core_window_nodes nodes that starts
                 there is still noisy, up to core_cut_limit.
        Returns (nodes at the centre, nodes at the surface).
        """
        profile = np.asarray(profile)
        i_high = number_of_nodes
        nodes_removed = 0
        while nodes_removed < max_surface_nodes and i_high > first_surface_node + 4:   # the piece never drops below 4 nodes (osc needs 4)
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
        """
        Worst oscillation in 40 boxes of equal width in x, counting only the boxes whose centre is
        at 0.05 < x < 0.99: noise FAR from the edges, that an edge cut would not fix.
        (0.05 and 0.99 are fixed here: they do NOT follow x_core_max / x_surface_zone.)
        Returns (worst osc, x of the centre of its box); (0, nan) if no box is noisy.
        """
        number_of_boxes = NUMBER_OF_BOXES                               # the same boxes as noisy_terms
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
        is_control = name not in propagating             # control = watched but does not decide the cut (also the "_norm" copies)
        table[name] = (centre_nodes, surface_nodes, interior_osc, interior_x, is_control)

    # ---------- the largest need among a group of profiles ----------
    def largest_need(names):
        """
        Largest number of nodes needed (centre and surface) among the profiles of names, and which
        profile needs it at each edge (None if nobody needs anything; in a tie, the first one).
        """
        centre_nodes, surface_nodes = 0, 0
        centre_culprit, surface_culprit = None, None
        for name in names:
            centre_needed, surface_needed = table[name][0], table[name][1]   # (centre nodes, surface nodes) of this profile
            if centre_needed > centre_nodes:
                centre_nodes, centre_culprit = centre_needed, name
            if surface_needed > surface_nodes:
                surface_nodes, surface_culprit = surface_needed, name
        return centre_nodes, surface_nodes, centre_culprit, surface_culprit

    cleaning_centre, cleaning_surface, cleaning_centre_culprit, cleaning_surface_culprit = largest_need(propagating)

    # ---- criterion (c) in nodes ----
    if x_low_standard is not None:
        standard_centre = int(np.searchsorted(x, x_low_standard))       # nodes with x < x_low_standard
    else:
        standard_centre = 0
    if x_high_standard is not None:
        standard_surface = number_of_nodes - int(np.searchsorted(x, x_high_standard))   # nodes with x >= x_high_standard
    else:
        standard_surface = 0

    # ---- combine the three criteria at each edge and see which one wins ----
    # candidates: (nodes to cut, reason, active?). The largest ACTIVE one wins; in a tie the FIRST
    # of the list wins (cleaning > minimum > standard), because the comparison below is strict (>).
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
        """
        Sort key: nodes at both edges + 10 x interior osc (an interior feature weighs more:
        an edge cut cannot fix it).
        """
        name, centre_nodes, surface_nodes, interior_osc, interior_x, is_control = row
        return centre_nodes + surface_nodes + 10 * interior_osc

    rows.sort(key=row_priority, reverse=True)            # the profiles that need the most first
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
            if table[name][4]:                           # is_control: the same rule as the table (also the "_norm" copies)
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
    """
    Wrapper of dynamic_cut for the pipeline: it takes the dict of solver_grid_variables and returns
    the standard test dict, without printing anything (the report goes in "detail").

    Returns
    -------
    dict(name="suggested cut", passed=None, value=(x_low, x_high), threshold=None, detail=report,
         i_low=..., i_high=...)
    """
    x = variables["x"]
    with redirect_stdout(io.StringIO()):                      # the prints of dynamic_cut go to an invisible sheet
        i_low, i_high, info = dynamic_cut(x, variables, tag=tag)
    # Python note: inside "with redirect_stdout(...)" every print goes to the StringIO instead of the screen
    return dict(name="suggested cut", passed=None, value=(float(x[i_low]), float(x[i_high - 1])),
                threshold=None, detail=info["report"], i_low=i_low, i_high=i_high)
# ---------------------------------------------------------------


if __name__ == "__main__":
    # Smoke test: it does NOT run when the pipeline imports the module, only with `python noise_cut.py`.
    # Two synthetic cases that check which criterion wins at each edge.
    x = np.linspace(0, 1, 20000)
    profiles = {"drhop_dr": np.sin(5 * x) * np.exp(-x),
                "rhop": np.cos(3 * x),
                "dpp_dr": np.exp(-3 * x),
                "rhop_unno": np.cos(3 * x)}
    zigzag_profile = np.sin(4 * x).copy()
    zigzag_zone = (x > 0.13) & (x < 0.17)
    zigzag_profile[zigzag_zone] = zigzag_profile[zigzag_zone] + 0.5 * (-1) ** np.arange(zigzag_zone.sum())   # interior zigzag: a feature, not an edge
    profiles["d2y4_dr2"] = zigzag_profile

    # (here the minimum and the standard window both ask for 2 nodes at the centre: in a tie the minimum is reported)
    print("### CLEAN CASE (minimum / standard window 1e-4) ###")
    dynamic_cut(x, profiles, tag="CLEAN", x_low_standard=1e-4)

    print("\n### CASE with a noisy centre beyond 1e-4 (cleaning should win) ###")
    noisy_profiles = dict(profiles)
    noisy_centre_profile = np.cos(2 * x).copy()
    centre_zone = x < 0.01
    noisy_centre_profile[centre_zone] = noisy_centre_profile[centre_zone] + 0.6 * (-1) ** np.arange(centre_zone.sum())   # zigzag at the centre: needs a cut
    noisy_profiles["dxir_dr"] = noisy_centre_profile
    dynamic_cut(x, noisy_profiles, tag="NOISY", x_low_standard=1e-4)
