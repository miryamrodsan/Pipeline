"""
plot_functions.py

Purpose:
    ALL the figures of the project. Every function receives data already computed and saves
    the figure to a path (show=False by default). No physics is computed here.

Main functions:
  Helpers:
    shade_conv_zones        shades the convective zones (x_in, x_out) on an axis
    hatch_ionization_zones  hatches the ionization zones (dicts x_start, x_end) on an axis, in red
    set_robust_ylim         y range from the bulk of the points (lowest 1 % to max), note only if points are clipped
    add_r_axis              top axis in r (cm) over a bottom axis in x = r/R*
    _finish                 saves, shows if asked and closes (common to all figures)
    _window                 boolean mask of the window xlim (all True if None)
    _log10_or_nan           log10|y| with NaN at the zeros (gaps in the curve, no warnings)
    _label                  pretty label of a key if it exists in labels, else the key
    make_title              the two-line title of every figure (model | A | variant | grid mesh | mode, omega2 /
                            what | equation | x range); variant_title: the text of a variant
    legend_labels           legend texts, with " (2nd order)" only when a figure mixes both orders
    make_name               the file name of every figure: model_A<A>_variant_grid_mode_window_equation_what
    _nrows                  rows needed for n panels in ncols columns
    _edges                  cell edges from cell centres (non-uniform grid), for pcolormesh
                            (defined next to plot_dominance_strips, its only user)
    family_color            colour of term i of a family (term 1 = darkest shade)
  Model:
    plot_xy                        simple y = f(x) figure
    plot_model_profiles            each MODEL_VARS variable vs r, vs x, and the surface
    plot_ionization_vs_convection  Gamma1(x) with CZs shaded and ionization zones hatched
  Modes:
    plot_eigenfunctions     4 panels with y_k (or dy_k/dx) vs x
    plot_delta_y            4x2 panels: linear y_k (left) and its NL correction (right)
    plot_xi_r_nodes         y1(x) and xi_r(r) with the nodes marked
    plot_y1_all_modes       y1(x) of all modes together, nodes on the zero line
    plot_variables_grid     diagnostic panel: one subplot per array of the dict v
  Terms:
    plot_terms               one figure per term T_k(x); returns the saved paths
    plot_term_components     one figure per term with one subplot per factor
    plot_terms_log           log10|T| of all terms (solid = 1st order, dashed = 2nd)
    plot_all_nonlinear_terms 2nd-order terms of the three equations, one colormap per family
                             (term 1 = darkest shade, the last one LIGHTEST_SHADE; no markers)
    plot_terms_grid          one row per term: full profile (left) + zoom (right), symlog
    plot_two_panel           thesis format: full panel + zoom, legend outside
    plot_terms_3eq           EVERY term of the 3 equations (one row each), whole star + zoom, formulas in the legend
    plot_ratio_gamma1        local ratio of the 3 equations + Gamma1, CZs shaded, ionization zones hatched
    plot_ratio_all_modes     local ratio of every mode, one row per equation, whole star + zoom
    write_quicklook          one PDF with the texts (tests, zones, tables) and the key figures of a run
    plot_compare_residual    A, B and their relative residual (2 panels)
    rel_residual             |A - B| / max|B|, the single definition used by plot_compare_residual
                             and by the txt of run_model
  Between modes:
    plot_compare_modes      same variables across modes: one subplot per variable
    plot_compare_terms      log10|T_k| across modes: one subplot per term
  Dominance:
    plot_dominance_scatter  dominant term per node: categorical Y, size ~ log10|T|
    plot_dominance_strips   two strips (term / order) with pcolormesh on real cell edges
    plot_shares_bar         bars with the share (%) of each term, coloured by order
  Factors:
    plot_factor_log_contributions  contribution of each factor to log10|T| (dex) and their sum

  Others:
    plot_nl_ratio           NL/L ratio R(x) vs x (log scale), NL > L segments shaded
    plot_correlation        heatmap of a correlation matrix with annotated values

Conventions:
    x = r/R* on the bottom axis; zones = list of (x_in, x_out) CZs to shade; xlim = window
    (None = everything), applied by masking the data (matplotlib does not rescale Y with
    set_xlim alone); x_lines = vertical lines; zeros -> NaN in log scales (never an artificial
    floor: a NaN leaves a gap in the curve). The style constants live at the top (ORDER_COLORS,
    FAMILY_CMAPS, LIGHTEST_SHADE, line styles), except TERM_COLORS, which comes from config; in the
    figures with many curves each family has a colour AND a line style, so they also work in grayscale.
    Functions starting with "_" are internal helpers; run_model imports _log10_or_nan (if it is
    ever renamed, update run_model too). Titles: make_title, the same two lines in every figure.

Depends on:
    numpy, matplotlib (and its PdfPages), config (TERM_COLORS, EQ_COLORS, ORDER_1, ORDER_2, X_ZOOM, X_ENV).

Used by:
    run_model.py, compare_models.py, the fig_* scripts and the tests.

To do:
    - plot_factor_weights: delete it together with analysis_functions.factor_weights and the tests
      that use them (test_solver_plots, test_synthetic), all at once (decision 09-10-2026).
    - plot_term_components, plot_terms_grid, plot_compare_modes, plot_compare_terms and
      plot_factor_log_contributions are used only by test_solver_plots (09-10-2026): keep or delete
      with the tests.
    - TERM_COLORS (config) is not colour-blind safe: the per-term figures still use it.
    - The fig_* scripts still use their own colours: move them to config.EQ_COLORS.

History:
    2026-10-08  colour-blind palette: one colormap per family (FAMILY_CMAPS, the same colours as
                config.EQ_COLORS), term 1 = darkest (family_color, LIGHTEST_SHADE), no markers;
                shade_conv_zones in a very pale blue (alpha 0.2); FAST_CHECK figures compared.
    2026-10-09  review (no physics here: coherence and leftovers): header updated (rel_residual,
                shades, TERM_COLORS lives in config), History and To do added, the commented-out
                LINESTYLE_BY_FAMILY leftover removed, style constants grouped, separators and
                blank lines cleaned, zones default moved out of the loop in plot_dominance_strips.
    2026-10-12  names: the window masks m -> in_window (13 functions); plot_model_profiles: m -> model
                and mask -> near_surface (m meant two different things in this module). No change in the
                figures.
    2026-10-14  _finish: every figure saved 12 inches wide (narrower ones scaled up, same proportions)
                and at 300 dpi, so that all of them get the same font size in the thesis.
    2026-10-31  FIXES: (1) the old plot_y1_all_modes kept inside a triple-quoted string is removed: the
                backslash-x of xi is an invalid escape in a normal string and the WHOLE module failed to import;
                (2) plot_y1_all_modes is back, with one colour (MODE_COLORS) and one line style
                (MODE_LINESTYLES) per mode, colour-blind safe and readable in black and white; (3) _finish has
                dpi=300 as an argument (plot_two_panel called it with dpi=250 and failed; it saved at 100).
    2026-10-31  plot_two_panel: robust_ylim also for yscale="log" (percentile and margin in dex);
                top panel x range = the data (no empty margins).
    2026-11-02  plot_two_panel: note of robust_ylim reworded to "y axis clipped: deep dips not shown" (was "dips below the frame: zeros of the terms"; 
    the zeros go in the caption); docstring: the note text, and "Only for linear y axes" removed (robust_ylim works for yscale="log" since 31-10).
    2026-11-07  TITLES AND SAVING. _finish: the 12-inch rescaling of 14-10 removed (each figure keeps its own
                figsize, so the proportions look natural); every figure saved as PNG (DPI = 300) AND as PDF
                (vector, same name); no dpi argument any more (plot_two_panel still passed dpi=250: TypeError,
                fixed). New: make_title (two lines: model | A | variant | grid mesh | mode, omega2 / what |
                equation | x range), variant_title + VARIANT_TITLES, legend_labels (" (2nd order)" only when a
                figure mixes both orders; the labels of equations_functions no longer carry it). _xlim_tag
                removed (the range is in make_title). New optional title argument in plot_xy,
                plot_ionization_vs_convection, plot_eigenfunctions, plot_delta_y, plot_xi_r_nodes; title_info
                in plot_terms; model_label in plot_model_profiles: an empty title keeps the old one, so the
                tests and fig_* scripts still work. Accepted: in the narrow figures (plot_shares_bar 6 in,
                plot_terms 8 in) the first title line can stick out beyond the axes.
       2026-11-07  plot_eigenfunctions: the y axes say what y_k is (Unno 18.1-18.4, the same as build_bvp),
                   y labels aligned; make_title: x range with 4 decimals (was :g, 6 significant figures).
    2026-11-07  FILE NAMES: make_name (model_A<A>_variant_grid_mode_window_equation_what, only "_"); used by
                run_model for every figure and here by plot_model_profiles (name_model) and plot_terms
                (name_prefix). Without name_model / name_prefix both keep the old names (tests, fig_* scripts).
    2026-11-07  NEW FIGURES: plot_terms_3eq, plot_ratio_gamma1, plot_ratio_all_modes, and write_quicklook (one PDF
                per run). Two helpers so that nothing is written twice: set_robust_ylim (the robust y range that was
                inside plot_two_panel; now also used by the new figures; same range, checked; the grey note only
                appears if some point is really clipped) and hatch_ionization_zones (the hatching that was inside
                plot_ionization_vs_convection). Tested with toy data.

Last check: 07-11-2026
"""
import os                                                   # paths of the saved figures
import math                                                 # math.ceil for the panel grid
import numpy as np                                          # arrays
import matplotlib.pyplot as plt                             # the figures
from matplotlib.ticker import ScalarFormatter, MultipleLocator, SymmetricalLogLocator
from matplotlib.colors import to_rgba
from matplotlib.backends.backend_pdf import PdfPages   # several pages in one PDF (write_quicklook)
from config import TERM_COLORS, EQ_COLORS, ORDER_1, ORDER_2, X_ZOOM, X_ENV


# ----------------------------------------------------------------
# Style constants. TERM_COLORS (one colour per term) comes from config.
LINESTYLE_BY_ORDER  = {ORDER_1: "-", ORDER_2: "--"}
MARKER_BY_ORDER     = {ORDER_1: "o", ORDER_2: "D"}
ORDER_COLORS        = {ORDER_1: "#457B9D", ORDER_2: "#E63946"}
MODE_STYLES         = ["-", "--", ":", "-.", (0, (5, 1, 1, 1))]
LINESTYLE_BY_FAMILY = {"continuity": "-", "momentum": "--", "energy": "-."}   # keys = EQUATIONS in lowercase
# One colormap per family; the terms of a family are shades of it (term 1 = darkest, see family_color).
# The Gamma1' terms belong to the energy family. Colour-blind safe: checked 08-10-2026 with simulated
# deuteranopia, protanopia, tritanopia and black-and-white print. The same colours as config.EQ_COLORS.
FAMILY_CMAPS = {"continuity": plt.cm.Blues, "momentum": plt.cm.Oranges, "energy": plt.cm.Greys}
LIGHTEST_SHADE = 0.40                    # lightest shade used for the last term of a family (1.0 = darkest end of the colormap)

# The model variables drawn by plot_model_profiles: (key in model, axis label with cgs units, file name).
# Units: the loaders give everything in cgs (checked with test_scales.py, 08-11-2026).
MODEL_VARS = [
    ("rho0", r"$\rho_0$ (g cm$^{-3}$)", "density"), ("p0", r"$P_0$ (dyn cm$^{-2}$)", "p0"),
    ("Mr", r"$M_r$ (g)", "Mr"),
    ("Gamma10", r"$\Gamma_1$", "Gamma_10"), ("brunt2", r"$N^2$ (s$^{-2}$)", "brunt2"),
    ("phi0", r"$-G M_r / r$ (cm$^2$ s$^{-2}$)", "minus_GMr_over_r"),   # model["phi0"] = -G M_r / r: NOT the interior potential (only = Phi0 at r >= R); nothing uses it in a calculation (the equations use dphi0/dr = g0, exact)
    ("U", r"$U$", "U"), ("Vg", r"$V_g$", "Vg"),                         # dimensionless
    ("T0", r"$T_0$ (K)", "temperature"),
]


# ----------------------------------------------------------------
RATIO_LABEL = r"$\Sigma|T_{\rm 2nd}|\,/\,\Sigma|T_{\rm 1st}|$"   # y label of the local ratio in the new figures (as fig_local_ratio)
# ----------------------------------------------------------------


# One colour and one line style per radial mode (plot_y1_all_modes). Colours: viridis between 0.05 and 0.70.
# Chosen on 31-10-2026 against 6 other palettes (Okabe-Ito, Tol bright / vibrant / muted, viridis, cividis) with
# colorspacious (CAM02-UCS distance, CVD simulation of Machado et al. 2009): minimum distance between two modes
# 11-20 in normal vision and in the three colour blindnesses, AND lightness L* growing with the radial order
# (19, 33, 45, 57, 69), so the order of the modes survives a black-and-white print. The last colour stops at
# 0.70: the yellow end of viridis (L* > 85) is invisible on white (the 4H of the old figure).
MODE_COLORS = {"F": "#471365", "1H": "#3F4788", "2H": "#2C728E", "3H": "#1F998A", "4H": "#44BF70"}
MODE_LINESTYLES = {"F": "-", "1H": "--", "2H": "-.", "3H": (0, (1, 1)), "4H": (0, (5, 1, 1, 1, 1, 1))}
# Python note: (0, (5, 1, 1, 1)) is a custom dash pattern: (offset, (line, gap, line, gap...)) in points
# ----------------------------------------------------------------

DPI = 300                                    # one resolution for every PNG (the highest already used in this file)
# Title text of each variant of config.VARIANTS. "{}" is filled with the short names of the terms
# really excluded in that figure (see variant_title). Do not use braces in the LaTeX here: .format would read them.
VARIANT_TITLES = {"all":                    "all terms",
                  "excluded_terms":         "excluded terms ({})",
                  "all_Gamma1p":            r"all terms, with $\Gamma_1'$",
                  "excluded_terms_Gamma1p": r"excluded terms ({}), with $\Gamma_1'$"}


# ----------------------------------------------------------------
def variant_title(variant, excluded=()):
    """Title text of a variant. excluded: the terms really removed in THIS figure (e.g. ["TermEIXd"]),
    written without "Term" ("TermEIXd" -> "EIXd"); "none" if nothing was removed (Momentum).
    A text that is not a key of VARIANT_TITLES is returned as it is (e.g. "all terms vs excluded terms
    (CVd)" of FIG_NLratio, built by run_model)."""
    if variant not in VARIANT_TITLES:
        return variant
    short = ", ".join(term[4:] for term in excluded) or "none"      # "TermEIXd" -> "EIXd"
    return VARIANT_TITLES[variant].format(short)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def make_title(what, model=None, Am=None, variant=None, excluded=(), mode=None, omega2=None,
               eq=None, xlim=None, grid=None):
    """
    Two-line title, the same in every figure:
        line 1: model | A | variant | grid mesh | mode, omega2
        line 2: what | equation | x range
    Any piece left as None is skipped (e.g. the model profiles have no mode nor A).
    xlim: the range drawn; pass (x[0], x[-1]) for the full star so that the range is always shown.
    grid: "solver" or "model" (written "solver mesh", next to the variant): without it the figures
    of the two grids would have the same title.
    """
    line1 = []
    if model:
        line1.append(model)
    if Am is not None:
        line1.append(rf"$A$ = {Am:g}")
    if variant:
        line1.append(variant_title(variant, excluded))
    if grid:
        line1.append(f"{grid} mesh")
    if mode and omega2 is not None:
        line1.append(rf"{mode}, $\omega^2$ = {omega2:.4f}")           # 4 decimals: change it ONLY here
    elif mode:
        line1.append(mode)
    line2 = [what]
    if eq:
        line2.append(eq)
    if xlim:
        line2.append(rf"$x \in [{xlim[0]:.4f}, {xlim[1]:.4f}]$")
    return " | ".join(line1) + "\n" + " | ".join(line2)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def make_name(what, model=None, Am=None, variant=None, grid=None, mode=None, window=None, eq=None):
    """
    File name of a figure (WITHOUT extension: add ".png"), the same order in every figure:
        model _ A<A> _ variant _ grid _ mode _ window _ equation _ what
    Pieces left as None are skipped (e.g. the model profiles have no A nor mode). Only "_" as separator.
    window: "full", "zoom", "env" (X_WINDOWS), "fullzoom" (two panels: whole star + zoom), "surface";
    None for the figures of the analysis window XLIM (dominance, budgets, correlation).
    Example: make_name("PP_scatter", "CESAM_VI", 0.002, "all", "solver", "F", None, "Continuity")
             -> "CESAM_VI_A0.002_all_solver_F_Continuity_PP_scatter"
    """
    if Am is not None:
        Am = f"A{Am:g}"                                            # 0.002 -> "A0.002"
    pieces = []
    for piece in (model, Am, variant, grid, mode, window, eq, what):
        if piece:                                                  # None or "" -> skipped
            pieces.append(piece)
    return "_".join(pieces)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def legend_labels(keys, order, labels):
    """
    Legend text of each term: its label, plus " (2nd order)" ONLY if the figure mixes 1st- and
    2nd-order terms (if all are nonlinear, the tag says nothing). The labels themselves never carry
    the order (equations_functions, 07-11-2026). Returns {term: text}.
    """
    orders_drawn = set(order[key] for key in keys)                   # the orders present in this figure
    mixed = ORDER_1 in orders_drawn and ORDER_2 in orders_drawn
    texts = {}
    for key in keys:
        texts[key] = _label(labels, key)
        if mixed and order[key] == ORDER_2:
            texts[key] = texts[key] + " (2nd order)"
    return texts
    # Python note: set(...) keeps each value once, so orders_drawn is {"1st order"}, {"2nd order"} or both
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def _finish(fig, path, show):
    """Save as PNG (DPI) and as PDF (vector, same name), show if asked, and close. Common to all the figures."""
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    fig.savefig(os.path.splitext(path)[0] + ".pdf", bbox_inches="tight")   # "a/b.png" -> "a/b.pdf"
    if show:
        plt.show()
    plt.close(fig)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def shade_conv_zones(ax, zones, color="lightskyblue", alpha=0.2, label=None):
    """Shades the convective zones (x_in, x_out) on ax, in a very pale blue (alpha 0.2: with 0.5 the
    band was too close to the light blues of the Continuity family). If zones is None or [], does nothing."""
    if zones is None:
        zones = []
    for x_in, x_out in zones:
        if x_out > x_in:
            ax.axvspan(x_in, x_out, color=color, alpha=alpha, lw=0, zorder=0, label=label)
            label = None                              # only the first zone gets a legend label
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def hatch_ionization_zones(ax, zones_ion, label=None, species=False):
    """Hatches the ionization zones (dicts of equilibrium_functions.ionization_zones: x_start, x_end) on ax,
    red diagonal lines, no fill: the CZ shading stays visible below. zones_ion None or []: does nothing.
    species=True: the species of each zone ("He II", "H / He I"...) written vertically at its centre, near the
    top; one zone high and the next one lower, so that two close zones do not write on top of each other."""
    if zones_ion is None:
        zones_ion = []
    for zone_number, zone in enumerate(zones_ion):
        ax.axvspan(zone["x_start"], zone["x_end"], facecolor="none", edgecolor="tomato", hatch="///",
                   label=label)
        label = None                                  # only the first zone gets a legend label
        if species:
            ax.text((zone["x_start"] + zone["x_end"]) / 2, 0.97 - 0.25 * (zone_number % 2), zone["species"],
                    transform=ax.get_xaxis_transform(), rotation=90, ha="center", va="top", fontsize=8,
                    color="darkred", clip_on=True, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    # Python note: get_xaxis_transform() means x in DATA units (the zone centre) and y in AXES units (0 = bottom,
    #   1 = top), so the text sits near the top whatever the y range. zone_number % 2 is 0, 1, 0, 1...: high, low, high...
    #   clip_on=True: a zone outside the x range of the panel (zoom) does not write its name outside the axes
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def set_robust_ylim(ax, values, yscale="log"):
    """
    y range of ax from the bulk of the points: from the lowest 1 % of them (minus 0.5) to their maximum
    (plus 0.5); with yscale="log" the same in dex (percentile of log10 y). The narrow dips (a term that
    vanishes at the centre or changes sign, log10|T| down to ~ -60) would otherwise squash every curve into
    a thin band. The curves are not cut: the dips just leave the frame, and ONLY if some point is below the
    bottom a small grey note says "y axis clipped: deep dips not shown" (why they exist goes in the caption).
    """
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]                         # without the NaN (the zeros of the terms)
    if yscale == "log":
        logs = np.log10(values[values > 0])                      # a log axis: the percentile is taken in dex
        bottom, top = 10 ** (np.percentile(logs, 1) - 0.5), 10 ** (logs.max() + 0.5)
    else:
        bottom, top = np.percentile(values, 1) - 0.5, values.max() + 0.5
    ax.set_ylim(bottom, top)
    if np.any(values < bottom):                                  # some point really leaves the frame
        ax.text(0.99, 0.02, "y axis clipped: deep dips not shown", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color="0.4")
    # Python note: np.percentile(values, 1) is the value below which only 1 % of the points lie, so a few
    #   very deep points (the dips) cannot decide the range, as values.min() would
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def add_r_axis(ax, Rstar):
    """Top axis in r (cm) over a bottom axis in x = r/R*."""
    formatter = ScalarFormatter(useMathText=True)          # how the numbers of the top axis are written
    formatter.set_powerlimits((-2, 3))                     # outside 1e-2 .. 1e3, use powers of ten (e.g. x 10^11)
    top_axis = ax.secondary_xaxis("top", functions=(lambda x: x * Rstar, lambda r: r / Rstar))
    # Python note: secondary_xaxis adds a second x axis on top; "functions" gives the conversion
    #   x -> r (x * Rstar) and its inverse r -> x (r / Rstar), so both axes always point to the same place
    top_axis.set_xlabel(r"$r$ (cm)")
    top_axis.xaxis.set_major_formatter(formatter)          # numbers of the top axis written with the formatter above
# ----------------------------------------------------------------

# --------------------------------------------------------------

# ----------------------------------------------------------------
def _window(x, xlim):
    """Boolean mask: True where x is inside the window xlim (everywhere if xlim is None)."""
    if xlim:
        return (x >= xlim[0]) & (x <= xlim[1])
    else:
        return np.ones(len(x), dtype=bool)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def _log10_or_nan(y):
    """
    log10|y| with NaN where y = 0 (a NaN leaves a gap in the curve; no warnings).
    In a figure a zero must be a gap, so the zeros become NaN BEFORE the log (analysis_functions
    keeps -inf instead, with np.errstate, because there -inf means "a zero of the term").
    """
    y = np.abs(np.asarray(y, float))   # absolute value -> a new array, the original is not touched
    y[y == 0] = np.nan                 # the zeros become NaN before the log
    return np.log10(y)                 # log10(NaN) = NaN, no division warning
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def _label(labels, key):
    """Pretty label of `key` if it exists in `labels`; otherwise the key itself."""
    if labels and key in labels:
        return labels[key]
    return key
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def _nrows(n_items, ncols):
    """Rows needed to place n_items panels in ncols columns (division rounded up)."""
    return math.ceil(n_items / ncols)
# ----------------------------------------------------------------


# ----------------------------------------------------------------
def family_color(family, i, n):
    """
    Colour of the term number i (i = 0, 1, ..., n-1) of a family of n terms: the first term gets the
    darkest shade (1.0) and the last one the lightest (LIGHTEST_SHADE), evenly spaced.
    Used by plot_all_nonlinear_terms and by run_model (FIG_all_NL).
    """
    shade = 1.0 - (1.0 - LIGHTEST_SHADE) * i / max(1, n - 1)   # max(1, ...): a family of 1 term -> no division by 0
    return FAMILY_CMAPS[family](shade)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_xy(x, y, xlabel, ylabel, path, show=False, title=""):
    """Simple figure y = f(x)."""
    fig, ax = plt.subplots()
    ax.plot(x, y, label=ylabel)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", ls="--")
    ax.legend()
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_model_profiles(model, outdir, x_surface=0.9, show=False, model_label=None, name_model=None):
    """Each variable of MODEL_VARS vs r, vs x, and only the surface x > x_surface.
    model_label: name of the model in the titles (None: no title).
    name_model: name of the model in the file names (make_name); None: the old names (model_<variable>_x.png)."""
    x = model["x"]
    near_surface = x > x_surface                            # only the outer layers
    full = (x[0], x[-1])                                    # x range of the whole model
    surface = (x[near_surface][0], x[-1])                   # x range of the outer layers
    for key, label, name in MODEL_VARS:
        y = model[key]
        if model_label:
            title_full = make_title(label, model_label, xlim=full)
            title_surface = make_title(label, model_label, xlim=surface)
        else:
            title_full = ""
            title_surface = ""
        if name_model:
            name_r = make_name(f"Profile_{name}_vs_r", name_model, window="full") + ".png"
            name_x = make_name(f"Profile_{name}_vs_x", name_model, window="full") + ".png"
            name_surface = make_name(f"Profile_{name}_vs_x", name_model, window="surface") + ".png"
        else:                                                       # no name_model (tests): the old names
            name_r = f"model_{name}_r.png"
            name_x = f"model_{name}_x.png"
            name_surface = f"surface_{name}_x_gt_{x_surface:.2f}.png"
        plot_xy(model["rstar"], y, r"$r$ (cm)", label, os.path.join(outdir, name_r), show, title_full)
        plot_xy(x, y, r"$x = r/R_\star$", label, os.path.join(outdir, name_x), show, title_full)
        plot_xy(x[near_surface], y[near_surface], r"$x = r/R_\star$", label,
                os.path.join(outdir, name_surface), show, title_surface)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_ionization_vs_convection(x, Gamma1, zones_conv, zones_ion, path, show=False, title=""):
    """Gamma1(x) with the CZs shaded and the ionization zones hatched."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(x, Gamma1, color="k", lw=1.4, label=r"$\Gamma_1$")
    ax.axhline(5 / 3, color="gray", lw=0.8, ls=":", label=r"$5/3$")
    shade_conv_zones(ax, zones_conv, label="convective zone")
    hatch_ionization_zones(ax, zones_ion, label="ionization")
    ax.set_xlabel(r"$x = r/R_\star$")
    ax.set_ylabel(r"$\Gamma_1$")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_eigenfunctions(sol, omega2, l, path, deriv=False, show=False, title=""):
    """4 panels with y_k (or dy_k/dx if deriv=True) vs x. title: "" -> the old one (l, omega2)."""
    if deriv:
        values = sol.yp                                            # dy1/dx .. dy4/dx (solve_bvp gives them in .yp)
        panel_labels = [r"$dy_1/dx$", r"$dy_2/dx$", r"$dy_3/dx$", r"$dy_4/dx$"]
    else:
        values = sol.y                                             # y1 .. y4
        panel_labels = [r"$y_1 = \xi_r / r$",
                 r"$y_2 = \frac{1}{g r}\left(\frac{p'}{\rho} + \Phi'\right)$",
                 r"$y_3 = \frac{\Phi'}{g r}$",
                 r"$y_4 = \frac{1}{g}\frac{d\Phi'}{dr}$"]
    fig, axes = plt.subplots(4, 1, figsize=(6, 9), sharex=True)    # 4 panels, one under the other, the same x axis
    for k, ax in enumerate(axes):                                   # k = 0, 1, 2, 3: one panel per variable
        ax.plot(sol.x, values[k])
        ax.set_ylabel(panel_labels[k])
        ax.grid(True, ls="--", alpha=0.5)
    axes[-1].set_xlabel(r"$x = r/R_\star$")                         # x label only on the bottom panel
    fig.align_ylabels(axes)                                         # the 4 y labels in one vertical line (tick labels differ in width)
    if not title:                                                   # no title given (tests, fig_* scripts)
        title = rf"$l={l}$, $\omega^2={omega2:.6g}$"
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_delta_y(sol, delta_y, omega2, delta_omega2, path, zones=None, xlim=None, show=False, title=""):
    """4 rows x 2 columns: linear y_k (left) and its NL correction delta y_k (right), from Newton.
    title: "" -> the old one (omega2, delta omega2)."""
    x = sol.x
    in_window = _window(x, xlim)
    fig, axs = plt.subplots(4, 2, figsize=(11, 10), sharex=True)
    for k in range(4):
        ax_lin, ax_nl = axs[k, 0], axs[k, 1]
        # left column: linear solution, in black
        ax_lin.plot(x[in_window], sol.y[k][in_window], lw=1.2, color="k")
        ax_lin.set_ylabel(rf"$y_{k + 1}$")
        # right column: nonlinear correction, in red
        ax_nl.plot(x[in_window], delta_y[k][in_window], lw=1.2, color="tab:red")
        ax_nl.set_ylabel(rf"$\delta y_{k + 1}$")
        # decoration common to the two panels of the row
        for ax in (ax_lin, ax_nl):
            ax.axhline(0, color="gray", lw=0.6, ls=":")
            ax.grid(True, ls="--", alpha=0.4)
            shade_conv_zones(ax, zones)
    if xlim:                                                        # zoom / env window: the axis must follow it
        axs[0, 0].set_xlim(*xlim)                                   # sharex=True: the 8 panels take this range
        # cutting the data with in_window does NOT move the axis: matplotlib would choose the x range itself,
        #   and the shading of the convective core (x ~ 0.005-0.07) would stretch it down to 0
    for ax in axs[-1]:
        ax.set_xlabel(r"$x = r/R_\star$")
    if not title:                                                   # no title given (tests, fig_* scripts)
        title = (rf"$\omega^2={omega2:.6f}$,  $\delta\omega^2={delta_omega2:.3e}$"
                 rf"  ($\delta\omega^2/\omega^2={delta_omega2 / omega2:.2e}$)")
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------

def plot_xi_r_nodes(sol, omega2, Rstar, nodes_x, path, show=False, title=""):
    """y1(x) on the left and xi_r(r) on the right, with the nodes marked. title: "" -> the old one."""
    xi_r = Rstar * sol.x * sol.y[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    # left panel: y1 vs x, nodes in x
    ax1.plot(sol.x, sol.y[0])
    ax1.scatter(nodes_x, np.zeros_like(nodes_x), marker="d", facecolors="none",
                edgecolors="k", s=80, zorder=5)
    ax1.set_xlabel(r"$x = r/R_\star$")
    ax1.set_ylabel(r"$y_1$")
    # right panel: xi_r vs r (cm), nodes in r
    ax2.plot(sol.x * Rstar, xi_r)
    ax2.scatter(nodes_x * Rstar, np.zeros_like(nodes_x), marker="d", facecolors="none",
                edgecolors="k", s=80, zorder=5)
    ax2.set_xlabel(r"$r$ (cm)")
    ax2.set_ylabel(r"$\xi_r$ (cm)")
    for ax in (ax1, ax2):
        ax.axhline(0, color="gray", ls="--")
    if not title:                                                   # no title given (tests, fig_* scripts)
        title = rf"$\omega^2={omega2:.6g}$, {len(nodes_x)} nodes"
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_y1_all_modes(results, path, *, zones=None, xlim=None, title="", show=False):
    """
    y1(x) = xi_r / r of all the modes in one figure, with the nodes on the zero line and the convective
    zones shaded. It only DRAWS: it reads sol.x, sol.y[0] and the nodes of find_modes, nothing is recomputed.
    One colour (MODE_COLORS) and one line style (MODE_LINESTYLES) per mode: colour-blind safe and readable
    in black and white.

    Parameters
    ----------
    results : dict {mode: r}
        The modes of find_modes: r["sol"] (solve_bvp result), r["omega2"], r["nodes"].
    path : str
        Where the figure is saved (_finish).
    zones : list of (x_start, x_end), optional
        Convective zones to shade.
    xlim : (x_min, x_max), optional
        Window in x; only the nodes inside it are drawn.
    title : str, optional
        Title of the figure.
    show : bool, optional
        Show the figure on screen (_finish).
    """
    fallback_colors = plt.cm.viridis(np.linspace(0, 0.9, len(results)))   # only for a mode not in MODE_COLORS (above 4H)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (mode, r) in enumerate(results.items()):
        x, y1 = r["sol"].x, r["sol"].y[0]
        in_window = _window(x, xlim)
        color = MODE_COLORS.get(mode, fallback_colors[i])
        linestyle = MODE_LINESTYLES.get(mode, "-")
        ax.plot(x[in_window], y1[in_window], color=color, ls=linestyle, lw=1.5,
                label=rf"{mode}  ($\omega^2$={r['omega2']:.3f})")
        if xlim:
            lo, hi = xlim
        else:
            lo, hi = x[0], x[-1]
        nodes = r["nodes"][(r["nodes"] >= lo) & (r["nodes"] <= hi)]
        ax.scatter(nodes, np.zeros_like(nodes), marker="D", s=35, facecolors="white",
                   edgecolors=color, linewidths=1.4, zorder=5)
    ax.axhline(0, color="0.7", lw=0.6, zorder=0)
    shade_conv_zones(ax, zones)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(r"$x = r/R_\star$")
    ax.set_ylabel(r"$y_1 = \xi_r / r$")
    ax.set_title(title)
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    _finish(fig, path, show)

# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_variables_grid(v, x, path, *, zones=None, ncols=4, xlim=None, title="", show=False):
    """Diagnostic panel: one subplot per array of v (except x), zero line, CZs shaded."""
    x = np.asarray(x, float)
    keys = [k for k, a in v.items() if isinstance(a, np.ndarray) and k != "x"]
    nrows = _nrows(len(keys), ncols)
    in_window = _window(x, xlim)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.6 * nrows), sharex=True, squeeze=False)
    for ax, key in zip(axes.ravel(), keys):
        ax.plot(x[in_window], v[key][in_window], lw=1.0)
        ax.axhline(0, color="0.7", lw=0.5, zorder=0)
        shade_conv_zones(ax, zones)
        ax.set_ylabel(key, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, ls="--", alpha=0.4)
    for ax in axes.ravel()[len(keys):]:   # switch off the unused cells of the grid
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel(r"$x = r/R_\star$", fontsize=9)
    if xlim:
        axes[0, 0].set_xlim(*xlim)
    fig.suptitle(title, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_terms(terms, x, Rstar, omega2, outdir, *, zones=None, labels=None, xlim=None,
               x_lines=(), yscale=None, prefix="", title_info=None, name_prefix=None, show=False):
    """
    One figure per term T_k(x) in the window xlim, top axis in r, CZs shaded. Returns the paths.
    title_info: the pieces of make_title except `what` (dict: model, Am, variant, excluded, mode,
    omega2, eq, grid, xlim); `what` is the label of each term. None -> the old title (label, omega2).
    name_prefix: start of the file names (make_name with what="Term"); each file adds the short name of the
    term ("..._Continuity_Term_CVd.png"). None -> the old names (<prefix><term>_omega2_<omega2>.png).
    """
    x = np.asarray(x, float)
    in_window = _window(x, xlim)                                    # True at the nodes inside xlim
    saved_paths = []                                                # the files written, returned at the end
    for term_name, values in terms.items():                         # one figure per term
        values = np.asarray(values, float)
        if values.size != x.size:
            raise ValueError(f"'{term_name}': {values.size} points, the grid has {x.size}")

        drawn = in_window & np.isfinite(values)                     # inside the window and finite
        if yscale == "log":                                         # on a log scale only positive values can be drawn
            drawn = drawn & (values > 0)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x[drawn], values[drawn], color=TERM_COLORS.get(term_name))
        for x_line in x_lines:                                      # optional vertical lines (e.g. a cut)
            ax.axvline(x_line, color="red", ls="--", lw=1.5)
        if yscale:
            ax.set_yscale(yscale)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel(r"$x = r/R_\star$")
        ax.set_ylabel(_label(labels, term_name))
        ax.grid(True, which="both", ls="--", alpha=0.6)
        shade_conv_zones(ax, zones)
        add_r_axis(ax, Rstar)                                       # top axis in r (cm)
        if title_info:
            fig.suptitle(make_title(_label(labels, term_name), **title_info))
        else:                                                       # no title given (tests, fig_* scripts)
            fig.suptitle(rf"{_label(labels, term_name)}, $\omega^2={omega2:.4f}$")
        # Python note: **title_info passes each entry of the dict as a named argument (model=..., Am=...)
        fig.tight_layout()
        if name_prefix:                                             # the new names: <name_prefix>_CVd.png
            short_name = term_name[4:] if term_name.startswith("Term") else term_name   # "TermCVd" -> "CVd"
            path = os.path.join(outdir, f"{name_prefix}_{short_name}.png")
        else:                                                       # no name_prefix (tests): the old names
            path = os.path.join(outdir, f"{prefix}{term_name}_omega2_{omega2:.4f}.png")
        _finish(fig, path, show)
        saved_paths.append(path)
    return saved_paths
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_term_components(factors, x, Rstar, omega2, outdir, *, zones=None, labels=None, xlim=None,
                         x_lines=(), yscale=None, max_cols=3, prefix="", show=False):
    """One figure per term with one subplot per factor, in the window xlim. Returns the paths."""
    x = np.asarray(x, float)
    in_window = _window(x, xlim)
    saved = []
    for term, facs in factors.items():
        ncols = min(max_cols, len(facs))
        nrows = _nrows(len(facs), ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows), squeeze=False)
        for ax, (name, val) in zip(axes.ravel(), facs.items()):
            y = np.asarray(val, float)
            if y.ndim == 0:                    # constant factor (a number) -> array of the size of x
                y = np.full(x.shape, float(y))
            ok = in_window & np.isfinite(y)
            if yscale == "log":
                ok = ok & (y > 0)
            ax.plot(x[ok], y[ok])
            for xt in x_lines:
                ax.axvline(xt, color="red", ls="--", lw=1.5)
            if yscale:
                ax.set_yscale(yscale)
            if xlim:
                ax.set_xlim(*xlim)
            ax.set_xlabel(r"$x = r/R_\star$")
            ax.set_ylabel(_label(labels, name))
            ax.grid(True, which="both", ls="--", alpha=0.6)
            shade_conv_zones(ax, zones)
            add_r_axis(ax, Rstar)
        for ax in axes.ravel()[len(facs):]:
            fig.delaxes(ax)
        fig.suptitle(rf"Components of {term}, $\omega^2={omega2:.4f}$")
        fig.tight_layout()
        path = os.path.join(outdir, f"{prefix}{term}_components.png")
        _finish(fig, path, show)
        saved.append(path)
    return saved
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_terms_log(terms, order, x, omega2, path, *, zones=None, labels=None,
                   select="all", xlim=None, title="", show=False):
    """log10|T_k| of all the terms, solid = 1st order, dashed = 2nd. `select` filters by order.
    title: "" -> the old one ("All terms", omega2). The legend says "(2nd order)" only if both orders are drawn."""
    x = np.asarray(x, float)
    in_window = _window(x, xlim)
    keys = [key for key in terms if select == "all" or order[key] == select]   # the terms drawn
    texts = legend_labels(keys, order, labels)
    fig, ax = plt.subplots(figsize=(10, 6))
    for key in keys:
        ax.plot(x[in_window], _log10_or_nan(terms[key])[in_window], ls=LINESTYLE_BY_ORDER[order[key]],
                color=TERM_COLORS.get(key), label=texts[key])
    shade_conv_zones(ax, zones)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(r"$x = r/R_\star$")
    ax.set_ylabel(r"$\log_{10}|T_i|$")
    if not title:                                                   # no title given (tests, fig_* scripts)
        title = rf"All terms, $\omega^2={omega2:.4f}$"
    ax.set_title(title)
    ax.grid(True, which="both", ls="--", alpha=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_all_nonlinear_terms(families, x, omega2, path, *, zones=None, xlim=None,
                             am=None, title="", show=False):
    """
    2nd-order terms of the three equations, log10|T|. families: {family: (terms, order, labels)}.
    Each family has a colormap (term 1 = darkest, family_color) and a line style
    (LINESTYLE_BY_FAMILY), so it can also be told apart in grayscale.
    title: "" -> the old one ("Nonlinear terms", omega2, am). Only 2nd order: no "(2nd order)" in the legend.
    """
    x = np.asarray(x, float)
    in_window = _window(x, xlim)
    fig, ax = plt.subplots(figsize=(10, 6))
    for family, (terms, order, labels) in families.items():
        keys_nl = [k for k in terms if order[k] == ORDER_2]
        for i, key in enumerate(keys_nl):
            ax.plot(x[in_window], _log10_or_nan(terms[key])[in_window], ls=LINESTYLE_BY_FAMILY[family],
                    color=family_color(family, i, len(keys_nl)), label=_label(labels, key))
    shade_conv_zones(ax, zones)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(r"$x = r/R_\star$")
    ax.set_ylabel(r"$\log_{10}|T_i|$")
    if not title:                                                   # no title given (tests, fig_* scripts)
        am_tag = rf", $A_m$ = {am:g}" if am is not None else ""     # only shown if am is given
        title = rf"Nonlinear terms, $\omega^2={omega2:.3f}$" + am_tag
    ax.set_title(title)
    ax.grid(True, which="both", ls="--", alpha=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_nl_ratio(ratios, x, path, *, zones=None, regions=(), xlim=None, title="", show=False):
    """NL/L ratio R(x) vs x (log). ratios: {label: array}; regions: NL > L segments shaded in red."""
    x = np.asarray(x, float)
    in_window = _window(x, xlim)                                     # True at the nodes inside xlim
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, ratio in ratios.items():                              # one curve per equation (or per variant)
        ratio = np.asarray(ratio, float)
        ratio_positive = np.where(ratio > 0, ratio, np.nan)          # log scale: 0 and NaN become gaps in the curve
        ax.plot(x[in_window], ratio_positive[in_window], lw=1.8, label=label)
    ax.axhline(1, color="k", ls="--", lw=1, label="NL = L")          # the line where NL and L are equal
    for x_start, x_end in regions:                                   # the segments where NL > L, shaded in red
        ax.axvspan(x_start, x_end, color="tomato", alpha=0.25)
    shade_conv_zones(ax, zones)
    ax.set_yscale("log")
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(r"$x = r/R_\star$")
    #ax.set_ylabel(r"$\Sigma|T_{2nd}| / \Sigma|T_{1st}|$")
    ax.set_ylabel(RATIO_LABEL)
    ax.set_title(title)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_terms_3eq(families, x, path, *, zones=None, zoom=X_ENV, title="", show=False):
    """
    log10|T_i| of EVERY term of the three equations: one row per equation, whole star (left) and zoom
    (right). Solid = 1st order, dashed = 2nd order; colours of config.TERM_COLORS. The legend (right of
    each row) gives the FORMULA of each term (the labels of equations_functions), with " (2nd order)"
    because each row mixes both orders.

    Parameters
    ----------
    families : dict
        {"Continuity": (terms, order, labels), "Momentum": ..., "Energy": ...}: pack["terms"],
        pack["order"], pack["labels"] of run_one (dimensionless terms).
    x : np.ndarray
        x = r/R of the terms.
    path : str
        PNG path (_finish also writes the PDF).
    zones : list of tuple, optional
        Convective zones (x_in, x_out), shaded.
    zoom : tuple, optional
        x range of the right column. Default X_ENV (config).
    title : str
        Title of the figure (make_title).
    """
    x = np.asarray(x, float)
    fig, axes = plt.subplots(len(families), 2, figsize=(18, 4.5 * len(families)), squeeze=False)
    # Python note: squeeze=False keeps axes as a table (rows x 2) also with one equation
    for row, (equation, (terms, order, labels)) in zip(axes, families.items()):   # one row per equation
        texts = legend_labels(list(terms), order, labels)         # formula + " (2nd order)" (both orders here)
        log_terms = {}                                             # log10|T| of each term, computed once
        for key in terms:
            log_terms[key] = _log10_or_nan(terms[key])
        for ax, xlim in zip(row, (None, zoom)):                    # left: whole star; right: zoom
            in_window = _window(x, xlim)
            for key in terms:
                ax.plot(x[in_window], log_terms[key][in_window], color=TERM_COLORS.get(key),
                        ls=LINESTYLE_BY_ORDER[order[key]], lw=1.2,
                        label=texts[key] if ax is row[1] else None)   # the legend goes next to the zoom
            shade_conv_zones(ax, zones)
            if xlim:
                ax.set_xlim(*xlim)
            else:
                ax.set_xlim(x.min(), x.max())                      # whole star, without empty margins
            ax.grid(True, ls="--", alpha=0.35)
        set_robust_ylim(row[0], np.concatenate(list(log_terms.values())), yscale="linear")   # whole star: robust y range
        row[0].set_ylabel(rf"{equation}: $\log_{{10}}|T_i|$")
        # Python note: in an f-string, {{ and }} write a literal brace (the LaTeX braces of \log_{10})
        row[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel(r"$x = r/R_\star$")
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_ratio_gamma1(ratios, x, Gamma1, path, *, zones_conv=None, zones_ion=None, zoom=X_ENV, title="",
                      show=False):
    """
    Local ratio of the three equations (top) and Gamma1 (bottom), whole star (left) and zoom (right),
    with the convective zones shaded and the ionization zones hatched in the four panels: to see where the
    ratio grows against where the gas is partly ionized.

    Parameters
    ----------
    ratios : dict
        {"Continuity": R(x), "Momentum": ..., "Energy": ...}: pack["ratio"] of run_one.
    x : np.ndarray
        x = r/R of the ratios.
    Gamma1 : np.ndarray
        Gamma1 of the equilibrium on the same x (v["Gamma10"]).
    path : str
        PNG path (_finish also writes the PDF).
    zones_conv : list of tuple, optional
        Convective zones (x_in, x_out), shaded.
    zones_ion : list of dict, optional
        Ionization zones (ionization_zones: x_start, x_end), hatched.
    zoom : tuple, optional
        x range of the right column. Default X_ENV (config).
    title : str
        Title of the figure (make_title).
    """
    x = np.asarray(x, float)
    Gamma1 = np.asarray(Gamma1, float)
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex="col", gridspec_kw={"height_ratios": [1.3, 1]})
    for column, xlim in enumerate((None, zoom)):                   # 0: whole star; 1: zoom
        in_window = _window(x, xlim)
        ax_ratio = axes[0, column]
        ax_gamma1 = axes[1, column]
        for equation, ratio in ratios.items():
            ratio_positive = np.where(ratio > 0, ratio, np.nan)    # log axis: 0 and NaN become gaps
            ax_ratio.plot(x[in_window], ratio_positive[in_window], color=EQ_COLORS[equation],
                          ls=LINESTYLE_BY_FAMILY[equation.lower()], lw=1.4, label=equation)
        ax_ratio.axhline(1, color="k", ls="--", lw=1.1, label="NL = L")
        ax_ratio.set_yscale("log")
        ax_gamma1.plot(x[in_window], Gamma1[in_window], color="k", lw=1.4, label=r"$\Gamma_1$")
        ax_gamma1.axhline(5 / 3, color="gray", ls=":", lw=0.8, label="5/3")
        for ax in (ax_ratio, ax_gamma1):
            if column == 1:                                        # legend labels only once (right column)
                shade_conv_zones(ax, zones_conv, label="convective zone")
                hatch_ionization_zones(ax, zones_ion, label="ionization")
            else:
                shade_conv_zones(ax, zones_conv)
                hatch_ionization_zones(ax, zones_ion)
            ax.grid(True, ls="--", alpha=0.35)
        if xlim:
            ax_gamma1.set_xlim(*xlim)                              # sharex="col": the ratio panel follows
        else:
            ax_gamma1.set_xlim(x.min(), x.max())
        ax_gamma1.set_xlabel(r"$x = r/R_\star$")
    all_ratios = np.concatenate([np.asarray(ratio, float) for ratio in ratios.values()])
    set_robust_ylim(axes[0, 0], all_ratios, yscale="log")          # whole star: robust y range
    axes[0, 0].set_ylabel(RATIO_LABEL)
    axes[1, 0].set_ylabel(r"$\Gamma_1$")
    axes[0, 1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    axes[1, 1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_ratio_all_modes(ratios_by_mode, path, *, zones=None, zoom=X_ENV, title="", show=False):
    """
    Local ratio of every mode: one row per equation, whole star (left) and zoom (right); one colour and
    one line style per mode (MODE_COLORS, MODE_LINESTYLES), as figure (c) of fig_local_ratio.py. One y range
    for the whole figure, so the equations can be compared.

    Parameters
    ----------
    ratios_by_mode : dict
        {mode: (x, {"Continuity": R(x), "Momentum": ..., "Energy": ...})}: each mode with its own x
        (the solver grid of each mode is different).
    path : str
        PNG path (_finish also writes the PDF).
    zones : list of tuple, optional
        Convective zones (x_in, x_out), shaded.
    zoom : tuple, optional
        x range of the right column. Default X_ENV (config).
    title : str
        Title of the figure (make_title).
    """
    first_mode = list(ratios_by_mode)[0]
    equations = list(ratios_by_mode[first_mode][1])                # the equations, in the order of the packs
    fig, axes = plt.subplots(len(equations), 2, figsize=(16, 4 * len(equations)), sharey=True, squeeze=False)
    all_values = []                                                # every R of every mode and equation (y range)
    x_min = min(np.min(x) for x, _ in ratios_by_mode.values())     # whole-star x range: from every mode together
    x_max = max(np.max(x) for x, _ in ratios_by_mode.values())
    for row, equation in zip(axes, equations):
        for mode, (x, ratios) in ratios_by_mode.items():
            x = np.asarray(x, float)
            ratio_positive = np.where(ratios[equation] > 0, ratios[equation], np.nan)   # log axis: 0 and NaN -> gaps
            all_values.append(ratio_positive)
            for ax, xlim in zip(row, (None, zoom)):
                in_window = _window(x, xlim)
                ax.plot(x[in_window], ratio_positive[in_window], color=MODE_COLORS.get(mode),
                        ls=MODE_LINESTYLES.get(mode, "-"), lw=1.3, label=mode if ax is row[1] else None)
        for ax, xlim in zip(row, (None, zoom)):
            ax.axhline(1, color="k", ls="--", lw=1.1, label="NL = L" if ax is row[1] else None)
            shade_conv_zones(ax, zones)
            ax.set_yscale("log")
            if xlim:
                ax.set_xlim(*xlim)
            else:
                ax.set_xlim(x_min, x_max)                          # whole star, without empty margins
            ax.grid(True, ls="--", alpha=0.35)
        row[0].set_ylabel(f"{equation}\n{RATIO_LABEL}")
        row[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    set_robust_ylim(axes[0, 0], np.concatenate(all_values), yscale="log")   # sharey: one range for every panel
    for ax in axes[-1]:
        ax.set_xlabel(r"$x = r/R_\star$")
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
    # Python note: MODE_COLORS.get(mode) gives None for a mode that is not in the table (e.g. 5H): matplotlib
    #   then picks a colour itself, instead of stopping the figure
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def write_quicklook(path, text_pages, image_pages, lines_per_page=70):
    """
    One PDF to look at a whole run quickly: first the texts (tests, zones, tables), then the figures.

    Parameters
    ----------
    path : str
        Path of the PDF (e.g. <DIR_RESULT>/<model>_quicklook.pdf).
    text_pages : list of (str, str)
        (title, text). A long text continues on the next pages (lines_per_page lines each), in a
        fixed-width font so that the columns of the tables stay aligned.
    image_pages : list of (str, str)
        (title, path of a PNG already saved). A PNG that does not exist (PLOTS = False, a skipped step) is
        left out without an error.
    lines_per_page : int, optional
        Lines of text per page (A4 landscape, 6 pt). Default 70.
    """
    with PdfPages(path) as pdf:                                   # one PDF, one page per savefig
        for title, text in text_pages:
            lines = text.splitlines()
            for first_line in range(0, max(len(lines), 1), lines_per_page):
                fig = plt.figure(figsize=(11.69, 8.27))           # A4 landscape, inches
                fig.text(0.03, 0.97, title, fontsize=11, weight="bold", va="top", parse_math=False)
                fig.text(0.03, 0.93, "\n".join(lines[first_line:first_line + lines_per_page]), family="monospace",
                         fontsize=6, va="top", parse_math=False)
                pdf.savefig(fig)
                plt.close(fig)
        for title, png_path in image_pages:
            if not os.path.exists(png_path):                      # figure not made in this run: skipped
                continue
            fig, ax = plt.subplots(figsize=(11.69, 8.27))
            ax.imshow(plt.imread(png_path))                       # the saved PNG, as an image
            ax.axis("off")
            ax.set_title(title, fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)
    # Python note: parse_math=False writes the text as it is: a "$" in a table is not read as LaTeX.
    #   "with PdfPages(path) as pdf" closes the PDF file at the end of the block, also if something fails
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_terms_grid(terms, x, Rstar, path, *, zones=None, labels=None, zoom=X_ZOOM,
                    yscale="symlog", linthresh=1e-8, title="", show=False):
    """One row per term: full profile on the left, zoom on the right (symlog: sign + magnitude)."""
    x = np.asarray(x, float)
    n = len(terms)
    fig, axes = plt.subplots(n, 2, figsize=(14, 3 * n), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[2, 1.2]), squeeze=False)
    in_window = _window(x, zoom)
    for (key, val), (axL, axR) in zip(terms.items(), axes):   # each row of axes is (left, right)
        y = np.asarray(val, float)
        label = _label(labels, key)
        # left panel: full profile
        axL.plot(x, y, lw=1.4, color=TERM_COLORS.get(key))
        axL.set_title(label, fontsize=10)
        # right panel: only the zoom window
        axR.plot(x[in_window], y[in_window], lw=1.4, color=TERM_COLORS.get(key))
        axR.set_title(f"{label} — zoom [{zoom[0]:.2f}, {zoom[1]:.2f}]", fontsize=10)
        axR.set_xlim(*zoom)
        # decoration common to both panels
        for ax in (axL, axR):
            if yscale == "symlog":
                ax.set_yscale("symlog", linthresh=linthresh)   # symlog needs linthresh (linear below it)
            else:
                ax.set_yscale(yscale)
            ax.grid(True, alpha=0.25)
            shade_conv_zones(ax, zones)
            add_r_axis(ax, Rstar)
    for ax in axes[-1]:
        ax.set_xlabel(r"$x = r/R_\star$")
    fig.suptitle(title)
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_compare_modes(results, variables, Rstar, path, *, labels=None, zones=None, xlim=None,
                       x_lines=(), hlines=(), yscale=None, ncols=3, show=False):
    """
    Same variables across modes: one subplot per variable, one curve per mode.
    results: {mode: dict with "x" (its own grid) and the variables}. hlines: horizontal reference lines.
    """
    nrows = _nrows(len(variables), ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows), squeeze=False)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(results)))
    for ax, var in zip(axes.ravel(), variables):
        for i, (mode, res) in enumerate(results.items()):
            x = np.asarray(res["x"], float)
            y = np.asarray(res[var], float)
            in_window = _window(x, xlim)
            ax.plot(x[in_window], y[in_window], color=colors[i], ls=MODE_STYLES[i % len(MODE_STYLES)], label=mode)
        for xt in x_lines:
            ax.axvline(xt, color="k", ls="--", lw=0.9)
        for h in hlines:
            ax.axhline(h, color="r", ls="--", lw=1)
        if yscale:
            ax.set_yscale(yscale)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel(r"$x = r/R_\star$")
        ax.set_ylabel(_label(labels, var))
        ax.grid(True, which="both", ls="--", alpha=0.6)
        shade_conv_zones(ax, zones)
        add_r_axis(ax, Rstar)
        ax.legend(frameon=False)
    for ax in axes.ravel()[len(variables):]:
        ax.axis("off")
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_compare_terms(modes, path, *, Rstar=None, zones=None, xlim=None, title="", ncols=2, show=False):
    """log10|T_k| across modes: one subplot per term. modes: {mode: (terms, x, omega2)}."""
    first_terms = list(modes.values())[0][0]          # dict of terms of the first mode
    keys = [k for k in first_terms
            if all(k in terms for terms, _, _ in modes.values())]   # its order, only the terms common to all modes
    if not keys:
        raise ValueError("no terms common to all modes")
    nrows = _nrows(len(keys), ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False)
    for ax, key in zip(axes.ravel(), keys):
        for i, (mode, (terms, x, omega2)) in enumerate(modes.items()):
            x = np.asarray(x, float)
            in_window = _window(x, xlim)
            ax.plot(x[in_window], _log10_or_nan(terms[key])[in_window], ls=MODE_STYLES[i % len(MODE_STYLES)],
                    label=rf"{mode} ($\omega^2$={omega2:.4f})")
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel(r"$x = r/R_\star$")
        ax.set_ylabel(rf"$\log_{{10}}|{key}|$")
        ax.grid(True, which="both", ls="--", alpha=0.6)
        ax.legend(frameon=False)
        shade_conv_zones(ax, zones)
        if Rstar:
            add_r_axis(ax, Rstar)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_dominance_scatter(dominance, x, keys, order, path, *, zones=None, title="",
                           size_by_amp=True, s_min=26, s_max=140, show=False):
    """
    Dominant term per node: one row per term (categorical Y axis), colour by term, marker by order
    (circle = 1st, diamond = 2nd), and size growing with log10|T| of the winner.
    """
    x = np.asarray(x, float)
    winner = np.asarray(dominance["winner"], dtype=object)          # name of the winning term at each node (None if none)
    # Python note: an ARRAY (not a list), so that it can be indexed with a True/False mask below
    has_winner = np.array([winner_name is not None for winner_name in winner])   # True at the nodes with a real winner
    row_of_winner = np.array([keys.index(winner_name) if winner_name is not None else np.nan
                              for winner_name in winner], float)    # Y position: the row of the winning term (NaN if none)

    # --- size of each point: from s_min (smallest |T|) to s_max (largest |T|), in log10 ---
    if size_by_amp:
        log_amplitude = np.log10(np.where(dominance["amp"] > 0, dominance["amp"], np.nan))   # log10|T| of the winner
        log_range = max(np.nanmax(log_amplitude) - np.nanmin(log_amplitude), 1e-12)          # max - min (1e-12: never divide by 0)
        log_amplitude_0_to_1 = (log_amplitude - np.nanmin(log_amplitude)) / log_range        # 0 = smallest, 1 = largest
        sizes = s_min + (s_max - s_min) * np.nan_to_num(log_amplitude_0_to_1)               # NaN -> 0 -> size s_min
    else:
        sizes = np.full(x.size, s_min, float)                        # every point the same size

    fig, ax = plt.subplots(figsize=(12, 5.2))
    shade_conv_zones(ax, zones)
    for order_label, marker in MARKER_BY_ORDER.items():             # one scatter per order: circles (1st), diamonds (2nd)
        selected = has_winner & (dominance["order_winner"] == order_label)   # nodes won by a term of this order
        point_colours = [TERM_COLORS.get(winner_name, "0.6") for winner_name in winner[selected]]   # colour of each point's term
        ax.scatter(x[selected], row_of_winner[selected], s=sizes[selected], marker=marker, facecolors="none",
                   edgecolors=point_colours, linewidths=1.4, zorder=3)
    ax.set_yticks(range(len(keys)), keys)                            # one row per term, labelled with its name
    ax.set_ylim(len(keys) - 0.5, -0.5)                               # first term at the top
    ax.set_xlim(x.min(), x.max())
    ax.set_xlabel(r"$x = r/R_\star$")
    ax.grid(True, axis="x", ls="--", alpha=0.4)
    ax.set_title(title)

    # --- legend: one entry per term (its colour) + one per order (its marker) ---
    handles = []
    for term_name in keys:
        handles.append(plt.Line2D([], [], color=TERM_COLORS.get(term_name, "0.6"), marker="o", lw=0, label=term_name))
    for order_label, marker in MARKER_BY_ORDER.items():
        handles.append(plt.Line2D([], [], marker=marker, lw=0, markerfacecolor="none", markeredgecolor="k",
                                  label=order_label))
    # Python note: plt.Line2D([], [], ...) is an EMPTY line (no data): it is only used to draw an entry of the legend
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=6, frameon=False)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def _edges(x):
    """
    Cell edges from the cell centres x (non-uniform grid), bounded to [0, 1].
    Meant for grids with x <= 1 (run_model passes the working window). With a grid that goes
    beyond x = 1 (GYRE/MESA atmosphere) the last edge would fall below the last point.
    Example: x = [0.1, 0.2, 0.4] -> edges = [0.05, 0.15, 0.3, 0.5]
    """
    edges = np.empty(x.size + 1)                                  # n centres -> n + 1 edges
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])                          # interior edge = midpoint between two neighbouring centres
    edges[0] = max(x[0] - 0.5 * (x[1] - x[0]), 0.0)               # first edge: half a step before the first centre, not below 0
    edges[-1] = min(x[-1] + 0.5 * (x[-1] - x[-2]), 1.0)           # last edge: half a step after the last centre, not above 1
    return edges
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_dominance_strips(dominance, x, keys, path, *, zones=None, xlim=(0, 1), x_cut=None,
                          x_lines=(), title="", show=False):
    """
    Two strips: the dominant term at each node (top) and its order (bottom). Each node is a coloured
    cell between its real edges (_edges), so the width of a cell follows the spacing of the grid.
    """
    x = np.asarray(x, float)
    edges = _edges(x)                                                  # n + 1 cell edges for the n nodes
    # colour of each cell; .get returns "white" when the key is None (no winner) or does not exist
    term_colours = np.array([to_rgba(TERM_COLORS.get(winner_name, "white")) for winner_name in dominance["winner"]])
    order_colours = np.array([to_rgba(ORDER_COLORS.get(order_label, "white")) for order_label in dominance["order_winner"]])
    # Python note: to_rgba turns any colour ("#1f77b4", "white"...) into 4 numbers: red, green, blue, opacity
    if zones is None:                                                  # no zones -> nothing to draw (as in shade_conv_zones)
        zones = []
    fig, (ax_term, ax_order) = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
    for ax, cell_colours, strip_label in ((ax_term, term_colours, "term"), (ax_order, order_colours, "order")):
        ax.pcolormesh(edges, [0, 1], cell_colours.reshape(1, -1, 4), shading="flat")
        # Python note: pcolormesh paints one cell between each pair of edges; reshape(1, -1, 4) turns the
        #   list of colours into 1 row x n cells x 4 numbers (the shape pcolormesh needs)
        for x_start, x_end in zones:                                   # edges of each convective zone, dashed
            ax.axvline(x_start, color="k", ls="--", lw=0.5)
            ax.axvline(x_end, color="k", ls="--", lw=0.5)
        if x_cut is not None:
            ax.axvline(x_cut, color="tab:gray", ls=":", lw=2)
        for x_line in x_lines:
            ax.axvline(x_line, color="k", lw=2.5)
        ax.set_yticks([])                                              # a strip has no y axis
        ax.set_ylabel(strip_label)
        ax.set_xlim(*xlim)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))               # a labelled tick every 0.1 in x
        ax.xaxis.set_minor_locator(MultipleLocator(0.05))              # a small tick every 0.05
        ax.grid(True, which="major", axis="x", ls="--", alpha=0.6)
    ax_term.set_title(title)
    ax_order.set_xlabel(r"$x = r/R_\star$")

    # --- legend: one colour per term + one per order ---
    handles = []
    for term_name in keys:
        handles.append(plt.Line2D([], [], color=TERM_COLORS.get(term_name, "0.6"), lw=6, label=term_name))
    for order_label, colour in ORDER_COLORS.items():
        handles.append(plt.Line2D([], [], color=colour, lw=6, label=order_label))
    fig.legend(handles=handles, loc="lower center", ncols=6, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_shares_bar(shares, order, path, *, title="", ylabel="Share (%)", show=False):
    """Bars with the share (%) of each term, coloured by order. For dominance and for budgets."""
    keys = [k for k in shares if k != "_none"]     # every term except the placeholder "_none"
    pct = [100 * shares[k] for k in keys]          # from fraction to percentage
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(keys)), 4))
    bars = ax.bar(keys, pct, color=[ORDER_COLORS[order[k]] for k in keys])
    ax.bar_label(bars, fmt="%.1f%%", fontsize=9, padding=2)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, max(pct) * 1.1)
    ax.grid(True, axis="y", ls="--", alpha=0.5)
    ax.tick_params(axis="x", rotation=30)
    ax.legend(handles=[plt.Line2D([], [], color=c, lw=8, label=o) for o, c in ORDER_COLORS.items()],
              frameon=False, loc="upper right")
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_factor_log_contributions(contributions, x, path, *, zones=None, labels=None, title="", show=False):
    """
    Contribution of each factor to log10|T| of ONE term (output of
    analysis_functions.factor_log_contributions), one curve per factor, plus their sum
    (= log10|T|, thick black). Above 0 a factor pushes the term up, below 0 it pushes it down.
    """
    x = np.asarray(x, float)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    total = np.zeros_like(x)
    for name, c in contributions.items():
        c = np.asarray(c, float)
        ax.plot(x, np.where(np.isfinite(c), c, np.nan), lw=1.2, label=_label(labels, name))   # -inf (a zero) -> gap
        total = total + c                                                                     # the sum is log10|T|
    ax.plot(x, np.where(np.isfinite(total), total, np.nan), color="k", lw=2.2, label=r"sum $= \log_{10}|T_i|$")
    ax.axhline(0, color="0.6", lw=0.8, ls="--", zorder=0)             # above: pushes up; below: pushes down
    shade_conv_zones(ax, zones)
    ax.set_xlabel(r"$x = r/R_\star$")
    ax.set_ylabel(r"contribution to $\log_{10}|T_i|$ (dex)")
    ax.set_title(title)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_factor_weights(weights, x, path, *, zones=None, labels=None, title="", show=False):
    """
    Relative weight w_k(x) of each factor of a term, in [0, 1] (output of
    analysis_functions.factor_weights). ATTENTION: not a physical measure (the factors multiply,
    they do not add): use plot_factor_log_contributions. Kept only for test_solver_plots and
    test_synthetic: to delete together with analysis_functions.factor_weights and those tests (To do).
    """
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, w in weights.items():
        ax.plot(x, w, label=_label(labels, name))
    shade_conv_zones(ax, zones)
    ax.set_xlabel(r"$x = r/R_\star$")
    ax.set_ylabel("relative weight")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_correlation(corr, keys, path, *, title="", show=False):
    """Heatmap of a correlation matrix with the values written in each cell."""
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xticks(range(len(keys)), keys, rotation=90)
    ax.set_yticks(range(len(keys)), keys)
    for i in range(len(keys)):
        for j in range(len(keys)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr[i, j]) > 0.6 else "black")
    ax.set_title(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_two_panel(curves, x, path, *, zones=None, zoom=X_ENV, hline=None,
                   yscale="log", ylabel="", title="", robust_ylim=False, show=False):
    """
    Thesis format: full panel on top + zoom below, legend outside on the right.
    curves: list of (y, color, ls, label); y already in the scale to plot.
    robust_ylim: True -> the y range of the TOP panel comes from the bulk of the curves: from the lowest 1 %
        of all their points (minus 0.5) to their maximum (plus 0.5); with yscale="log" the same in dex
        (percentile of log10 y). The narrow dips of log10|T| (down to ~ -60), where a term vanishes at the
        centre or changes sign, would otherwise squash every curve into a thin band. The curves are not cut:
        those dips just leave the frame, and a small grey note in the panel says "y axis clipped: deep dips
        not shown" (why they exist goes in the caption of the figure).
    """
    x = np.asarray(x, float)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [1.3, 1]})
    for ax, xlim in ((ax1, None), (ax2, zoom)):
        in_window = _window(x, xlim)
        for c in curves:
            y, color, ls, label = c[:4]                          # first 4 elements: always present
            ax.plot(x[in_window], np.asarray(y, float)[in_window], color=color, ls=ls, lw=1.4,
                    label=label if ax is ax1 else None)
        if hline is not None:
            ax.axhline(hline, color="k", ls="--", lw=1.1)
        shade_conv_zones(ax, zones)
        if xlim:
            ax.set_xlim(*xlim)
        else:
            ax.set_xlim(x.min(), x.max())                        # whole star, without the empty margins of matplotlib
        ax.set_yscale(yscale)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls="--", alpha=0.35)
    if robust_ylim:                                              # only the top panel: the zoom has no central dips
        set_robust_ylim(ax1, np.concatenate([np.asarray(c[0], float) for c in curves]), yscale)   # every point of every curve
    ax1.set_title(title)
    ax1.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax2.set_xlabel(r"$x = r/R_\star$")
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def rel_residual(A, B, mask=None):
    """Relative residual |A - B| / max|B|, the max taken over mask (all points if None).
    Single definition used by plot_compare_residual and by the txt saved in run_model."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    if mask is None:
        mask = np.ones(B.size, bool)
    return np.abs(A - B) / np.max(np.abs(B[mask]))
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_compare_residual(A, B, x, path, *, labels=("A", "B"), colors=("k", "#E69F00"),
                          omega2=None, zones=None, xlim=None, x_model=None, linthresh=1e-4,
                          title="", show=False):
    """2 stacked panels: A and B overlaid (symlog, top) and the relative residual
    |A - B| / max|B| (log, bottom) at ALL points of x. If x_model is given, the points
    that are also model nodes (exact background -> residual = round-off) are drawn in
    blue and the solver-inserted ones in black; the legend gives how many of each.
    labels: names for A and B (LaTeX allowed)."""
    x, A, B = np.asarray(x, float), np.asarray(A, float), np.asarray(B, float)
    in_window = _window(x, xlim)
    resid = rel_residual(A, B, in_window)                                 # single definition, also used for the txt
    if x_model is not None:
        on_model = np.isin(x, x_model)              # True at the solver nodes that are also nodes of the model
    else:
        on_model = np.zeros(x.size, bool)           # no model grid given: no node is marked
    # Python note: np.isin(a, b) is True where a value of a also appears in b
    lab_A, lab_B = labels

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [1.2, 1]})

    # top: both routes overlaid (they must coincide)
    ax1.plot(x[in_window], A[in_window], color=colors[0], lw=2.5, label=lab_A)
    ax1.plot(x[in_window], B[in_window], color=colors[1], lw=1.2, ls="--", label=lab_B)
    ax1.set_yscale("symlog", linthresh=linthresh)                 # sign + magnitude; linear for |y| < linthresh
    ax1.yaxis.set_major_locator(SymmetricalLogLocator(base=100, linthresh=linthresh))   # a tick every 2 decades
    ax1.axhline(0, color="0.7", lw=0.6, zorder=0)                 # zero line: sign changes become visible
    ax1.set_ylabel(r"$\rho'$ (normalized)")
    ax1.legend(frameon=False, fontsize=9)

    # bottom: residual at ALL solver nodes, in two colours by kind of node (same quantity)
    for kind, color, text in ((in_window & ~on_model, "k", "Solver-inserted mesh points ({}): interpolated background"),
                              (in_window & on_model, "#0072B2", "Model mesh points ({}): exact background")):
        if not kind.any():
            continue
        label = text.format(kind.sum())
        drawn = kind & (resid > 0)                                # log scale: exact zeros cannot be drawn
        ax2.plot(x[drawn], resid[drawn], color=color, ls="none", marker=".", ms=1.5, alpha=0.6, label=label)
    ax2.legend(frameon=False, fontsize=8, markerscale=6, loc="upper right")
    ax2.set_yscale("log")
    ax2.set_ylabel(rf"$|${lab_A}$-${lab_B}$|$" + "\n" + rf"$/\,\max|${lab_B}$|$")   # two lines: fits the panel
    ax2.set_xlabel(r"$x = r/R_\star$")

    for ax in (ax1, ax2):
        ax.grid(True, which="major", ls="--", alpha=0.4)
        shade_conv_zones(ax, zones)
        if xlim:
            ax.set_xlim(*xlim)

    if not title:                                                 # no title given: A vs B (+ omega2 if given)
        title = f"{lab_A} vs {lab_B}"
        if omega2 is not None:
            title = title + rf", $\omega^2={omega2:.3f}$"
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------