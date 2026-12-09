"""
plot_functions.py

Purpose:
    ALL the figures of the project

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
    plot_terms               one figure per term T_k(x), returns the saved paths
    plot_term_components     one figure per term with one subplot per factor
    plot_terms_log           log10|T| of all terms (solid = 1st order, dashed = 2nd)
    plot_all_nonlinear_terms 2nd-order terms of the three equations, one colormap per family
                             (term 1 = darkest shade, the last one LIGHTEST_SHADE; no markers)
    plot_terms_grid          one row per term: full profile (left) + zoom (right), symlog
    plot_two_panel           thesis format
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

Depends on:
    numpy, matplotlib (and its PdfPages), config (TERM_COLORS, EQ_COLORS, ORDER_1, ORDER_2, X_ZOOM, X_ENV).

Used by:
    run_model.py, compare_models.py, the fig_* scripts and the tests.

Last check: 08-12-2026

STATUS: STABLE
"""
import os                                                   
import math                                              
import numpy as np                                        
import matplotlib.pyplot as plt                          
from matplotlib.ticker import ScalarFormatter, MultipleLocator, SymmetricalLogLocator
from matplotlib.colors import to_rgba
from matplotlib.backends.backend_pdf import PdfPages  
from config import TERM_COLORS, EQ_COLORS, ORDER_1, ORDER_2, X_ZOOM, X_ENV


# ----------------------------------------------------------------
# Style constants. TERM_COLORS (one colour per term) comes from config.
LINESTYLE_BY_ORDER  = {ORDER_1: "-", ORDER_2: "--"}
MARKER_BY_ORDER     = {ORDER_1: "o", ORDER_2: "D"}
ORDER_COLORS        = {ORDER_1: "#457B9D", ORDER_2: "#E63946"}
MODE_STYLES         = ["-", "--", ":", "-.", (0, (5, 1, 1, 1))]
LINESTYLE_BY_FAMILY = {"continuity": "-", "momentum": "--", "energy": "-."}   
# One colormap per family
FAMILY_CMAPS = {"continuity": plt.cm.Blues, "momentum": plt.cm.Oranges, "energy": plt.cm.Greys}
LIGHTEST_SHADE = 0.40                 
MODEL_VARS = [
    ("rho0", r"$\rho_0$ (g cm$^{-3}$)", "density"), ("p0", r"$P_0$ (dyn cm$^{-2}$)", "p0"),
    ("Mr", r"$M_r$ (g)", "Mr"),
    ("Gamma10", r"$\Gamma_1$", "Gamma_10"), ("brunt2", r"$N^2$ (s$^{-2}$)", "brunt2"),
    ("phi0", r"$-G M_r / r$ (cm$^2$ s$^{-2}$)", "minus_GMr_over_r"),   
    ("U", r"$U$", "U"), ("Vg", r"$V_g$", "Vg"),                         
    ("T0", r"$T_0$ (K)", "temperature"),
]


# ----------------------------------------------------------------
RATIO_LABEL = r"$\Sigma|T_{\rm 2nd}|\,/\,\Sigma|T_{\rm 1st}|$"   # 
# ----------------------------------------------------------------


# One colour and one line style per radial mode 
MODE_COLORS = {"F": "#471365", "1H": "#3F4788", "2H": "#2C728E", "3H": "#1F998A", "4H": "#44BF70"}
MODE_LINESTYLES = {"F": "-", "1H": "--", "2H": "-.", "3H": (0, (1, 1)), "4H": (0, (5, 1, 1, 1, 1, 1))}
# ----------------------------------------------------------------

DPI = 300                                    
VARIANT_TITLES = {"all":                    "all terms",
                  "excluded_terms":         "excluded terms ({})",
                  "all_Gamma1p":            r"all terms, with $\Gamma_1'$",
                  "excluded_terms_Gamma1p": r"excluded terms ({}), with $\Gamma_1'$"}


# ----------------------------------------------------------------
def variant_title(variant, excluded=()):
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
    grid: "solver" or "model" 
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
        line1.append(rf"{mode}, $\omega^2$ = {omega2:.4f}")           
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
    File name of a figure 
    """
    if Am is not None:
        Am = f"A{Am:g}"                                            
    pieces = []
    for piece in (model, Am, variant, grid, mode, window, eq, what):
        if piece:                                                  
            pieces.append(piece)
    return "_".join(pieces)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def legend_labels(keys, order, labels):
    """
    Legend text of each term: its label, plus " (2nd order)" 
    """
    orders_drawn = set(order[key] for key in keys)                   
    mixed = ORDER_1 in orders_drawn and ORDER_2 in orders_drawn
    texts = {}
    for key in keys:
        texts[key] = _label(labels, key)
        if mixed and order[key] == ORDER_2:
            texts[key] = texts[key] + " (2nd order)"
    return texts
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def _finish(fig, path, show):
    """Save as PNG (DPI) and as PDF (vector, same name)."""
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    fig.savefig(os.path.splitext(path)[0] + ".pdf", bbox_inches="tight")   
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
    """Hatches the ionization zones"""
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
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def set_robust_ylim(ax, values, yscale="log"):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]                        
    if yscale == "log":
        logs = np.log10(values[values > 0])                      
        bottom, top = 10 ** (np.percentile(logs, 1) - 0.5), 10 ** (logs.max() + 0.5)
    else:
        bottom, top = np.percentile(values, 1) - 0.5, values.max() + 0.5
    ax.set_ylim(bottom, top)
    if np.any(values < bottom):                                  
        ax.text(0.99, 0.02, "y axis clipped: deep dips not shown", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color="0.4")
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def add_r_axis(ax, Rstar):
    """Top axis in r (cm) over a bottom axis in x = r/R*."""
    formatter = ScalarFormatter(useMathText=True)         
    formatter.set_powerlimits((-2, 3))                    
    top_axis = ax.secondary_xaxis("top", functions=(lambda x: x * Rstar, lambda r: r / Rstar))
    top_axis.set_xlabel(r"$r$ (cm)")
    top_axis.xaxis.set_major_formatter(formatter)         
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
    log10|y| with NaN where y = 0 (a
    """
    y = np.abs(np.asarray(y, float))   
    y[y == 0] = np.nan                
    return np.log10(y)                 
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def _label(labels, key):
    if labels and key in labels:
        return labels[key]
    return key
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def _nrows(n_items, ncols):
    return math.ceil(n_items / ncols)
# ----------------------------------------------------------------


# ----------------------------------------------------------------
def family_color(family, i, n):
    """
    Colour of the term number i (i = 0, 1, ..., n-1) of a family of n terms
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
    """Each variable of MODEL_VARS vs r, vs x, and only the surface x > x_surface."""
    x = model["x"]
    near_surface = x > x_surface                            
    full = (x[0], x[-1])                                    
    surface = (x[near_surface][0], x[-1])                   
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
    """4 panels with y_k (or dy_k/dx if deriv=True) vs x. title"""
    if deriv:
        values = sol.yp                                            
        panel_labels = [r"$dy_1/dx$", r"$dy_2/dx$", r"$dy_3/dx$", r"$dy_4/dx$"]
    else:
        values = sol.y                                            
        panel_labels = [r"$y_1 = \xi_r / r$",
                 r"$y_2 = \frac{1}{g r}\left(\frac{p'}{\rho} + \Phi'\right)$",
                 r"$y_3 = \frac{\Phi'}{g r}$",
                 r"$y_4 = \frac{1}{g}\frac{d\Phi'}{dr}$"]
    fig, axes = plt.subplots(4, 1, figsize=(6, 9), sharex=True)    
    for k, ax in enumerate(axes):                                   
        ax.plot(sol.x, values[k])
        ax.set_ylabel(panel_labels[k])
        ax.grid(True, ls="--", alpha=0.5)
    axes[-1].set_xlabel(r"$x = r/R_\star$")                         
    fig.align_ylabels(axes)                                        
    if not title:                                                   
        title = rf"$l={l}$, $\omega^2={omega2:.6g}$"
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_delta_y(sol, delta_y, omega2, delta_omega2, path, zones=None, xlim=None, show=False, title=""):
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
    if xlim:                                                        
        axs[0, 0].set_xlim(*xlim)                                   
    for ax in axs[-1]:
        ax.set_xlabel(r"$x = r/R_\star$")
    if not title:                                                   
        title = (rf"$\omega^2={omega2:.6f}$,  $\delta\omega^2={delta_omega2:.3e}$"
                 rf"  ($\delta\omega^2/\omega^2={delta_omega2 / omega2:.2e}$)")
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------

def plot_xi_r_nodes(sol, omega2, Rstar, nodes_x, path, show=False, title=""):
    """y1(x) on the left and xi_r(r) on the right, with the nodes marked."""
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
    if not title:                                                   
        title = rf"$\omega^2={omega2:.6g}$, {len(nodes_x)} nodes"
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_y1_all_modes(results, path, *, zones=None, xlim=None, title="", show=False):
    """
    y1(x) = xi_r / r of all the modes in one figure, with the nodes on the zero line and the convective
    zones shaded. 
    """
    fallback_colors = plt.cm.viridis(np.linspace(0, 0.9, len(results)))   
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
    for ax in axes.ravel()[len(keys):]:   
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
    One figure per term T_k(x) in the window xlim, top axis in r, CZs shaded.
    """
    x = np.asarray(x, float)
    in_window = _window(x, xlim)                                    
    saved_paths = []                                                
    for term_name, values in terms.items():                         
        values = np.asarray(values, float)
        if values.size != x.size:
            raise ValueError(f"'{term_name}': {values.size} points, the grid has {x.size}")

        drawn = in_window & np.isfinite(values)                     
        if yscale == "log":                                         
            drawn = drawn & (values > 0)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x[drawn], values[drawn], color=TERM_COLORS.get(term_name))
        for x_line in x_lines:                                      
            ax.axvline(x_line, color="red", ls="--", lw=1.5)
        if yscale:
            ax.set_yscale(yscale)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel(r"$x = r/R_\star$")
        ax.set_ylabel(_label(labels, term_name))
        ax.grid(True, which="both", ls="--", alpha=0.6)
        shade_conv_zones(ax, zones)
        add_r_axis(ax, Rstar)                                       
        if title_info:
            fig.suptitle(make_title(_label(labels, term_name), **title_info))
        else:                                                      
            fig.suptitle(rf"{_label(labels, term_name)}, $\omega^2={omega2:.4f}$")
        fig.tight_layout()
        if name_prefix:                                             
            short_name = term_name[4:] if term_name.startswith("Term") else term_name   
            path = os.path.join(outdir, f"{name_prefix}_{short_name}.png")
        else:                                                     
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
            if y.ndim == 0:                   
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
    """log10|T_k| of all the terms"""
    x = np.asarray(x, float)
    in_window = _window(x, xlim)
    keys = [key for key in terms if select == "all" or order[key] == select]   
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
    if not title:                                                   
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
    2nd-order terms of the three equations, log10|T|.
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
    if not title:                                                   
        am_tag = rf", $A_m$ = {am:g}" if am is not None else ""    
        title = rf"Nonlinear terms, $\omega^2={omega2:.3f}$" + am_tag
    ax.set_title(title)
    ax.grid(True, which="both", ls="--", alpha=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_nl_ratio(ratios, x, path, *, zones=None, regions=(), xlim=None, title="", show=False):
    """NL/L ratio R(x) vs x """
    x = np.asarray(x, float)
    in_window = _window(x, xlim)                                    
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, ratio in ratios.items():                              
        ratio = np.asarray(ratio, float)
        ratio_positive = np.where(ratio > 0, ratio, np.nan)         
        ax.plot(x[in_window], ratio_positive[in_window], lw=1.8, label=label)
    ax.axhline(1, color="k", ls="--", lw=1, label="NL = L")          
    for x_start, x_end in regions:                                   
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
    log10|T_i| of EVERY term of the three equations
    """
    x = np.asarray(x, float)
    fig, axes = plt.subplots(len(families), 2, figsize=(18, 4.5 * len(families)), squeeze=False)
    for row, (equation, (terms, order, labels)) in zip(axes, families.items()):   
        texts = legend_labels(list(terms), order, labels)         
        log_terms = {}                                             
        for key in terms:
            log_terms[key] = _log10_or_nan(terms[key])
        for ax, xlim in zip(row, (None, zoom)):                    
            in_window = _window(x, xlim)
            for key in terms:
                ax.plot(x[in_window], log_terms[key][in_window], color=TERM_COLORS.get(key),
                        ls=LINESTYLE_BY_ORDER[order[key]], lw=1.2,
                        label=texts[key] if ax is row[1] else None)   
            shade_conv_zones(ax, zones)
            if xlim:
                ax.set_xlim(*xlim)
            else:
                ax.set_xlim(x.min(), x.max())                      
            ax.grid(True, ls="--", alpha=0.35)
        set_robust_ylim(row[0], np.concatenate(list(log_terms.values())), yscale="linear")   
        row[0].set_ylabel(rf"{equation}: $\log_{{10}}|T_i|$")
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
    """
    x = np.asarray(x, float)
    Gamma1 = np.asarray(Gamma1, float)
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex="col", gridspec_kw={"height_ratios": [1.3, 1]})
    for column, xlim in enumerate((None, zoom)):                  
        in_window = _window(x, xlim)
        ax_ratio = axes[0, column]
        ax_gamma1 = axes[1, column]
        for equation, ratio in ratios.items():
            ratio_positive = np.where(ratio > 0, ratio, np.nan)    
            ax_ratio.plot(x[in_window], ratio_positive[in_window], color=EQ_COLORS[equation],
                          ls=LINESTYLE_BY_FAMILY[equation.lower()], lw=1.4, label=equation)
        ax_ratio.axhline(1, color="k", ls="--", lw=1.1, label="NL = L")
        ax_ratio.set_yscale("log")
        ax_gamma1.plot(x[in_window], Gamma1[in_window], color="k", lw=1.4, label=r"$\Gamma_1$")
        ax_gamma1.axhline(5 / 3, color="gray", ls=":", lw=0.8, label="5/3")
        for ax in (ax_ratio, ax_gamma1):
            if column == 1:                                        
                shade_conv_zones(ax, zones_conv, label="convective zone")
                hatch_ionization_zones(ax, zones_ion, label="ionization")
            else:
                shade_conv_zones(ax, zones_conv)
                hatch_ionization_zones(ax, zones_ion)
            ax.grid(True, ls="--", alpha=0.35)
        if xlim:
            ax_gamma1.set_xlim(*xlim)                              
        else:
            ax_gamma1.set_xlim(x.min(), x.max())
        ax_gamma1.set_xlabel(r"$x = r/R_\star$")
    all_ratios = np.concatenate([np.asarray(ratio, float) for ratio in ratios.values()])
    set_robust_ylim(axes[0, 0], all_ratios, yscale="log")         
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
    one line style per mode (MODE_COLORS, MODE_LINESTYLES), as figure (c) of fig_local_ratio.py.
    """
    first_mode = list(ratios_by_mode)[0]
    equations = list(ratios_by_mode[first_mode][1])               
    fig, axes = plt.subplots(len(equations), 2, figsize=(16, 4 * len(equations)), sharey=True, squeeze=False)
    all_values = []                                               
    x_min = min(np.min(x) for x, _ in ratios_by_mode.values())     
    x_max = max(np.max(x) for x, _ in ratios_by_mode.values())
    for row, equation in zip(axes, equations):
        for mode, (x, ratios) in ratios_by_mode.items():
            x = np.asarray(x, float)
            ratio_positive = np.where(ratios[equation] > 0, ratios[equation], np.nan)   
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
                ax.set_xlim(x_min, x_max)                          
            ax.grid(True, ls="--", alpha=0.35)
        row[0].set_ylabel(f"{equation}\n{RATIO_LABEL}")
        row[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    set_robust_ylim(axes[0, 0], np.concatenate(all_values), yscale="log")   
    for ax in axes[-1]:
        ax.set_xlabel(r"$x = r/R_\star$")
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)

# ----------------------------------------------------------------

# ----------------------------------------------------------------
def write_quicklook(path, text_pages, image_pages, lines_per_page=70):
    """
    One PDF to look at a whole run quickly
    """
    with PdfPages(path) as pdf:                                   
        for title, text in text_pages:
            lines = text.splitlines()
            for first_line in range(0, max(len(lines), 1), lines_per_page):
                fig = plt.figure(figsize=(11.69, 8.27))           
                fig.text(0.03, 0.97, title, fontsize=11, weight="bold", va="top", parse_math=False)
                fig.text(0.03, 0.93, "\n".join(lines[first_line:first_line + lines_per_page]), family="monospace",
                         fontsize=6, va="top", parse_math=False)
                pdf.savefig(fig)
                plt.close(fig)
        for title, png_path in image_pages:
            if not os.path.exists(png_path):                      
                continue
            fig, ax = plt.subplots(figsize=(11.69, 8.27))
            ax.imshow(plt.imread(png_path))                       
            ax.axis("off")
            ax.set_title(title, fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def plot_terms_grid(terms, x, Rstar, path, *, zones=None, labels=None, zoom=X_ZOOM,
                    yscale="symlog", linthresh=1e-8, title="", show=False):
    """One row per term: full profile on the left, zoom on the right ."""
    x = np.asarray(x, float)
    n = len(terms)
    fig, axes = plt.subplots(n, 2, figsize=(14, 3 * n), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[2, 1.2]), squeeze=False)
    in_window = _window(x, zoom)
    for (key, val), (axL, axR) in zip(terms.items(), axes):   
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
                ax.set_yscale("symlog", linthresh=linthresh)   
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
    Same variables across modes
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
            if all(k in terms for terms, _, _ in modes.values())]  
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
    winner = np.asarray(dominance["winner"], dtype=object)          
    has_winner = np.array([winner_name is not None for winner_name in winner])  
    row_of_winner = np.array([keys.index(winner_name) if winner_name is not None else np.nan
                              for winner_name in winner], float)   
    if size_by_amp:
        log_amplitude = np.log10(np.where(dominance["amp"] > 0, dominance["amp"], np.nan))   
        log_range = max(np.nanmax(log_amplitude) - np.nanmin(log_amplitude), 1e-12)         
        log_amplitude_0_to_1 = (log_amplitude - np.nanmin(log_amplitude)) / log_range        
        sizes = s_min + (s_max - s_min) * np.nan_to_num(log_amplitude_0_to_1)               
    else:
        sizes = np.full(x.size, s_min, float)                        

    fig, ax = plt.subplots(figsize=(12, 5.2))
    shade_conv_zones(ax, zones)
    for order_label, marker in MARKER_BY_ORDER.items():            
        selected = has_winner & (dominance["order_winner"] == order_label)   
        point_colours = [TERM_COLORS.get(winner_name, "0.6") for winner_name in winner[selected]]   
        ax.scatter(x[selected], row_of_winner[selected], s=sizes[selected], marker=marker, facecolors="none",
                   edgecolors=point_colours, linewidths=1.4, zorder=3)
    ax.set_yticks(range(len(keys)), keys)                            
    ax.set_ylim(len(keys) - 0.5, -0.5)                               
    ax.set_xlim(x.min(), x.max())
    ax.set_xlabel(r"$x = r/R_\star$")
    ax.grid(True, axis="x", ls="--", alpha=0.4)
    ax.set_title(title)
    handles = []
    for term_name in keys:
        handles.append(plt.Line2D([], [], color=TERM_COLORS.get(term_name, "0.6"), marker="o", lw=0, label=term_name))
    for order_label, marker in MARKER_BY_ORDER.items():
        handles.append(plt.Line2D([], [], marker=marker, lw=0, markerfacecolor="none", markeredgecolor="k",
                                  label=order_label))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=6, frameon=False)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------

# ----------------------------------------------------------------
def _edges(x):
    edges = np.empty(x.size + 1)                                 
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])                         
    edges[0] = max(x[0] - 0.5 * (x[1] - x[0]), 0.0)               
    edges[-1] = min(x[-1] + 0.5 * (x[-1] - x[-2]), 1.0)           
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
    edges = _edges(x)                                                  
    term_colours = np.array([to_rgba(TERM_COLORS.get(winner_name, "white")) for winner_name in dominance["winner"]])
    order_colours = np.array([to_rgba(ORDER_COLORS.get(order_label, "white")) for order_label in dominance["order_winner"]])
   
    if zones is None:                                                 
        zones = []
    fig, (ax_term, ax_order) = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
    for ax, cell_colours, strip_label in ((ax_term, term_colours, "term"), (ax_order, order_colours, "order")):
        ax.pcolormesh(edges, [0, 1], cell_colours.reshape(1, -1, 4), shading="flat")
        for x_start, x_end in zones:                                   
            ax.axvline(x_start, color="k", ls="--", lw=0.5)
            ax.axvline(x_end, color="k", ls="--", lw=0.5)
        if x_cut is not None:
            ax.axvline(x_cut, color="tab:gray", ls=":", lw=2)
        for x_line in x_lines:
            ax.axvline(x_line, color="k", lw=2.5)
        ax.set_yticks([])                                              
        ax.set_ylabel(strip_label)
        ax.set_xlim(*xlim)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))              
        ax.xaxis.set_minor_locator(MultipleLocator(0.05))             
        ax.grid(True, which="major", axis="x", ls="--", alpha=0.6)
    ax_term.set_title(title)
    ax_order.set_xlabel(r"$x = r/R_\star$")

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
    Contribution of each factor to log10|T| 
    """
    x = np.asarray(x, float)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    total = np.zeros_like(x)
    for name, c in contributions.items():
        c = np.asarray(c, float)
        ax.plot(x, np.where(np.isfinite(c), c, np.nan), lw=1.2, label=_label(labels, name))   
        total = total + c                                                                     
    ax.plot(x, np.where(np.isfinite(total), total, np.nan), color="k", lw=2.2, label=r"sum $= \log_{10}|T_i|$")
    ax.axhline(0, color="0.6", lw=0.8, ls="--", zorder=0)            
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
    analysis_functions.factor_weights). 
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
    x = np.asarray(x, float)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [1.3, 1]})
    for ax, xlim in ((ax1, None), (ax2, zoom)):
        in_window = _window(x, xlim)
        for c in curves:
            y, color, ls, label = c[:4]                          
            ax.plot(x[in_window], np.asarray(y, float)[in_window], color=color, ls=ls, lw=1.4,
                    label=label if ax is ax1 else None)
        if hline is not None:
            ax.axhline(hline, color="k", ls="--", lw=1.1)
        shade_conv_zones(ax, zones)
        if xlim:
            ax.set_xlim(*xlim)
        else:
            ax.set_xlim(x.min(), x.max())                       
        ax.set_yscale(yscale)
        ax.set_ylabel(ylabel)
        ax.grid(True, ls="--", alpha=0.35)
    if robust_ylim:                                              
        set_robust_ylim(ax1, np.concatenate([np.asarray(c[0], float) for c in curves]), yscale)   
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
    x, A, B = np.asarray(x, float), np.asarray(A, float), np.asarray(B, float)
    in_window = _window(x, xlim)
    resid = rel_residual(A, B, in_window)                                 
    if x_model is not None:
        on_model = np.isin(x, x_model)             
    else:
        on_model = np.zeros(x.size, bool)          
    lab_A, lab_B = labels

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [1.2, 1]})

    ax1.plot(x[in_window], A[in_window], color=colors[0], lw=2.5, label=lab_A)
    ax1.plot(x[in_window], B[in_window], color=colors[1], lw=1.2, ls="--", label=lab_B)
    ax1.set_yscale("symlog", linthresh=linthresh)                 
    ax1.yaxis.set_major_locator(SymmetricalLogLocator(base=100, linthresh=linthresh))   
    ax1.axhline(0, color="0.7", lw=0.6, zorder=0)                 
    ax1.set_ylabel(r"$\rho'$ (normalized)")
    ax1.legend(frameon=False, fontsize=9)

    for kind, color, text in ((in_window & ~on_model, "k", "Solver-inserted mesh points ({}): interpolated background"),
                              (in_window & on_model, "#0072B2", "Model mesh points ({}): exact background")):
        if not kind.any():
            continue
        label = text.format(kind.sum())
        drawn = kind & (resid > 0)                                
        ax2.plot(x[drawn], resid[drawn], color=color, ls="none", marker=".", ms=1.5, alpha=0.6, label=label)
    ax2.legend(frameon=False, fontsize=8, markerscale=6, loc="upper right")
    ax2.set_yscale("log")
    ax2.set_ylabel(rf"$|${lab_A}$-${lab_B}$|$" + "\n" + rf"$/\,\max|${lab_B}$|$")  
    ax2.set_xlabel(r"$x = r/R_\star$")

    for ax in (ax1, ax2):
        ax.grid(True, which="major", ls="--", alpha=0.4)
        shade_conv_zones(ax, zones)
        if xlim:
            ax.set_xlim(*xlim)

    if not title:                                                 
        title = f"{lab_A} vs {lab_B}"
        if omega2 is not None:
            title = title + rf", $\omega^2={omega2:.3f}$"
    fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, path, show)
# ----------------------------------------------------------------
