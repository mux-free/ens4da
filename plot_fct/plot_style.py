import shutil
import matplotlib as mpl


def get_style():
    """Return the shared Matplotlib style dictionary."""

    latex_available = shutil.which("latex") is not None

    style = {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,

        "axes.prop_cycle": mpl.cycler("color", [
            "#0072B2", "#D55E00", "#009E73",
            "#E69F00", "#CC79A7", "#56B4E9",
        ]),

        "lines.linewidth": 1.5,
        "axes.linewidth": 0.8,

        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,

        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,

        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,

        "lines.markersize": 4,
        "errorbar.capsize": 3,

        "axes.xmargin": 0.02,
        "axes.ymargin": 0.02,

        "legend.frameon": False,

        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    }

    if latex_available:
        style.update({
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath} \usepackage{amssymb}",
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
        })
    else:
        style.update({
            "text.usetex": False,
            "mathtext.fontset": "cm",
        })

    return style


def apply_style():
    """Apply the shared plotting style globally."""
    mpl.rcParams.update(get_style())


def style_context():
    """
    Temporarily apply the style inside a `with` block.

    Example:
        with style_context():
            ...
    """
    return mpl.rc_context(rc=get_style())