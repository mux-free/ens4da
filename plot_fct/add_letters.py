import string
import numpy as np
import matplotlib.pyplot as plt

def add_panel_letters(
    ax,
    labels=None,
    x=0.02,
    y=0.98,
    fontsize=12,
    fontweight="bold",
    va="top",
    ha="left",
    **kwargs,
):
    """
    Add lowercase bold panel letters to one axis or multiple axes.

    Parameters
    ----------
    ax : matplotlib Axes, list/tuple/np.ndarray of Axes
        Single axis or collection of axes.
    labels : list[str], optional
        Custom labels. Default: ['a', 'b', 'c', ...].
    x, y : float
        Position in axis coordinates. (0, 0) is lower left, (1, 1) upper right.
    """

    axes = np.ravel(ax).tolist() if isinstance(ax, (list, tuple, np.ndarray)) else [ax]

    if labels is None:
        labels = list(string.ascii_lowercase[:len(axes)])

    for axi, lab in zip(axes, labels):
        axi.text(
            x,
            y,
            lab,
            transform=axi.transAxes,
            fontsize=fontsize,
            fontweight=fontweight,
            va=va,
            ha=ha,
            zorder=100,
            **kwargs,
        )