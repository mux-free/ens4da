import numpy as np
import matplotlib.pyplot as plt


class TaylorDiagram(object):
    """
    Taylor diagram.
    Plot model standard deviation and correlation to reference (data)
    sample in a single-quadrant polar plot, with r=stddev and
    theta=arccos(correlation).
    """

    def __init__(self, refstd,
                 fig=None, rect=111, label='_', srange=(0, 1.5), extend=False):
        """
        Set up Taylor diagram axes, i.e. single quadrant polar
        plot, using `mpl_toolkits.axisartist.floating_axes`.
        Parameters:
        * refstd: reference standard deviation to be compared to
        * fig: input Figure or None
        * rect: subplot definition
        * label: reference label
        * srange: stddev axis extension, in units of *refstd*
        * extend: extend diagram to negative correlations
        """

        from matplotlib.projections import PolarAxes
        import mpl_toolkits.axisartist.floating_axes as FA
        import mpl_toolkits.axisartist.grid_finder as GF

        self.refstd = refstd            # Reference standard deviation

        tr = PolarAxes.PolarTransform()

        # Correlation labels
        rlocs = np.array([0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1])
        if extend:
            # Diagram extended to negative correlations
            self.tmax = np.pi
            rlocs = np.concatenate((-rlocs[:0:-1], rlocs))
        else:
            # Diagram limited to positive correlations
            self.tmax = np.pi/2
        tlocs = np.arccos(rlocs)        # Conversion to polar angles
        gl1 = GF.FixedLocator(tlocs)    # Positions
        tf1 = GF.DictFormatter(dict(zip(tlocs, map(str, rlocs))))

        # Standard deviation axis extent (in units of reference stddev)
        self.smin = srange[0] * self.refstd
        self.smax = srange[1] * self.refstd

        ghelper = FA.GridHelperCurveLinear(
            tr,
            extremes=(0, self.tmax, self.smin, self.smax),
            grid_locator1=gl1, tick_formatter1=tf1)

        if fig is None:
            fig = plt.figure()

        ax = FA.FloatingSubplot(fig, rect, grid_helper=ghelper)
        fig.add_subplot(ax)

        # Adjust axes
        ax.axis["top"].set_axis_direction("bottom")   # "Angle axis"
        ax.axis["top"].toggle(ticklabels=True, label=True)
        ax.axis["top"].major_ticklabels.set_axis_direction("top")
        ax.axis["top"].label.set_axis_direction("top")
        ax.axis["top"].label.set_text("Correlation")

        ax.axis["left"].set_axis_direction("bottom")  # "X axis"
        ax.axis["left"].label.set_text("Standard deviation")

        ax.axis["right"].set_axis_direction("top")    # "Y-axis"
        ax.axis["right"].toggle(ticklabels=True)
        ax.axis["right"].major_ticklabels.set_axis_direction(
            "bottom" if extend else "left")

        if self.smin:
            ax.axis["bottom"].toggle(ticklabels=False, label=False)
        else:
            ax.axis["bottom"].set_visible(False)          # Unused

        self._ax = ax                   # Graphical axes
        self.ax = ax.get_aux_axes(tr)   # Polar coordinates

        # Add reference point and stddev contour
        l, = self.ax.plot([0], self.refstd, 'k*',
                          ls='', ms=10, label=label)
        t = np.linspace(0, self.tmax)
        r = np.zeros_like(t) + self.refstd
        self.ax.plot(t, r, 'k--', label='_')

        # Collect sample points for latter use (e.g. legend)
        self.samplePoints = [l]

    def add_sample(self, stddev, corrcoef, *args, **kwargs):
        """
        Add sample (*stddev*, *corrcoeff*) to the Taylor
        diagram. *args* and *kwargs* are directly propagated to the
        `Figure.plot` command.
        """

        l, = self.ax.plot(np.arccos(corrcoef), stddev,
                          *args, **kwargs)  # (theta, radius)
        self.samplePoints.append(l)

        return l

    def add_grid(self, *args, **kwargs):
        """Add a grid."""

        self._ax.grid(*args, **kwargs)

    def add_contours(self, levels=5, **kwargs):
        """
        Add constant centered RMS difference contours, defined by *levels*.
        """

        rs, ts = np.meshgrid(np.linspace(self.smin, self.smax),
                             np.linspace(0, self.tmax))
        # Compute centered RMS difference
        rms = np.sqrt(self.refstd**2 + rs**2 - 2*self.refstd*rs*np.cos(ts))

        contours = self.ax.contour(ts, rs, rms, levels, **kwargs)

        return contours


def test1():
    """Display a Taylor diagram in a separate axis."""

    # Reference dataset
    x = np.linspace(0, 4*np.pi, 100)
    data = np.sin(x)
    refstd = data.std(ddof=1)           # Reference standard deviation

    # Generate models
    m1 = data + 0.2*np.random.randn(len(x))     # Model 1
    m2 = 0.8*data + .1*np.random.randn(len(x))  # Model 2
    m3 = np.sin(x-np.pi/10)                     # Model 3

    # Compute stddev and correlation coefficient of models
    samples = np.array([ [m.std(ddof=1), np.corrcoef(data, m)[0, 1]]
                         for m in (m1, m2, m3)])

    fig = plt.figure(figsize=(10, 4))

    ax1 = fig.add_subplot(1, 2, 1, xlabel='X', ylabel='Y')
    # Taylor diagram
    dia = TaylorDiagram(refstd, fig=fig, rect=122, label="Reference",
                        srange=(0.5, 1.5))

    colors = plt.matplotlib.cm.jet(np.linspace(0, 1, len(samples)))

    ax1.plot(x, data, 'ko', label='Data')
    for i, m in enumerate([m1, m2, m3]):
        ax1.plot(x, m, c=colors[i], label='Model %d' % (i+1))
    ax1.legend(numpoints=1, prop=dict(size='small'), loc='best')

    # Add the models to Taylor diagram
    for i, (stddev, corrcoef) in enumerate(samples):
        dia.add_sample(stddev, corrcoef,
                       marker='$%d$' % (i+1), ms=10, ls='',
                       mfc=colors[i], mec=colors[i],
                       label="Model %d" % (i+1))

    # Add grid
    dia.add_grid()

    # Add RMS contours, and label them
    contours = dia.add_contours(colors='0.5')
    plt.clabel(contours, inline=1, fontsize=10, fmt='%.2f')

    # Add a figure legend
    fig.legend(dia.samplePoints,
               [ p.get_label() for p in dia.samplePoints ],
               numpoints=1, prop=dict(size='small'), loc='upper right')

    return dia


def test2():
    """
    Climatology-oriented example (after iteration w/ Michael A. Rawlins).
    """

    # Reference std
    stdref = 48.491

    # Samples std,rho,name
    samples = [[25.939, 0.385, "Model A"],
               [29.593, 0.509, "Model B"],
               [33.125, 0.585, "Model C"],
               [29.593, 0.509, "Model D"],
               [71.215, 0.473, "Model E"],
               [27.062, 0.360, "Model F"],
               [38.449, 0.342, "Model G"],
               [35.807, 0.609, "Model H"],
               [17.831, 0.360, "Model I"]]

    fig = plt.figure()

    dia = TaylorDiagram(stdref, fig=fig, label='Reference', extend=True)
    dia.samplePoints[0].set_color('r')  # Mark reference point as a red star

    # Add models to Taylor diagram
    for i, (stddev, corrcoef, name) in enumerate(samples):
        dia.add_sample(stddev, corrcoef,
                       marker='$%d$' % (i+1), ms=10, ls='',
                       mfc='k', mec='k',
                       label=name)

    # Add RMS contours, and label them
    contours = dia.add_contours(levels=5, colors='0.5')  # 5 levels in grey
    plt.clabel(contours, inline=1, fontsize=10, fmt='%.0f')

    dia.add_grid()                                  # Add grid
    dia._ax.axis[:].major_ticks.set_tick_out(True)  # Put ticks outward

    # Add a figure legend and title
    fig.legend(dia.samplePoints,
               [ p.get_label() for p in dia.samplePoints ],
               numpoints=1, prop=dict(size='small'), loc='upper right')
    fig.suptitle("Taylor diagram", size='x-large')  # Figure title

    return dia




# ============================================================================================================

## MY WRAPPER


def compute_taylor_samples(innov_dict):
    """Extract (name, std_pred, pearson_r) and std_obs from an innovation dict."""
    first_key = list(innov_dict.keys())[0]
    std_obs = innov_dict[first_key]["y"].std()
    samples = []
    for ensgen, data in innov_dict.items():
        pred_avg  = data["Hxf_bar"]
        y_obs     = data["y"]
        std_pred  = pred_avg.std()
        pearson_r = np.corrcoef(pred_avg, y_obs)[0, 1]
        samples.append((ensgen, std_pred, pearson_r))
    return samples, std_obs


def compute_srange(samples, std_obs, margin=0.05):
    """Compute a tight srange that fits all sample points with a small margin."""
    all_stds = [s[1] for s in samples]
    smin = (min(all_stds) / std_obs) - margin
    smax = (max(all_stds) / std_obs) + margin
    return (max(0, smin), smax)   # clamp to 0 if models are very close to origin

def plot_taylor_all_models(
        innov_dict_assim, 
        innov_dict_valid, 
        color_exp_dict,
        titles=("Assimilation", "Validation"),
        fig_savedir=None,
        srange_bounds=None,
        **kwargs):
    """
    Plot Taylor diagrams for two datasets (e.g. assimilation and validation)
    side by side, with the same models and colors in both panels.

    Parameters
    ----------
    innov_dict_assim : dict
        Assimilation innovations. Keys are method names, values contain "Hxf_bar" and "y".
    innov_dict_valid : dict
        Validation innovations. Same structure as innov_dict_assim.
    color_exp_dict : dict
        Same keys as the innovation dicts, values are colors.
    titles : tuple of str
        Panel titles for the two diagrams.
    fig_savedir : str or None
        If provided, saves the figure there.
    """


    ms = kwargs.get("ms", 5)
    marker = kwargs.get("marker", "o")

    samples_assim, std_obs_assim = compute_taylor_samples(innov_dict_assim)
    samples_valid, std_obs_valid = compute_taylor_samples(innov_dict_valid)

    fig = plt.figure(figsize=(14, 7))



    for col, (samples, std_obs, title, rect) in enumerate(zip(
        [samples_assim, samples_valid],
        [std_obs_assim, std_obs_valid],
        titles,
        [121, 122],
    )):
        

        if srange_bounds is None:
            all_stds = [s[1] for s in samples]
            srange = (0, max(all_stds) / std_obs * 1.15)
        else:
            srange = srange_bounds
        
        dia = TaylorDiagram(std_obs, fig=fig, rect=rect,
                                   label="Reference", srange=srange)

        for ensgen, stddev, corrcoef in samples:
            dia.add_sample(stddev, corrcoef,
                           marker=marker, ms=ms, ls='',
                           mfc=color_exp_dict[ensgen],
                           mec=color_exp_dict[ensgen],
                           label=ensgen)

        dia.add_grid()
        contours = dia.add_contours(colors='0.5')
        plt.clabel(contours, inline=1, fontsize=9, fmt='%.2f')

        # title sits on the floating axis
        dia._ax.set_title(title, pad=15)

        # only add legend on the last panel to avoid duplication
        if col == 1:
            fig.legend(dia.samplePoints,
                       [p.get_label() for p in dia.samplePoints],
                       numpoints=1, prop=dict(size='small'), loc='upper right')

    fig.suptitle("Taylor Diagrams", size='large', y=1.02)

    if fig_savedir is not None:
        fig.savefig(f"{fig_savedir}/taylor_diagrams.png", dpi=150, bbox_inches='tight')

    return fig




















if __name__ == '__main__':

    dia = test1()
    dia = test2()

    plt.show()