from __future__ import annotations

import logging
import re
import gemmi
import matplotlib
import matplotlib.pyplot as plt
import numpy
import pandas
from .tools import filename_replace_char

matplotlib.use("Agg")


# Plot styling: fixed categorical order (colour-blind validated), neutral inks
# matplotlib style "seaborn-v0_8-colorblind" with the 2nd and 3rd colour swapped:
# blue, vermilion (orange), green, pink, yellow, light blue
if "seaborn-v0_8-colorblind" in plt.style.library:
    SERIES_COLOURS = plt.style.library["seaborn-v0_8-colorblind"][
        "axes.prop_cycle"
    ].by_key()["color"]
    SERIES_COLOURS[1], SERIES_COLOURS[2] = SERIES_COLOURS[2], SERIES_COLOURS[1]
else:
    SERIES_COLOURS = plt.rcParamsDefault["axes.prop_cycle"].by_key()["color"]
INK_SECONDARY = "#666666"
GRID_COLOUR = "#e4e4e4"
GREY = "#999999"  # y = x lines, medians, bins within mean ± St.Dev.
LIGHT_GREY = "#cfcfcf"  # bins outside mean ± St.Dev.
PLOT_DPI = 96


def _style_axes(ax: matplotlib.axes.Axes, grid_axis: str = "both") -> None:
    """Apply a clean, recessive style: no top/right spines, light grid below data."""
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(color=INK_SECONDARY, labelsize=10)
    ax.grid(axis=grid_axis, color=GRID_COLOUR, linewidth=0.8)


def _pretty_label(col: str) -> str:
    """Turn column names like 'sigma_b_iso_deposit' into 'σ(B_iso) deposited'."""
    match = re.match(r"^sigma_(.+?)(_deposit)?$", col)
    if not match:
        return col.replace("_", " ")
    quantity = {"b": "B", "b_iso": "B_iso"}.get(match.group(1), match.group(1))
    source = "deposited" if match.group(2) else "bootstrap"
    return f"σ({quantity}) {source}"


def _plot_filename(
    kind: str, label: str, idx: int = 0, prefix: str = "", filtered: bool = False
) -> str:
    """PNG filename,
    e.g. '{prefix}group{idx}_bootstrap_{kind}_{label}[_filtered].png'."""
    filename = filename_replace_char(f"{kind}_{label}")
    if idx:
        filename = f"{prefix}group{idx}_bootstrap_{filename}"
    else:
        filename = f"{prefix}{filename}"
    if filtered:
        filename = f"{filename}_filtered"
    return f"{filename}.png"


def _axis_limits(
    min_val: float, max_val: float, ref: dict[str, float]
) -> tuple[float, float]:
    """Data range extended to include reference values, plus a 5% buffer."""
    for ref_value in ref.values():
        min_val = min(min_val, ref_value)
        max_val = max(max_val, ref_value)
    buffer = (max_val - min_val) * 0.05
    return min_val - buffer, max_val + buffer


def _plot_histogram_bars(ax: matplotlib.axes.Axes, distr: dict, hist: dict) -> None:
    """Histogram as frequencies; bins within mean ± stdev are darker."""
    bin_centers = (hist["bins"][:-1] + hist["bins"][1:]) / 2
    in_sigma = abs(bin_centers - distr["mean"]) <= distr["stdev"]
    ax.bar(
        hist["bins"][:-1],
        hist["counts"] / hist["counts"].sum(),
        width=numpy.diff(hist["bins"]),
        align="edge",
        color=numpy.where(in_sigma, GREY, LIGHT_GREY),
        edgecolor="white",
    )
    # empty patch only for the legend (the bars have two colours)
    # ax.fill_between([], [], color=GREY, label="Bins within mean ± St.Dev.")
    ax.set_ylabel("Frequency", fontsize=13)


def _plot_stat_lines(
    ax: matplotlib.axes.Axes,
    distr: dict,
    ref: dict[str, float],
    linewidth: float = 2.5,
) -> None:
    """Vertical lines for mean, median and reference values."""
    ax.axvline(
        distr["mean"],
        color=SERIES_COLOURS[0],
        linestyle="-",
        linewidth=linewidth,
        label=(
            "Mean ± St.Dev. ="
            f" {match_sigfigs(distr['mean'], distr['stdev'])} ± {distr['stdev']:.2g}"
        ),
    )
    ax.axvline(
        distr["median"],
        color=SERIES_COLOURS[1],
        linestyle="--",
        linewidth=linewidth,
        label=(
            "Median ± MAD ="
            f" {match_sigfigs(distr['median'], distr['mad'])} ± {distr['mad']:.2g}"
        ),
    )
    for i, (stat_ref_label, stat_value) in enumerate(ref.items()):
        ax.axvline(
            stat_value,
            color=SERIES_COLOURS[(2 + i) % len(SERIES_COLOURS)],
            linestyle="-.",
            linewidth=linewidth,
            label=(
                "From single refinement:"
                f" {stat_ref_label} = {match_sigfigs(stat_value, distr['stdev'])}"
            ),
        )


def _legend(ax: matplotlib.axes.Axes, n: int, handles: list | None = None) -> None:
    """Legend inside the plot area with a slightly transparent frame."""
    kwargs = dict(
        title=f"n = {n}",
        alignment="left",
        loc="best",
        framealpha=0.8,
    )
    if handles:
        ax.legend(handles=handles, **kwargs)
    else:
        ax.legend(**kwargs)


def match_sigfigs(value: float, ref: float) -> str:
    """Format `value` to have the same number of significant figures as `ref`."""
    if ref == 0:
        return f"{value:.2f}"
    decimals = max(0, -int(numpy.floor(numpy.log10(abs(ref)))) + 1)
    return f"{value:.{decimals}f}"


def df_scatter_plot(
    df: pandas.DataFrame | str,
    x_cols: list[str],
    y_cols_groups: list[list[str]],
    filename: str = "scatter_plot.png",
    per_element: bool = False,
) -> None:
    """
    Create multiple scatter subplots from a DataFrame and save as PNG.

    Args:
        df (pandas.DataFrame or str): DataFrame or path to a CSV file.
        x_cols (list[str]): Column names for x-axis for each subplot.
                              If per_element=True,
                              x_cols should be 'atomic_number' or 'atom_id'.
        y_cols_groups (list[list[str]]): Each sublist is a group of
                                             y columns for one subplot.
        filename (str): Output PNG filename.
        per_element (bool): If True, create separate plots for each atom.
                            Hydrogens will be excluded.
    """

    def extract_atomic_numbers(df: pandas.DataFrame, atom_id_col: str) -> numpy.ndarray:
        # atom_id can look like "A/00 1/H19A", I want to extract "H"
        atom_labels = df[atom_id_col]
        proton_numbers = []
        for atom_id in atom_labels:
            atom_id_part = atom_id.split("/")[-1]
            match = re.match(r"^([A-Z][a-z]?)", atom_id_part)
            if match:
                element = match.group(1)
            else:
                # unknown element X has atomic number 0, excluded from the plot
                logging.warning(f"Element not recognised in {atom_id}, skipping it.")
                element = "X"
            proton_number = gemmi.Element(element).atomic_number
            proton_numbers.append(proton_number)
        return numpy.array(proton_numbers)

    if isinstance(df, str):
        df = pandas.read_csv(df)

    n_subplots = len(y_cols_groups)
    ncols = min(n_subplots, 2)
    nrows = int(numpy.ceil(n_subplots / ncols))
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False
    )
    axes = axes.flatten()
    max_y = 0
    max_y_b = 0
    if not per_element:
        assert len(x_cols) == len(
            y_cols_groups
        ), "x and y_groups must have the same length"

        # Create a combined mask: True only where all x columns are not null
        # for finding x_max and y_max
        combined_mask = numpy.logical_and.reduce([df[col].notnull() for col in x_cols])
        df_filt = df[combined_mask]

        max_x = 0
        for data in x_cols:
            if "sigma_b" not in data:
                max_x = max(max_x, df_filt[data].max())
        for i, group in enumerate(y_cols_groups):
            for data in group:
                if "sigma_b" not in data:
                    max_y = max(max_y, df_filt[data].max())
    else:  # per_element
        if x_cols[0] != "atomic_number":  # typically x_cols[0] == "atom_id":
            # get atomic numbers from atom_id and save it as a new column
            df["atomic_number"] = extract_atomic_numbers(df, x_cols[0])
        df = df[df["atomic_number"] > 1]  # exclude hydrogens
        for i, group in enumerate(y_cols_groups):
            for data in group:
                if "sigma_b" not in data:
                    max_y = max(max_y, df[data].max())

    for i, y_group in enumerate(y_cols_groups):
        ax = axes[i]
        ax.set_axisbelow(True)
        for j, y_col in enumerate(y_group):
            if not per_element:
                ax.scatter(
                    df[x_cols[i]],
                    df[y_col],
                    s=14,
                    color=SERIES_COLOURS[j % len(SERIES_COLOURS)],
                    edgecolors="none",
                    alpha=0.55,
                )
                ax.set_xlabel(_pretty_label(x_cols[i]), fontsize=12)
                x_max_i = df_filt[x_cols[i]].max()
                y_max_i = df_filt[y_col].max()
                axis_limit = max(x_max_i, y_max_i) * 1.05
                ax.plot(
                    [0, axis_limit],
                    [0, axis_limit],
                    color=GREY,
                    linestyle="--",
                    linewidth=1,
                )
                ax.set_xlim(0, axis_limit)
                ax.set_ylim(0, axis_limit)
                ax.set_aspect("equal", adjustable="box")
                pair = df_filt[[x_cols[i], y_col]].dropna()
                diff = pair[y_col] - pair[x_cols[i]]
                stats_text = f"n = {len(pair)}"
                stats_text += f"\nRMSD = {numpy.sqrt(numpy.mean(diff**2)):.3g}"
                r = numpy.corrcoef(pair[x_cols[i]], pair[y_col])[0, 1]
                stats_text += f"\nCorrelation = {r:.3f}"
                # statistics in a legend box (only legends can use loc="best"),
                # as the label of one invisible, zero-width entry
                ax.legend(
                    handles=[plt.Line2D([], [], linestyle="none", label=stats_text)],
                    handlelength=0,
                    handletextpad=0,
                    loc="best",
                    framealpha=0.8,
                )
            else:  # per_element
                ax.scatter(
                    df["atomic_number"] + j * 0.2,
                    df[y_col],
                    s=10,
                    color=SERIES_COLOURS[j % len(SERIES_COLOURS)],
                    edgecolors="none",
                    label=_pretty_label(y_col),
                    alpha=0.45,
                )
                medians = df.groupby("atomic_number")[y_col].median()
                ax.hlines(
                    medians.values,
                    medians.index + j * 0.2 - 0.08,
                    medians.index + j * 0.2 + 0.08,
                    color=GREY,
                    linewidth=2,
                    zorder=0.9,  # below the data points (scatter has zorder 1)
                    label="median" if j == len(y_group) - 1 else None,
                )
                ax.legend(loc="best", framealpha=0.8, markerscale=2)
                # element symbols instead of atomic numbers
                elements = sorted(df["atomic_number"].unique())
                ax.set_xticks([z + (len(y_group) - 1) * 0.1 for z in elements])
                ax.set_xticklabels([gemmi.Element(int(z)).name for z in elements])
                ax.set_xlabel("Element", fontsize=12)
                ax.set_ylabel(_pretty_label(y_group[0]).split(" ")[0], fontsize=12)
            if not per_element:
                if "sigma_b" not in y_col:
                    pass
                else:  # not per_element, "sigma_b"
                    pass
            else:  # per_element  # do not touch xlim
                if "sigma_b" not in y_col:
                    ax.set_ylim(0, max_y * 1.05)
                else:  # per_element, "sigma_b"
                    max_y_b_candidate = df[y_col].max()
                    max_y_b = max(max_y_b, max_y_b_candidate)
                    ax.set_ylim(0, max_y_b * 1.05)
        if len(y_group) == 1:
            ax.set_ylabel(_pretty_label(y_group[0]), fontsize=12)
        _style_axes(ax, grid_axis="both" if not per_element else "y")

    # Hide unused axes if any
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig(filename, dpi=PLOT_DPI)
    plt.close()


def plot_histogram(
    distr: dict,
    hist: dict,
    xlabel: str,
    ref: dict[str, float] = {},
    idx: int = 0,
    prefix: str = "",
) -> None:
    """
    Plot a histogram of the data and save as PNG.

    Args:
        distr (dict): Summary statistics from analyse_distribution().
        hist (dict): Histogram {"bins": ..., "counts": ...}
                     from analyse_distribution().
        xlabel (str): Label for the x-axis and the output file.
        ref (dict): Reference values for the plot {label: value}.
        idx (int): Index for naming the output file (applies if not set to 0).
        prefix (str): Prefix for the output filename.
    """
    if not distr or not hist:
        logging.warning(f"No values to plot for {xlabel}, histogram skipped.")
        return
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    _plot_histogram_bars(ax, distr, hist)
    _plot_stat_lines(ax, distr, ref)
    plt.xlabel(xlabel, fontsize=13)
    plt.xlim(_axis_limits(distr["min"], distr["max"], ref))
    _style_axes(ax, grid_axis="y")
    _legend(ax, distr["n"])
    plt.tight_layout()
    png_filename = _plot_filename("histogram", xlabel, idx, prefix)
    plt.savefig(png_filename, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved histogram to {png_filename}")


def scatter_plot_histogram(
    x: list[float] | numpy.ndarray,
    y: list[float] | numpy.ndarray,
    distr: dict,
    hist: dict,
    label: str,
    xlabel: str,
    ylabel: str,
    stat_ref: dict[str, float] = {},
    idx: int = 0,
    prefix: str = "",
    filtered: bool = True,
) -> None:
    """
    Plot a scatter plot of y vs x with a histogram of x above,
    and save as PNG.

    Args:
        x (list or numpy array): Values for the x-axis and the histogram.
        y (list or numpy array): Values for the y-axis.
        distr (dict): Summary statistics of x from analyse_distribution().
        hist (dict): Histogram of x from analyse_distribution().
        label (str): Name of the quantity for the output file.
        xlabel (str): Label for the x-axis.
        ylabel (str): Label for the y-axis.
        stat_ref (dict): Reference statistic for the plot {label: value}.
        idx (int): Index for naming the output file (applies if not set to 0).
        prefix (str): Prefix for the output filename.
        filtered (bool): Whether the values are already filtered
                         (reflected in the output filename).
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")
    if not distr or not hist:
        logging.warning(f"No values to plot for {label}, scatter plot skipped.")
        return
    lims = _axis_limits(min(min(x), min(y)), max(max(x), max(y)), stat_ref)

    fig, axs = plt.subplot_mosaic(
        [["histx"], ["scatter"]],
        sharex=True,
        figsize=(7, 11),
        height_ratios=(1, 2),
        layout="constrained",
    )
    ax = axs["scatter"]
    ax_histx = axs["histx"]

    ax.scatter(
        x,
        y,
        s=14,
        color=SERIES_COLOURS[0],
        edgecolors="none",
        alpha=float(numpy.clip(100 / len(x), 0.2, 0.6)),
    )
    (line_y_x,) = ax.plot(  # line y=x
        lims, lims, color=GREY, linestyle="--", linewidth=1, label="y = x"
    )
    _plot_stat_lines(ax, distr, stat_ref, linewidth=1.5)
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    _style_axes(ax)

    _plot_histogram_bars(ax_histx, distr, hist)
    _plot_stat_lines(ax_histx, distr, stat_ref)
    ax_histx.tick_params(axis="x", labelbottom=False)
    _style_axes(ax_histx, grid_axis="y")

    # one legend in the scatter plot: bars and lines from histx, then y = x
    handles = ax_histx.get_legend_handles_labels()[0] + [line_y_x]
    _legend(ax, len(x), handles)

    png_filename = _plot_filename("scatter_histogram", label, idx, prefix, filtered)
    fig.savefig(png_filename, dpi=PLOT_DPI, bbox_inches="tight")
    logging.info(f"Saved scatter plot with histogram to {png_filename}")
    plt.close(fig)


def adp_analysis_histograms(
    adp_results: dict[str, tuple[list[float], float, float, float, float, float]],
    prefix: str = "",
) -> str:
    """
    Plot ADP histograms of several structure models into one PNG.

    Args:
        adp_results (dict): {model path: result of adp_analysis()},
            i.e. (ADP values, median, MAD, Q1, Q3, IQR).
        prefix (str): Prefix for the output filename.
    Returns:
        str: Output PNG filename.
    """
    # the same bins for all models, from the minimum to the maximum ADP of all models
    all_values = numpy.concatenate([result[0] for result in adp_results.values()])
    bins = numpy.histogram_bin_edges(all_values, bins="auto")
    plt.figure(figsize=(8, 6))
    max_value = 0.0
    for i, (modelPath, (values, median, mad, q1, q3, iqr)) in enumerate(
        adp_results.items()
    ):
        colour = SERIES_COLOURS[i % len(SERIES_COLOURS)]  # one colour per model
        max_value = max(max_value, max(values))
        plt.hist(
            values,
            bins=bins,
            color=colour,
            alpha=0.7,
            histtype="step",
            label=f"{modelPath}",
            density=True,
        )  # edgecolor='black'
        plt.axvline(
            median,
            color=colour,
            linestyle="--",
            label=f"Median = {median:.2f}; MAD = {mad:.2f}",
            alpha=0.7,
        )
        plt.axvline(
            q1,
            color=colour,
            linestyle=":",
            label=f"Q1 = {q1:.2f}; Q3 = {q3:.2f}; IQR = {iqr:.2f}",
            alpha=0.7,
        )
        plt.axvline(q3, color=colour, linestyle=":", alpha=0.7)
    plt.xlabel("ADP (Atomic Displacement Parameter)")
    plt.ylabel("Frequency")
    plt.title("ADP Histogram")
    plt.legend(loc="upper right")
    plt.xlim(0, max_value * 1.1)
    png_filename = f"{prefix}adp_histogram.png"
    plt.savefig(png_filename)
    plt.close()
    return png_filename
