from __future__ import annotations

import os
import json
import logging
import re
import gemmi
import matplotlib
import matplotlib.pyplot as plt
import numpy
import pandas
from .tools import filename_replace_char, json_numpy_converter


matplotlib.use("Agg")


# Plot styling: fixed categorical order (colour-blind validated), neutral inks
SERIES_COLOURS = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRID_COLOUR = "#e4e4e4"
DIAGONAL_COLOUR = "#999999"  # y = x lines
BAR_IN_SIGMA = "#9a9a9a"
BAR_OUT_SIGMA = "#cfcfcf"
PLOT_DPI = 96


def _style_axes(ax: matplotlib.axes.Axes, grid_axis: str = "both") -> None:
    """Apply a clean, recessive style: no top/right spines, light grid below data."""
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_PRIMARY, labelsize=10)
    ax.xaxis.label.set_color(INK_PRIMARY)
    ax.yaxis.label.set_color(INK_PRIMARY)
    ax.title.set_color(INK_PRIMARY)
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
        color=numpy.where(in_sigma, BAR_IN_SIGMA, BAR_OUT_SIGMA),
        edgecolor="white",
    )
    # empty patch only for the legend (the bars have two colours)
    # ax.fill_between([], [], color=BAR_IN_SIGMA, label="Bins within mean ± St.Dev.")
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
                    color=DIAGONAL_COLOUR,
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
                    color=BAR_IN_SIGMA,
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


def analyse_distribution(
    values: list[float] | numpy.ndarray,
    xlabel: str,
    outlier_factor: float = 3.0,
    idx: int = 0,
    prefix: str = "",
    filtered: bool = False,
    save: bool = True,
) -> tuple[dict, dict, pandas.DataFrame | None]:
    """
    Analyse a distribution of values and return summary statistics.

    Args:
        values (list or numpy array): The values to be analysed.
        xlabel (str): The label for the x-axis of the histogram.
        outlier_factor (float): The factor to determine outliers based on IQR.
        idx (int): Index for naming the output files (applies if not set to 0).
        prefix (str): Prefix for the output filenames.
        filtered (bool): Whether the values are already filtered,
                          which will be reflected in the output filenames.
        save (bool): Whether to save the histogram and outliers to CSV files.
    Returns:
        dict: A dictionary containing summary statistics,
              including histogram bins and counts.
        dict: A dictionary containing histogram bins and counts.
        pandas.DataFrame or None: A DataFrame containing outliers with their
                                  indices and values, or None if there are no outliers.
    """
    if len(values) == 0:
        return {}, {}, None
    mean = numpy.mean(values)
    stdev = numpy.std(values, ddof=1)
    median = numpy.median(values)
    q1 = numpy.percentile(values, 25)
    q3 = numpy.percentile(values, 75)
    iqr = q3 - q1
    # MAD to be consistent with stdev for normal distribution
    mad = numpy.median(numpy.abs(numpy.asarray(values) - median)) * 1.4826
    min_val = float(numpy.min(values))
    max_val = float(numpy.max(values))
    n_values = len(values)
    distr_analysis_dict = {
        "mean": mean,
        "stdev": stdev,
        "median": median,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "mad": mad,
        "min": min_val,
        "max": max_val,
        "n": n_values,
    }

    if not save:
        return distr_analysis_dict, {}, None

    counts, bins = numpy.histogram(values, bins="auto")

    values_arr = numpy.asarray(values)

    # IQR-based criterion
    threshold_low = q1 - outlier_factor * iqr
    threshold_high = q3 + outlier_factor * iqr
    mask_iqr = (values_arr < threshold_low) | (values_arr > threshold_high)

    # Additional median-relative criterion only for R1 ?
    # is_r1 = str(xlabel).strip().upper() == "R1"
    # if is_r1 and median > 0:
    #     rel_low = 0.7 * median
    #     rel_high = 1.3 * median
    #     mask_rel = (values_arr < rel_low) | (values_arr > rel_high)

    #     # Outlier must violate BOTH criteria
    #     outlier_mask = mask_iqr & mask_rel
    # else:
    #     outlier_mask = mask_iqr
    outlier_mask = mask_iqr

    outlier_idx = numpy.where(outlier_mask)[0]
    outliers = (
        None
        if outlier_idx.size == 0
        else pandas.DataFrame({"index": outlier_idx, "value": values_arr[outlier_idx]})
    )

    csv_values_filename = filename_replace_char(f"histogram_{xlabel}_values.csv")
    csv_histogram_filename = filename_replace_char(f"histogram_{xlabel}.csv")
    if filtered:
        csv_values_filename = csv_values_filename.replace(
            "histogram", "histogram_filtered"
        )
        csv_histogram_filename = csv_histogram_filename.replace(
            "histogram", "histogram_filtered"
        )
    if idx:
        csv_values_filename = f"{prefix}group{idx}_bootstrap_{csv_values_filename}"
        csv_histogram_filename = (
            f"{prefix}group{idx}_bootstrap_{csv_histogram_filename}"
        )
    else:
        csv_values_filename = f"{prefix}{csv_values_filename}"
        csv_histogram_filename = f"{prefix}{csv_histogram_filename}"

    df_values = pandas.DataFrame(values)
    df_values.to_csv(csv_values_filename, index=False, header=False)
    logging.info(f"Saved raw values to {csv_values_filename}")

    bin_centers = (bins[:-1] + bins[1:]) / 2
    df_histogram = pandas.DataFrame(
        {
            "bin_start": bins[:-1],
            "bin_center": bin_centers,
            "bin_end": bins[1:],
            "count": counts,
        }
    )
    df_histogram.to_csv(csv_histogram_filename, index=False, header=False)
    logging.info(f"Saved histogram bins and counts to {csv_histogram_filename}")

    if outliers is not None and not filtered:
        csv_outliers_filename = filename_replace_char(
            f"histogram_{xlabel}_outliers.csv"
        )
        if idx:
            csv_outliers_filename = (
                f"{prefix}group{idx}_bootstrap_{csv_outliers_filename}"
            )
        else:
            csv_outliers_filename = f"{prefix}{csv_outliers_filename}"
        outliers.to_csv(csv_outliers_filename, index=False, header=False)
        logging.info(
            f"Saved {len(outliers)} outliers outside the interval"
            f" [{threshold_low:.4f}, {threshold_high:.4f}] to {csv_outliers_filename}"
        )

    return (
        distr_analysis_dict,
        {
            "bins": bins,
            "counts": counts.astype(int),
        },
        outliers,
    )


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
        lims, lims, color=DIAGONAL_COLOUR, linestyle="--", linewidth=1, label="y = x"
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


def bootstrap_analyse_stats(
    jsons: list[str], json_ref: str, idx: int = 0, prefix: str = ""
) -> list[int]:
    logging.info(f"Loading {len(jsons)} json files with statistics...")
    # Find out which statistics are available
    # and create related empty lists in data_overall_dict and data_overall[_init]_dict
    with open(jsons[0], encoding="utf-8") as f:
        data_first = json.load(f)
    stats_data_avail = data_first[-1]["data"]["summary"].keys()
    data_overall_dict: dict[str, list[float]] = {stat: [] for stat in stats_data_avail}
    data_overall_init_dict: dict[str, list[float]] = {
        stat: [] for stat in stats_data_avail
    }
    # Add keys for geometry statistics from geom section
    geom_stats_avail = False
    geom_stats = [
        "Bond distances, non H",
        "Bond angles, non H",
    ]
    for stat in geom_stats:
        if (
            stat in data_first[-1]["geom"]["summary"]["r.m.s.d."].keys()
            and stat in data_first[-1]["geom"]["summary"]["r.m.s.Z"].keys()
        ):
            geom_stats_avail = True
            data_overall_dict[f"Rmsd {stat}"] = []
            data_overall_dict[f"RmsZ {stat}"] = []
            data_overall_init_dict[f"Rmsd {stat}"] = []
            data_overall_init_dict[f"RmsZ {stat}"] = []
    if "weight" in data_first[-1] and len(data_first) >= 3 and geom_stats_avail:
        # First available value for weight is in the 1st cycle, not 0th cycle
        data_overall_dict["weight"] = []
        data_overall_init_dict["weight"] = []
    """
    stats_additional = []
    for stat in stats_data_avail:
        if "CC" in stat:
            data_overall_dict[f"R2_{stat}"] = []
            data_overall_init_dict[f"R2_{stat}"] = []
            stats_additional.append(f"R2_{stat}")
    """

    # Load statistics from json files and append to lists in data_overall[_init]_dict
    for json_file in jsons:
        with open(json_file, encoding="utf-8") as f:
            data_loaded = json.load(f)
        for stat in stats_data_avail:
            data_overall_init_dict[stat].append(
                data_loaded[0]["data"]["summary"].get(stat, 0)
            )
            data_overall_dict[stat].append(
                data_loaded[-1]["data"]["summary"].get(stat, 0)
            )
        if geom_stats_avail:
            for stat in geom_stats:
                data_overall_init_dict[f"Rmsd {stat}"].append(
                    data_loaded[0]["geom"]["summary"]["r.m.s.d."].get(stat, 0)
                )
                data_overall_dict[f"Rmsd {stat}"].append(
                    data_loaded[-1]["geom"]["summary"]["r.m.s.d."].get(stat, 0)
                )
                data_overall_init_dict[f"RmsZ {stat}"].append(
                    data_loaded[0]["geom"]["summary"]["r.m.s.Z"].get(stat, 0)
                )
                data_overall_dict[f"RmsZ {stat}"].append(
                    data_loaded[-1]["geom"]["summary"]["r.m.s.Z"].get(stat, 0)
                )
            if "weight" in data_overall_dict.keys():
                data_overall_init_dict["weight"].append(data_loaded[1].get("weight", 0))
                data_overall_dict["weight"].append(data_loaded[-1].get("weight", 0))
            """
            if "CC" in stat:
                # also calculate R = sqrt(1 - CC^2)
                # per resolution bin and average it with weights
                if "work" in stat:
                    n_label = "n_work"
                elif "free" in stat:
                    n_label = "n_free"
                else:
                    n_label = "n_obs"
                stat_binned = stat.replace("avg", "")

                CCvalues_init = []
                n_obs_values_init = []
                for bin_data in data_loaded[0]["data"]["binned"]:
                    CCvalues_init.append(bin_data.get(stat_binned, 0))
                    n_obs_values_init.append(bin_data.get(n_label, 0))
                CCvalues_init = numpy.array(CCvalues_init)
                n_obs_values_init = numpy.array(n_obs_values_init)
                R2values_init = numpy.sqrt(1 - numpy.power(CCvalues_init, 2))
                R2value_init = (
                    numpy.average(R2values_init, weights=n_obs_values_init)
                    if n_obs_values_init.size > 0 and n_obs_values_init.sum() > 0
                    else 0
                )
                data_overall_init_dict[f"R2_{stat}"].append(R2value_init)

                CCvalues = []
                n_obs_values = []
                for bin_data in data_loaded[-1]["data"]["binned"]:
                    CCvalues.append(bin_data.get(stat_binned, 0))
                    n_obs_values.append(bin_data.get(n_label, 0))
                CCvalues = numpy.array(CCvalues)
                n_obs_values = numpy.array(n_obs_values)
                R2values = numpy.sqrt(1 - numpy.power(CCvalues, 2))
                R2value = (
                    numpy.average(R2values, weights=n_obs_values)
                    if n_obs_values.size > 0 and n_obs_values.sum() > 0
                    else 0
                )
                data_overall_dict[f"R2_{stat}"].append(R2value)
            """

    if json_ref and os.path.isfile(json_ref):
        # Find reference statistics for a structure refined in a classic way
        stats_ref_equivalents = {
            "R": "R",
            "R1": "R1",
            "CCFavg": "CCFavg",
            "CCIavg": "CCIavg",
            "R_llw>0": "Rwork",
            "R_llw=0": "Rfree",
            "CCF_llw>0_avg": "CCFworkavg",
            "CCF_llw=0_avg": "CCFfreeavg",
            "R1_llw>0": "R1work",
            "R1_llw=0": "R1free",
            "CCI_llw>0_avg": "CCIworkavg",
            "CCI_llw=0_avg": "CCIfreeavg",
            "Rmsd Bond distances, non H": "Rmsd Bond distances, non H",
            "Rmsd Bond angles, non H": "Rmsd Bond angles, non H",
            "RmsZ Bond distances, non H": "RmsZ Bond distances, non H",
            "RmsZ Bond angles, non H": "RmsZ Bond angles, non H",
            "weight": "weight",
        }
        data_ref = {}

        with open(json_ref, encoding="utf-8") as f:
            data_ref_loaded = json.load(f)
            data_ref = data_ref_loaded[-1]["data"]["summary"]
            if geom_stats_avail:
                for stat in geom_stats:
                    data_ref[f"Rmsd {stat}"] = data_ref_loaded[-1]["geom"]["summary"][
                        "r.m.s.d."
                    ].get(stat, 0)
                    data_ref[f"RmsZ {stat}"] = data_ref_loaded[-1]["geom"]["summary"][
                        "r.m.s.Z"
                    ].get(stat, 0)
                if "weight" in data_overall_dict and len(data_ref_loaded) >= 2:
                    data_ref["weight"] = data_ref_loaded[-1].get("weight", 0)
            if data_ref:
                logging.info(f"Loaded reference statistics from {json_ref}")
            else:
                logging.warning(f"No summary statistics found in reference {json_ref}")
    else:
        logging.warning(
            f"Reference file with statistics not found {json_ref if json_ref else ''}"
        )

    distrs: dict[str, dict] = {"init": {}, "final": {}}
    llweight_R1_outliers = []
    for stat in data_overall_dict.keys():
        stat_ref = {}
        if (
            json_ref
            and os.path.isfile(json_ref)
            and data_ref
            and stat in stats_ref_equivalents.keys()
            and data_ref.get(stats_ref_equivalents[stat], None) is not None
        ):
            stat_ref = {
                stats_ref_equivalents[stat]: data_ref[stats_ref_equivalents[stat]]
            }
        distr, hist, llweight_outliers = analyse_distribution(
            data_overall_dict[stat], stat, idx=idx, prefix=prefix
        )
        distr_init, _, _ = analyse_distribution(
            data_overall_init_dict[stat], stat, save=False
        )
        scatter_plot_histogram(
            data_overall_dict[stat],
            data_overall_init_dict[stat],
            distr,
            hist,
            stat,
            f"Refined {stat}",
            f"Initial {stat}",
            stat_ref,
            idx,
            prefix,
            filtered=False,
        )
        distrs["final"][stat] = distr
        distrs["init"][stat] = distr_init
        if stat == "R1":
            if llweight_outliers is not None:
                llweight_R1_outliers = llweight_outliers["index"].tolist()
            else:
                llweight_R1_outliers = []

    json_filename = (
        f"{prefix}group{idx}_bootstrap_statistics.json"
        if idx
        else f"{prefix}bootstrap_statistics.json"
    )
    with open(json_filename, "w", encoding="utf-8") as f:
        json.dump(distrs, f, indent=2, default=json_numpy_converter)
    logging.info(f"Saved statistics to {json_filename}")

    # Filter outliers based on R1 values and re-analyse the distributions
    if llweight_R1_outliers:
        distrs_filtered: dict[str, dict] = {"init": {}, "final": {}}
        data_overall_filtered_dict = {}
        data_overall_init_filtered_dict = {}
        logging.info(
            f"\nIdentified {len(llweight_R1_outliers) if llweight_R1_outliers else 0}"
            " R1 value outliers which will be exluded from the following analysis\n"
            f" {llweight_R1_outliers if llweight_R1_outliers else ''}"
        )
        for stat in data_overall_dict.keys():
            data_overall_filtered_dict[stat] = [
                val
                for i, val in enumerate(data_overall_dict[stat])
                if i not in llweight_R1_outliers
            ]
            data_overall_init_filtered_dict[stat] = [
                val
                for i, val in enumerate(data_overall_init_dict[stat])
                if i not in llweight_R1_outliers
            ]
            if (
                json_ref
                and os.path.isfile(json_ref)
                and data_ref
                and stat in stats_ref_equivalents.keys()
                and data_ref.get(stats_ref_equivalents[stat], None) is not None
            ):
                stat_ref = {
                    stats_ref_equivalents[stat]: data_ref[stats_ref_equivalents[stat]]
                }
            distr_filtered, hist_filtered, _ = analyse_distribution(
                data_overall_filtered_dict[stat],
                stat,
                idx=idx,
                prefix=prefix,
                filtered=True,
            )
            distr_init_filtered, _, _ = analyse_distribution(
                data_overall_init_filtered_dict[stat], stat, save=False
            )
            scatter_plot_histogram(
                data_overall_filtered_dict[stat],
                data_overall_init_filtered_dict[stat],
                distr_filtered,
                hist_filtered,
                stat,
                f"Refined {stat}",
                f"Initial {stat}",
                stat_ref,
                idx,
                prefix,
                filtered=True,
            )
            distrs_filtered["final"][stat] = distr_filtered
            distrs_filtered["init"][stat] = distr_init_filtered

        json_filename_filtered = (
            f"{prefix}group{idx}_bootstrap_statistics_filtered.json"
            if idx
            else f"{prefix}bootstrap_statistics_filtered.json"
        )
        with open(json_filename_filtered, "w", encoding="utf-8") as f:
            json.dump(distrs_filtered, f, indent=2, default=json_numpy_converter)
        logging.info(f"Saved filtered statistics to {json_filename_filtered}")

    logging.info("")
    return llweight_R1_outliers
