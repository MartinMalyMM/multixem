from __future__ import annotations

import os
import json
import logging
import re
import gemmi
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy
import pandas
from .tools import filename_replace_char, json_numpy_converter


matplotlib.use("Agg")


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
                ax.scatter(df[x_cols[i]], df[y_col], marker=".", label=y_col, alpha=0.5)
                ax.set_xlabel(x_cols[i])
                ax.set_title(x_cols[i] + " vs " + ", ".join(y_group))
                ax.legend(loc="upper left")
                x_max_i = df_filt[x_cols[i]].max()
                y_max_i = df_filt[y_col].max()
                axis_limit = max(x_max_i, y_max_i) * 1.05
                ax.set_xlim(0, axis_limit)
                ax.set_ylim(0, axis_limit)
                ax.set_aspect("equal", adjustable="box")
            else:  # per_element
                ax.scatter(
                    df["atomic_number"] + j * 0.2,
                    df[y_col],
                    marker=".",
                    label=y_col,
                    alpha=0.5,
                )
                ax.set_title(", ".join(y_group) + " per element")
                ax.legend()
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
            ax.set_ylabel(y_group[0])
        ax.grid()

    # Hide unused axes if any
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig(filename)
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
    values: list[float] | numpy.ndarray,
    xlabel: str,
    ref: dict[str, float] = {},
    idx: int = 0,
    prefix: str = "",
    outlier_factor: float = 3.0,
) -> tuple[dict, dict, pandas.DataFrame | None]:
    """
    Plot a histogram of the data and save as PNG.

    Args:
        values (list or numpy array): Data to plot.
        xlabel (str): Label for the x-axis and the output file.
        ref (dict): Reference values for the plot {label: value}.
        idx (int): Index for naming the output file (applies if not set to 0).
        prefix (str): Prefix for the output filename.
        outlier_factor (float): Factor for determining outliers.
    """
    distr, hist, outliers = analyse_distribution(
        values, xlabel, idx=idx, prefix=prefix, outlier_factor=outlier_factor
    )
    min_val = distr["min"]
    max_val = distr["max"]
    if ref:
        for ref_value in ref.values():
            min_val = min(min_val, ref_value)
            max_val = max(max_val, ref_value)

    plt.figure(figsize=(8, 6))
    plt.bar(
        hist["bins"][:-1],
        hist["counts"],
        width=numpy.diff(hist["bins"]),
        align="edge",
        alpha=0.7,
    )
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.gca().yaxis.set_major_locator(
        ticker.MaxNLocator(integer=True)
    )  # Ensure integer y-axis labels
    buffer = (max_val - min_val) * 0.05  # 5% buffer around the data range
    plt.xlim(min_val - buffer, max_val + buffer)
    plt.axvline(
        distr["mean"],
        color="blue",
        linestyle="--",
        label=(
            "Mean ± St.Dev. ="
            f" {match_sigfigs(distr['mean'], distr['stdev'])} ± {distr['stdev']:.2g}"
        ),
    )
    plt.axvline(
        distr["median"],
        color="green",
        linestyle="--",
        label=(
            "Median ± MAD ="
            f" {match_sigfigs(distr['median'], distr['mad'])} ± {distr['mad']:.2g}"
        ),
    )
    for stat_ref_label, stat_value in ref.items():
        plt.axvline(
            stat_value,
            color="orange",
            linestyle="--",
            label=(
                "From single refinement:"
                f" {stat_ref_label} = {match_sigfigs(stat_value, distr['stdev'])}"
            ),
        )
    plt.grid(axis="y", alpha=0.7)
    plt.tight_layout()
    plt.legend(title=f"n = {len(values)}")
    png_filename = filename_replace_char(f"histogram_{xlabel}.png")
    if idx:
        png_filename = f"{prefix}group{idx}_bootstrap_{png_filename}"
    else:
        png_filename = f"{prefix}{png_filename}"
    plt.savefig(png_filename)
    plt.close()
    logging.info(f"Saved histogram to {png_filename}")

    return distr, hist, outliers


def scatter_plot_histogram(
    x: list[float] | numpy.ndarray,
    y: list[float] | numpy.ndarray,
    label: str,
    stat_ref: dict[str, float] = {},
    idx: int = 0,
    prefix: str = "",
    filtered: bool = True,
    outlier_factor: float = 3.0,
) -> tuple[dict, dict, pandas.DataFrame | None]:
    """
    Plot a scatter plot of x vs y including histograms and save as PNG.

    Args:
        x (list or numpy array): Data for the x-axis.
        y (list or numpy array): Data for the y-axis.
        label (str): Label for the axes and the output file.
        stat_ref (dict): Reference statistic for the plot {label: value}.
        idx (int): Index for naming the output file (applies if not set to 0).
        prefix (str): Prefix for the output filename.
        filtered (bool): Whether the values are already filtered.
        outlier_factor (float): Factor for determining outliers.

    Returns:
        tuple: (distr, distr_init, outliers):
            - distr (dict): Summary statistics of x (mean, stdev, median, q1, q3,
              iqr, mad, min, max, n), see analyse_distribution().
              The histogram and values of x are also saved to CSV files.
            - distr_init (dict): The same summary statistics of y (not saved).
            - outliers (pandas.DataFrame or None): Outliers of x outside
              [q1 - outlier_factor * iqr, q3 + outlier_factor * iqr], with
              columns "index" (position in x) and "value"; None if there are none.
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")

    distr, hist, outliers = analyse_distribution(
        x,
        label,
        idx=idx,
        prefix=prefix,
        filtered=filtered,
        outlier_factor=outlier_factor,
    )
    distr_init, _, _ = analyse_distribution(
        y,
        label,
        idx=idx,
        prefix=prefix,
        filtered=filtered,
        save=False,
        outlier_factor=outlier_factor,
    )
    min_val = min(min(x), min(y))
    max_val = max(max(x), max(y))
    if stat_ref:
        for ref_value in stat_ref.values():
            min_val = min(min_val, ref_value)
            max_val = max(max_val, ref_value)
    buffer = (max_val - min_val) * 0.05  # 5% buffer around the data range

    fig, axs = plt.subplot_mosaic(
        [["histx"], ["scatter"]],
        sharex=True,
        figsize=(7, 9),
        height_ratios=(1, 2),
        layout="constrained",
    )

    ax = axs["scatter"]
    ax_histx = axs["histx"]

    """
    binwidth = 0.25
    xymax = max(numpy.max(numpy.abs(x)), numpy.max(numpy.abs(y)))
    lim = (int(xymax/binwidth) + 1) * binwidth

    bins = numpy.arange(-lim, lim + binwidth, binwidth)
    """

    ax.scatter(x, y, alpha=0.1)
    ax.plot(  # line y=x
        [min_val - buffer, max_val + buffer],
        [min_val - buffer, max_val + buffer],
        color="gray",
        linestyle="--",
        alpha=0.7,
    )
    ax.axvline(
        distr["mean"],
        color="blue",
        linestyle="--",
        label=(
            "Mean ± St.Dev. ="
            f" {match_sigfigs(distr['mean'], distr['stdev'])} ± {distr['stdev']:.2g}"
        ),
    )
    ax.axvline(
        distr["median"],
        color="green",
        linestyle="--",
        label=(
            "Median ± MAD ="
            f" {match_sigfigs(distr['median'], distr['mad'])} ± {distr['mad']:.2g}"
        ),
    )
    for stat_ref_label, stat_value in stat_ref.items():
        ax.axvline(
            stat_value,
            color="orange",
            linestyle="--",
            label=(
                "From single refinement:"
                f" {stat_ref_label} = {match_sigfigs(stat_value, distr['stdev'])}"
            ),
        )
    ax.set_xlabel(f"Refined {label}")
    ax.set_ylabel(f"Initial {label}")
    ax.set_xlim(min_val - buffer, max_val + buffer)
    ax.set_ylim(min_val - buffer, max_val + buffer)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.7)
    ax.legend(title=f"n = {len(x)}")

    ax_histx.bar(
        hist["bins"][:-1],
        hist["counts"],
        width=numpy.diff(hist["bins"]),
        align="edge",
        alpha=0.7,
    )
    ax_histx.tick_params(axis="x", labelbottom=False)
    ax_histx.set_ylabel("Frequency")
    # plt.xlabel(xlabel)
    ax_histx.yaxis.set_major_locator(
        ticker.MaxNLocator(integer=True)
    )  # Ensure integer y-axis labels
    ax_histx.axvline(
        distr["mean"],
        color="blue",
        linestyle="--",
        label=(
            "Mean ± St.Dev. ="
            f" {match_sigfigs(distr['mean'], distr['stdev'])} ± {distr['stdev']:.2g}"
        ),
    )
    ax_histx.axvline(
        distr["median"],
        color="green",
        linestyle="--",
        label=(
            "Median ± MAD ="
            f" {match_sigfigs(distr['median'], distr['mad'])} ± {distr['mad']:.2g}"
        ),
    )
    for stat_ref_label, stat_value in stat_ref.items():
        ax_histx.axvline(
            stat_value,
            color="orange",
            linestyle="--",
            label=(
                "From single refinement:"
                f" {stat_ref_label} = {match_sigfigs(stat_value, distr['stdev'])}"
            ),
        )
    ax_histx.grid(axis="y", alpha=0.7)

    png_filename_base = filename_replace_char(f"scatter_histogram_{label}")
    if idx:
        png_filename_base = f"{prefix}group{idx}_bootstrap_{png_filename_base}"
    else:
        png_filename_base = f"{prefix}{png_filename_base}"
    if filtered:
        png_filename_base = f"{png_filename_base}_filtered"
    png_filename = f"{png_filename_base}.png"
    fig.savefig(png_filename)
    logging.info(f"Saved scatter plot with histogram to {png_filename}")
    plt.close(fig)

    return distr, distr_init, outliers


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
        distr, distr_init, llweight_outliers = scatter_plot_histogram(
            data_overall_dict[stat],
            data_overall_init_dict[stat],
            stat,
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
            distr_filtered, distr_init_filtered, _ = scatter_plot_histogram(
                data_overall_filtered_dict[stat],
                data_overall_init_filtered_dict[stat],
                stat,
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
