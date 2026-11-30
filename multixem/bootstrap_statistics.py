from __future__ import annotations

import os
import json
import logging
import numpy
import pandas
from .graphical_reports import scatter_plot_histogram
from .tools import filename_replace_char, json_numpy_converter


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
