"""Empirical-validation panels: forecast vs measured MAE/JEPA pretraining time on H200s.

Same style as vis.plot_data_parameter_scaling: the forecast rows (MFU 0.1/0.3/0.6) render as a band
with a dashed MFU 0.3 median line, the measured runs as a solid line in the darker hue.

Run from scaling/: python emp_panels.py --outdir ../scaling/data/empirical_validation
"""
import warnings

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use('Agg')

import logging
import profile
import sys
import time
from pathlib import Path

import cli
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

import recompute
from vis import days_to_formatter

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

GPU = "H200"  # forecast on the GPU of the measured runs

# the manuscript's validation figure used this JEPA-g predictor (forecast.JEPA_CONFIGS has mlp 2234)
PREDICTORS = {"g": {"layers": 12, "heads": 12, "embedding": 512, "mlp": 2048}}

# measured on Janelia H200s (8xH200 runs, utilization.csv): parameters, GPU-days per epoch over 1e5 cubes
MEASURED = {
    ("JEPA", 3, "B"): (94685000, 0.009193),
    ("JEPA", 3, "H"): (645000000, 0.017669),
    ("JEPA", 3, "L"): (314070000, 0.011511),
    ("JEPA", 3, "g"): (1024999999, 0.060370),
    ("MAE", 3, "B"): (99950000, 0.010404),
    ("MAE", 3, "H"): (648830000, 0.016331),
    ("MAE", 3, "L"): (319330000, 0.012581),
    ("MAE", 3, "g"): (1030000000, 0.036193),
    ("JEPA", 4, "B"): (113560000, 0.091864),
    ("JEPA", 4, "H"): (675000000, 0.166063),
    ("JEPA", 4, "L"): (339235000, 0.105969),
    ("JEPA", 4, "g"): (1060000000, 0.453831),
    ("MAE", 4, "B"): (125140000, 0.106542),
    ("MAE", 4, "H"): (686610000, 0.142173),
    ("MAE", 4, "L"): (350810000, 0.121756),
    ("MAE", 4, "g"): (1070000000, 0.216904),
}


def parse_args(args):
    parser = cli.argparser()

    parser.add_argument(
        "--outdir", default="../scaling/data/empirical_validation", type=Path, help='path to save plots'
    )

    return parser.parse_known_args(args)[0]


def lighten(color, f=0.55):
    r, g, b = mcolors.to_rgb(color)
    return r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f


def plot_panel(family, dim, savepath, mfus=(0.1, 0.3, 0.6)):
    plt.style.use("default")
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "axes.autolimit_mode": "round_numbers",
    })
    fig, ax = plt.subplots(figsize=(8, 8))

    if family == "MAE":
        training_flops, params = recompute.mae_training_flops, recompute.mae_params
    else:
        training_flops = lambda v, dim: recompute.jepa_training_flops(v, dim, PREDICTORS.get(v))
        params = lambda v: recompute.jepa_params(v, PREDICTORS.get(v))

    rows = []
    for v in ("B", "L", "H", "g"):
        for mfu in mfus:
            seconds = profile.compute_time(flops=training_flops(v, dim), gpu=GPU, unit="seconds", mfu=mfu)
            rows.append({"series": "forecast", "class": v, "mfu": mfu, "parameters": params(v), "days": 1e5 * seconds / 86400})

        p, days = MEASURED[(family, dim, v)]
        rows.append({"series": "measured", "class": v, "mfu": 0.5, "parameters": p, "days": days})

    df = pd.DataFrame(rows)
    for scale, dataset_size in ((1, 100000), (10, 1000000), (100, 10000000), (1000, 100000000)):
        df[f"training_gpu_days_per_epoch_{dataset_size}"] = df["days"] * scale

    color = sns.color_palette("muted")[0 if family == "MAE" else 1]
    palette = {"forecast": lighten(color), "measured": color}
    y = "training_gpu_days_per_epoch_100000"
    ys = [y, "training_gpu_days_per_epoch_1000000", "training_gpu_days_per_epoch_10000000", "training_gpu_days_per_epoch_100000000"]
    ylabels = [f"Self-supervised pretraining {GPU} time per epoch", "1M", "10M", "100M"]

    for ii, (yy, ylabel, offset) in enumerate(zip(ys, ylabels, [0, 0, 0.125, 0.25])):
        axis = ax if ii == 0 else ax.twinx()
        if ii > 1:
            axis.spines["right"].set_position(("axes", 1 + offset))

        g = sns.lineplot(
            data=df,
            x="parameters",
            y=yy,
            hue="series",
            hue_order=["forecast", "measured"],
            estimator=np.median,  # median of the 3 forecast rows == the MFU 0.3 curve
            errorbar=("pi", 100),
            style="series",
            style_order=["forecast", "measured"],
            dashes={"forecast": (4, 2), "measured": ""},
            markers={"forecast": "o", "measured": "o"},
            ax=axis,
            legend=True,
            palette=palette,
            markeredgecolor="dimgrey",
            markeredgewidth=0.5,
        )

        axis.patch.set_visible(False)
        plt.setp(axis.spines.values(), visible=False)
        axis.spines["right"].set_visible(True)
        axis.spines["left"].set_visible(True)
        axis.spines["bottom"].set_visible(True)
        axis.set_ylabel(ylabel)
        if ii != 0:
            axis.yaxis.set_label_coords(1 + offset, 1.07)

        axis.set_yscale("log")
        handles, _ = g.get_legend_handles_labels()
        axis.legend(handles, ["Forecast MFU(0.3)", "Measured (Janelia H200s)"], loc="upper left", ncol=1, title="", frameon=False)

        formatter = ticker.FuncFormatter(days_to_formatter)
        axis.yaxis.set_major_formatter(formatter)
        axis.yaxis.set_minor_formatter(formatter)
        axis.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=[0.25, 0.5]))

        # keep the twin axes aligned with the main axis
        if ii == 0:
            main_ylim = axis.get_ylim()
        else:
            axis.set_ylim(main_ylim[0] * 10 ** ii, main_ylim[1] * 10 ** ii)

    ax.annotate("100K", xy=(0, 1.03), xycoords="axes fraction", clip_on=False, ha="center", rotation=90)

    # label the band edges with their MFUs at the right end of the band
    largest = df[(df["series"] == "forecast") & (df["class"] == "g")]
    for mfu in mfus:
        ax.annotate(
            f"MFU {mfu}",
            (largest["parameters"].iloc[0] * 1.06, largest.loc[largest["mfu"] == mfu, y].iloc[0]),
            color="dimgrey",
            fontsize=10,
            ha="left",
            va="center",
        )

    measured = df[df["series"] == "measured"]
    for line in range(measured.shape[0]):
        xx = measured["parameters"].iloc[line]
        yy = measured[y].iloc[line]
        ax.annotate(measured["class"].iloc[line], (xx, yy), xytext=(xx, yy - yy * 0.15), arrowprops=dict(alpha=0))

    ax.grid(True, which="major", axis="both", lw=0.05, ls="-", zorder=0)
    ax.grid(True, which="minor", axis="both", lw=0.01, ls="-", zorder=0)
    ax.set_xlabel("Trainable parameters")
    ax.set_xscale("log")
    ax.set_xlim(6e7, 2e9)
    ax.set_title(f"{family} {'3D+C' if dim == 3 else '4D+C'}")

    plt.subplots_adjust(top=0.9, bottom=0.1, left=0.1, right=0.9, hspace=0.35, wspace=0.1)
    plt.savefig(savepath, bbox_inches="tight", dpi=300, pad_inches=0.25)
    plt.close(fig)
    logger.info(f"Saved {savepath}")


def main(args=None):
    timeit = time.time()
    args = parse_args(args)
    logger.info(args)

    args.outdir.mkdir(parents=True, exist_ok=True)
    logging.getLogger("profile").setLevel(logging.WARNING)

    for family in ("MAE", "JEPA"):
        for dim in (3, 4):
            plot_panel(family, dim, args.outdir / f"emp_{family.lower()}_{dim}d.pdf", )

    logger.info(f"Total time elapsed: {time.time() - timeit:.2f} sec.")


if __name__ == "__main__":
    main()
