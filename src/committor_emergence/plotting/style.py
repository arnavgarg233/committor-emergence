"""Figure sizes, colours and fonts."""

from __future__ import annotations

# figure widths in inches
TEXT_WIDTH_IN = 6.75
COLUMN_WIDTH_IN = 3.25

MIN_TEXT_PT = 7
MAX_LABEL_PT = 9

# Okabe-Ito, colour-vision-deficiency safe.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

# Fixed semantic colours so the same object never changes colour between panels.
SEMANTIC = {
    "acquirer": OKABE_ITO["blue"],
    "non_acquirer": OKABE_ITO["vermillion"],
    "committor": OKABE_ITO["blue"],
    "loss": OKABE_ITO["orange"],
    "steered": OKABE_ITO["green"],
    "control": OKABE_ITO["vermillion"],
    "natural": OKABE_ITO["black"],
    "prediction": OKABE_ITO["purple"],
    "null": "#8C8C8C",
    "grid": "#DDDDDD",
}

RC_PARAMS = {
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.hashsalt": "committor-emergence",
}

# Static metadata keeps repeated PDF builds byte comparable.
PDF_METADATA = {
    "Title": "Committor Emergence evidence figure",
    "Author": "Anonymous",
    "Subject": "Finite-horizon training committor evidence",
    "Producer": "matplotlib",
    "CreationDate": None,
    "ModDate": None,
}

RANDOM_SEED = 20260802


def apply_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(RC_PARAMS)


def panel_label(axis, letter: str) -> None:
    axis.text(
        -0.16,
        1.06,
        letter,
        transform=axis.transAxes,
        fontsize=MAX_LABEL_PT,
        fontweight="bold",
        va="bottom",
        ha="left",
    )
