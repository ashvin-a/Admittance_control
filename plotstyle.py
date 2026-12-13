"""Shared matplotlib style for the report figures (sized for an IEEE column)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W = 3.45      # IEEE single-column width (in)
PAGE_W = 7.16     # IEEE two-column width (in)

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#2e9e5b"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.titlelocation": "left", "figure.dpi": 150, "savefig.dpi": 300,
    "mathtext.fontset": "cm",
})


def save(fig, name):
    """Write figures/<name>.pdf (used by main.tex) and figures/<name>.png (preview)."""
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"figures/{name}.png", bbox_inches="tight", pad_inches=0.02)
