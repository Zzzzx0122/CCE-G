
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, MultipleLocator, FormatStrFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


METHODS: List[str] = [
    "DC", "KS", "CC", "EC", "DCGM", "GGC", "EHCC",
    "DC+", "DCGM+", "DCGM++", "CCE-G", "CCE-G++"
]

NETWORK_ORDER: List[str] = [
    "Jazz", "Email", "Euroroad", "Blogs",
    "Power", "Router", "PG", "Minnesota",
    "OpenFlights", "1138_bus", "USPowerGrid"
]

LAMBDA_ORDER: List[float] = [0.5, 1.5, 2.5, 3.5, 4.5]

# Softened, print-friendly palette. Proposed methods remain slightly more prominent.
METHOD_STYLES: Dict[str, Dict[str, object]] = {
    # Baselines: brighter and slightly more vivid colors for clearer separation.
    # Proposed methods CCE-G and CCE-G++ keep their established themes unchanged.
    "DC":      {"color": "#2C7FB8", "marker": "o", "ls": "-",                          "lw": 1.00, "mfc": "white"},
    "KS":      {"color": "#F28E00", "marker": "s", "ls": (0, (4.0, 1.6)),                "lw": 1.00, "mfc": "white"},
    "CC":      {"color": "#33A02C", "marker": "^", "ls": (0, (1.2, 1.2)),                "lw": 1.00, "mfc": "white"},
    "EC":      {"color": "#E7298A", "marker": "D", "ls": (0, (5.0, 1.6, 1.1, 1.6)),     "lw": 1.00, "mfc": "white"},
    "DCGM":    {"color": "#17BECF", "marker": "v", "ls": "-",                          "lw": 1.00, "mfc": "white"},
    "GGC":     {"color": "#C9A227", "marker": ">", "ls": (0, (3.6, 1.4)),                "lw": 1.00, "mfc": "white"},
    "EHCC":    {"color": "#8E63CE", "marker": "<", "ls": (0, (1.0, 1.0)),                "lw": 1.00, "mfc": "white"},
    "DC+":     {"color": "#A65628", "marker": "P", "ls": "-",                          "lw": 1.02, "mfc": "white"},
    "DCGM+":   {"color": "#4D4D4D", "marker": "X", "ls": (0, (4.2, 1.5)),                "lw": 1.02, "mfc": "white"},
    "DCGM++":  {"color": "#7A4DCC", "marker": "h", "ls": (0, (1.3, 1.2, 3.0, 1.2)),     "lw": 1.02, "mfc": "white"},
    "CCE-G":   {"color": "#C44E52", "marker": "*", "ls": "-",                          "lw": 1.28, "mfc": "#C44E52"},
    "CCE-G++": {"color": "#111111", "marker": "o", "ls": "-",                          "lw": 1.40, "mfc": "white"},
}

LAMBDA_STYLES: Dict[float, Dict[str, object]] = {
    0.5: {"color": "#4E79A7", "marker": "s", "ls": (0, (4.0, 1.6)),                "lw": 1.02, "mfc": "white"},
    1.5: {"color": "#59A14F", "marker": "^", "ls": (0, (1.2, 1.2)),                "lw": 1.02, "mfc": "white"},
    2.5: {"color": "#111111", "marker": "o", "ls": "-",                          "lw": 1.40, "mfc": "white"},
    3.5: {"color": "#C44E52", "marker": "D", "ls": (0, (5.0, 1.6, 1.1, 1.6)),     "lw": 1.08, "mfc": "white"},
    4.5: {"color": "#76B7B2", "marker": "P", "ls": (0, (3.6, 1.4)),                "lw": 1.02, "mfc": "white"},
}


def configure_publication_style() -> None:
    """Use a compact, journal-like visual style."""
    plt.style.use("default")
    plt.rcParams.update({
        "figure.dpi": 200,
        "savefig.dpi": 600,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 20.0,
        "axes.labelsize": 24.0,
        "axes.titlesize": 24.0,
        "xtick.labelsize": 21.0,
        "ytick.labelsize": 21.0,
        "legend.fontsize": 15.5,
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def _resolve_input_path(input_file: str | Path) -> Path:
    path = Path(input_file).expanduser()
    if path.is_absolute() and path.exists():
        return path

    candidates = [path]
    if not path.is_absolute():
        candidates.append(Path.cwd() / path)
        candidates.append(Path(__file__).resolve().parent / path)

    for cand in candidates:
        if cand.exists():
            return cand.resolve()

    raise FileNotFoundError(
        f"Input file not found: {input_file}\n"
        f"Current working directory: {Path.cwd()}\n"
        f"Suggested fix: put All_Networks_Clean_Results.dat in the same folder as the script, "
        f"or pass --input with its full path."
    )


def load_results_data(input_file: str | Path) -> pd.DataFrame:
    input_path = _resolve_input_path(input_file)

    data = []
    current_lambda = None
    current_network = None
    columns = None

    with input_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("Beta"):
                columns = line.split()
                continue

            if line.startswith("#"):
                tokens = (
                    line.replace("#", " ")
                    .replace("=", " ")
                    .replace(":", " ")
                    .replace("(", " ")
                    .replace(")", " ")
                    .replace("<", " ")
                    .replace(">", " ")
                    .split()
                )
                if "lambda" in tokens:
                    try:
                        idx = tokens.index("lambda")
                        current_lambda = float(tokens[idx + 1])
                    except (ValueError, IndexError):
                        pass
                if "Network" in tokens:
                    try:
                        current_network = tokens[tokens.index("Network") + 1]
                    except (ValueError, IndexError):
                        pass
                continue

            if columns and (line[0].isdigit() or line.startswith(".")):
                parts = line.split()
                if len(parts) < len(columns):
                    continue
                try:
                    values = [float(v) for v in parts[: len(columns)]]
                except ValueError:
                    continue
                row = dict(zip(columns, values))
                row["Lambda"] = current_lambda
                row["Network"] = current_network
                data.append(row)

    df = pd.DataFrame(data)
    if df.empty:
        raise ValueError("No valid data were parsed from the input file.")
    return df


def get_networks(df: pd.DataFrame, exclude_uspower: bool = True) -> List[str]:
    available = set(df["Network"].dropna().unique().tolist())
    order: List[str] = []
    for net in NETWORK_ORDER:
        if net in available and not (exclude_uspower and net == "USPowerGrid"):
            order.append(net)
    for net in sorted(available):
        if net not in order and not (exclude_uspower and net == "USPowerGrid"):
            order.append(net)
    return order


def sanitize_name(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_").replace(" ", "_")


def panel_title(network: str, ordered_networks: Sequence[str]) -> str:
    try:
        idx = list(ordered_networks).index(network)
        prefix = chr(ord("a") + idx)
        return f"({prefix}) {network}"
    except ValueError:
        return network


def compute_main_y_limits(values: Sequence[float], min_margin: float = 0.015, frac: float = 0.10) -> Tuple[float, float]:
    vals = np.asarray(list(values), dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    span = vmax - vmin
    pad = max(min_margin, frac * span if span > 0 else 0.02)
    return vmin - pad, vmax + pad


def style_main_axes(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(0.82)
        spine.set_color("black")
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True, length=4.2, width=0.82, pad=2.8)
    ax.tick_params(axis="both", which="minor", direction="in", top=True, right=True, length=2.5, width=0.68)
    ax.grid(False)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def plot_styled_series(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    style: Dict[str, object],
    *,
    highlight: bool = False,
    marker_scale: float = 1.0,
    zorder: int = 2,
):
    lw = float(style["lw"]) + (0.12 if highlight else 0.06)
    ms = (5.7 if highlight else 5.1) * float(marker_scale)
    mecw = 1.05 if highlight else 0.95
    line, = ax.plot(
        x,
        y,
        color=str(style["color"]),
        linestyle=style["ls"],
        marker=str(style["marker"]),
        linewidth=lw,
        markersize=ms,
        markerfacecolor=str(style.get("mfc", "white")),
        markeredgecolor=str(style["color"]),
        markeredgewidth=mecw,
        solid_capstyle="round",
        solid_joinstyle="round",
        dash_capstyle="round",
        dash_joinstyle="round",
        alpha=0.99,
        zorder=zorder,
    )
    line.set_path_effects([
        pe.Stroke(linewidth=lw + 1.25, foreground="white", alpha=0.90),
        pe.Normal(),
    ])
    return line


def add_inner_legend(
    ax: plt.Axes,
    handles,
    labels,
    ncol: int = 3,
    anchor: Tuple[float, float] = (0.015, 0.995),
    loc: str = "upper left",
) -> None:
    legend = ax.legend(
        handles,
        labels,
        loc=loc,
        bbox_to_anchor=anchor,
        ncol=ncol,
        frameon=True,
        fancybox=False,
        framealpha=0.96,
        edgecolor="black",
        facecolor="white",
        borderpad=0.26,
        handlelength=1.85,
        handletextpad=0.44,
        columnspacing=0.80,
        labelspacing=0.24,
        borderaxespad=0.06,
        fontsize=15.5,
    )
    legend.get_frame().set_linewidth(0.78)


def _legend_handle_from_style(style: Dict[str, object], *, highlight: bool = False) -> Line2D:
    lw = float(style["lw"]) + (0.12 if highlight else 0.06)
    ms = 8.0 if highlight else 7.2
    mecw = 1.05 if highlight else 0.95
    return Line2D(
        [0], [0],
        color=str(style["color"]),
        linestyle=style["ls"],
        marker=str(style["marker"]),
        linewidth=lw,
        markersize=ms,
        markerfacecolor=str(style.get("mfc", "white")),
        markeredgecolor=str(style["color"]),
        markeredgewidth=mecw,
        solid_capstyle="round",
        solid_joinstyle="round",
        dash_capstyle="round",
        dash_joinstyle="round",
    )


def build_method_legend_items() -> Tuple[List[Line2D], List[str]]:
    handles: List[Line2D] = []
    labels: List[str] = []
    for method in METHODS:
        if method not in METHOD_STYLES:
            continue
        handles.append(_legend_handle_from_style(METHOD_STYLES[method], highlight=(method in {"CCE-G", "CCE-G++"})))
        labels.append(method)
    return handles, labels


def build_lambda_legend_items() -> Tuple[List[Line2D], List[str]]:
    handles: List[Line2D] = []
    labels: List[str] = []
    for lam in LAMBDA_ORDER:
        if lam not in LAMBDA_STYLES:
            continue
        handles.append(_legend_handle_from_style(LAMBDA_STYLES[lam], highlight=abs(float(lam) - 2.5) < 1e-12))
        labels.append(rf"$\lambda={float(lam):.1f}$")
    return handles, labels


def save_standalone_legend(
    output_base: Path,
    handles,
    labels,
    *,
    ncol: int = 4,
    width: float | None = None,
    legend_fontsize: float = 15.5,
) -> None:
    n_items = max(1, len(labels))
    ncol = max(1, min(int(ncol), n_items))
    nrow = int(math.ceil(n_items / ncol))
    if width is None:
        width = max(6.2, 1.55 * ncol + 0.25)
    height = max(0.78, 0.50 * nrow + 0.18)

    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    legend = ax.legend(
        handles,
        labels,
        loc="center",
        ncol=ncol,
        frameon=True,
        fancybox=False,
        framealpha=0.98,
        edgecolor="black",
        facecolor="white",
        borderpad=0.30,
        handlelength=1.90,
        handletextpad=0.46,
        columnspacing=0.95,
        labelspacing=0.28,
        borderaxespad=0.08,
        fontsize=legend_fontsize,
    )
    legend.get_frame().set_linewidth(0.78)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


def add_metric_box(
    ax: plt.Axes,
    text: str,
    xy: Tuple[float, float] = (0.972, 0.968),
    ha: str = "right",
) -> None:
    ax.text(
        xy[0],
        xy[1],
        text,
        transform=ax.transAxes,
        ha=ha,
        va="top",
        fontsize=17.0,
        bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="black", linewidth=0.8),
    )


def _choose_zoom_points(x: np.ndarray, curves: Sequence[Tuple[np.ndarray, Dict[str, object], str]], default_zoom_points: int) -> int:
    """Prefer a narrower tail window when it keeps most of the inter-curve separation."""
    max_points = min(int(x.size), max(4, int(default_zoom_points) + 1))
    candidates = list(range(3, max_points + 1))
    if not candidates:
        return min(int(x.size), 3)

    spans: Dict[int, float] = {}
    for k in candidates:
        mask = np.arange(x.size) >= x.size - k
        vals: List[float] = []
        for y, _, _ in curves:
            vals.extend(np.asarray(y, dtype=float)[mask].tolist())
        spans[k] = float(max(vals) - min(vals)) if vals else 0.0

    max_span = max(spans.values()) if spans else 0.0
    if max_span <= 0.0:
        return min(candidates)

    good = [k for k in candidates if spans[k] >= 0.62 * max_span]
    return min(good) if good else max(spans, key=spans.get)


def draw_zoom_inset(
    ax: plt.Axes,
    x: np.ndarray,
    curves: Sequence[Tuple[np.ndarray, Dict[str, object], str]],
    width: str = "42%",
    height: str = "40%",
    loc: str = "lower right",
    zoom_points: int = 4,
) -> None:
    if x.size < 3 or not curves:
        return

    zoom_points = _choose_zoom_points(x, curves, default_zoom_points=zoom_points)
    x0 = float(x[-zoom_points])
    x1 = float(x[-1])

    tail_values: List[float] = []
    for y, _, _ in curves:
        mask = x >= x0 - 1e-12
        tail_values.extend(np.asarray(y, dtype=float)[mask].tolist())

    if not tail_values:
        return

    y_min = float(min(tail_values))
    y_max = float(max(tail_values))
    span = y_max - y_min
    scale = max(abs(y_min), abs(y_max), 1.0)

    if span > 0:
        pad = max(span * 0.08, scale * 6e-5)
    else:
        pad = scale * 3e-4

    # For very small differences, slightly enlarge the inset itself.
    if span < 0.006:
        width, height = "44%", "42%"
    if span < 0.0025:
        width, height = "46%", "44%"
    if span < 0.0012:
        width, height = "48%", "46%"

    # Lift the inset upward to avoid overlap between inset x tick labels and the
    # main x-axis tick labels. This addresses the lower-right overlap directly.
    axins = inset_axes(
        ax,
        width=width,
        height=height,
        loc=loc,
        bbox_to_anchor=(0.0, 0.082, 1.0, 1.0),
        bbox_transform=ax.transAxes,
        borderpad=0.52,
    )
    axins.set_zorder(10)
    axins.patch.set_facecolor("white")
    axins.patch.set_alpha(1.0)

    for y, style, label in curves:
        highlight = label in {"CCE-G", "CCE-G++", r"$\lambda=2.5$"}
        plot_styled_series(axins, x, y, style, highlight=highlight, marker_scale=0.70, zorder=3 if highlight else 2)

    axins.set_xlim(x0, x1)
    axins.set_ylim(y_min - pad, y_max + pad)

    for spine in axins.spines.values():
        spine.set_linewidth(0.72)
        spine.set_color("black")

    axins.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=True,
        right=True,
        length=2.7,
        width=0.68,
        labelsize=13.5,
        pad=0.85,
    )
    axins.tick_params(axis="both", which="minor", direction="in", top=True, right=True, length=1.55, width=0.56)
    axins.grid(False)
    axins.xaxis.set_major_locator(MaxNLocator(nbins=3))
    axins.xaxis.set_minor_locator(AutoMinorLocator(2))
    axins.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axins.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axins.yaxis.set_minor_locator(AutoMinorLocator(2))


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
