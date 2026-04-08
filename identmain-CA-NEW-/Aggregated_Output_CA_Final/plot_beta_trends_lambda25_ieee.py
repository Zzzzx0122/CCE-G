from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ieee_plot_helpers import (
    METHODS,
    METHOD_STYLES,
    configure_publication_style,
    load_results_data,
    get_networks,
    sanitize_name,
    compute_main_y_limits,
    style_main_axes,
    plot_styled_series,
    add_inner_legend,
    draw_zoom_inset,
    save_figure,
    build_method_legend_items,
    save_standalone_legend,
)


def plot_network_beta_trend(
    df: pd.DataFrame,
    network: str,
    lambda_val: float,
    output_dir: Path,
    *,
    show_legend: bool = False,
    legend_ncol: int = 3,
    add_inset: bool = True,
) -> None:
    subset = df[(df["Network"] == network) & np.isclose(df["Lambda"], lambda_val)].copy()
    if subset.empty:
        print(f"[Warning] No data for network={network}, lambda={lambda_val:.1f}. Skipped.")
        return

    subset = subset.sort_values("Beta")
    x = subset["Beta"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(4.20, 3.18))
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.165, top=0.975)

    all_y: List[float] = []
    legend_handles = []
    legend_labels = []
    inset_curves: List[Tuple[np.ndarray, dict, str]] = []

    for method in METHODS:
        if method not in subset.columns:
            continue
        y = subset[method].to_numpy(dtype=float)
        if y.size == 0 or np.all(~np.isfinite(y)):
            continue

        all_y.extend(y.tolist())
        style = METHOD_STYLES[method]
        line = plot_styled_series(
            ax,
            x,
            y,
            style,
            highlight=(method in {"CCE-G", "CCE-G++"}),
            marker_scale=1.0,
            zorder=4 if method == "CCE-G++" else (3 if method == "CCE-G" else 2),
        )
        legend_handles.append(line)
        legend_labels.append(method)
        inset_curves.append((y, style, method))

    if not all_y:
        plt.close(fig)
        return

    y0, y1 = compute_main_y_limits(all_y, min_margin=0.015, frac=0.10)
    ax.set_xlim(float(np.min(x)), float(np.max(x)))
    ax.set_ylim(y0, y1)

    ax.set_xlabel(r"$\beta/\beta_c$")
    ax.set_ylabel(r"Kendall's $\tau$")
    style_main_axes(ax)

    if show_legend and legend_handles:
        add_inner_legend(ax, legend_handles, legend_labels, ncol=legend_ncol, anchor=(0.014, 0.995), loc="upper left")
    if add_inset:
        draw_zoom_inset(ax, x, inset_curves, width="40%", height="38%", loc="lower right", zoom_points=4)

    out = output_dir / f"{sanitize_name(network)}_BetaTrend_Lambda_{str(lambda_val).replace('.', 'p')}_IEEE"
    save_figure(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate manuscript-style single-network beta-trend figures at a fixed lambda.")
    parser.add_argument("--input", type=str, default="All_Networks_Clean_Results.dat", help="Path to All_Networks_Clean_Results.dat")
    parser.add_argument("--output_dir", type=str, default="figures_ieee/beta_trends_lambda25", help="Directory for output figures")
    parser.add_argument("--lambda_val", type=float, default=2.5, help="Fixed lambda value to visualize")
    parser.add_argument("--include_uspower", action="store_true", help="Include USPowerGrid if present")
    parser.add_argument("--legend_mode", choices=["separate", "first", "all", "none"], default="separate", help="Legend placement mode (default: separate)")
    parser.add_argument("--legend_ncol", type=int, default=6, help="Legend column count. Default 6 for separate legend figure")
    parser.add_argument("--legend_filename", type=str, default="Legend_BetaTrend_Methods_IEEE", help="Base filename for standalone legend when legend_mode=separate")
    parser.add_argument("--no_inset", action="store_true", help="Disable inset zoom")
    args = parser.parse_args()

    configure_publication_style()
    df = load_results_data(args.input)
    networks = get_networks(df, exclude_uspower=not args.include_uspower)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(df)} rows from {args.input}")
    print(f"Generating fixed-lambda beta-trend figures at lambda={args.lambda_val:.1f} for {len(networks)} networks...")

    for idx, network in enumerate(networks):
        show_legend = args.legend_mode == "all" or (args.legend_mode == "first" and idx == 0)
        plot_network_beta_trend(
            df=df,
            network=network,
            lambda_val=args.lambda_val,
            output_dir=outdir,
            show_legend=show_legend,
            legend_ncol=max(1, int(args.legend_ncol)),
            add_inset=not args.no_inset,
        )
        print(f"  [OK] {network}")

    if args.legend_mode == "separate":
        handles, labels = build_method_legend_items()
        save_standalone_legend(
            outdir / args.legend_filename,
            handles,
            labels,
            ncol=max(1, int(args.legend_ncol)),
            width=7.9,
            legend_fontsize=15.5,
        )
        print(f"  [OK] standalone legend: {(outdir / args.legend_filename).with_suffix('.png').name}")

    print(f"Done. Figures saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
