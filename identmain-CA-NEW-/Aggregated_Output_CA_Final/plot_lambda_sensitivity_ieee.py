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
    LAMBDA_ORDER,
    LAMBDA_STYLES,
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
    build_lambda_legend_items,
    save_standalone_legend,
)


def plot_network_lambda_sensitivity(
    df: pd.DataFrame,
    network: str,
    target_metric: str,
    output_dir: Path,
    *,
    show_legend: bool = False,
    legend_ncol: int = 2,
    add_inset: bool = True,
) -> None:
    df_network = df[df["Network"] == network].copy()
    if df_network.empty:
        print(f"[Warning] No data for network={network}. Skipped.")
        return

    fig, ax = plt.subplots(figsize=(4.15, 3.12))
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.165, top=0.975)

    all_y: List[float] = []
    x_reference: np.ndarray | None = None
    legend_handles = []
    legend_labels = []
    inset_curves: List[Tuple[np.ndarray, dict, str]] = []

    for lam in LAMBDA_ORDER:
        subset = df_network[np.isclose(df_network["Lambda"], lam)].sort_values("Beta")
        if subset.empty or target_metric not in subset.columns:
            continue

        x = subset["Beta"].to_numpy(dtype=float)
        y = subset[target_metric].to_numpy(dtype=float)
        if y.size == 0 or np.all(~np.isfinite(y)):
            continue

        x_reference = x if x_reference is None else x_reference
        all_y.extend(y.tolist())

        style = LAMBDA_STYLES[float(lam)]
        line = plot_styled_series(
            ax,
            x,
            y,
            style,
            highlight=abs(float(lam) - 2.5) < 1e-12,
            marker_scale=1.0,
            zorder=4 if abs(float(lam) - 2.5) < 1e-12 else 2,
        )
        label = rf"$\lambda={float(lam):.1f}$"
        legend_handles.append(line)
        legend_labels.append(label)
        inset_curves.append((y, style, label))

    if x_reference is None or not all_y:
        plt.close(fig)
        print(f"[Warning] No valid curves for network={network}, metric={target_metric}. Skipped.")
        return

    y0, y1 = compute_main_y_limits(all_y, min_margin=0.012, frac=0.10)
    ax.set_xlim(float(np.min(x_reference)), float(np.max(x_reference)))
    ax.set_ylim(y0, y1)

    ax.set_xlabel(r"$\beta/\beta_c$")
    ax.set_ylabel(r"Kendall's $\tau$")
    style_main_axes(ax)

    if show_legend and legend_handles:
        add_inner_legend(ax, legend_handles, legend_labels, ncol=legend_ncol, anchor=(0.014, 0.995), loc="upper left")
    if add_inset:
        draw_zoom_inset(ax, x_reference, inset_curves, width="39%", height="37%", loc="lower right", zoom_points=4)

    metric_safe = target_metric.replace("+", "plus")
    out = output_dir / f"{sanitize_name(network)}_LambdaSensitivity_{metric_safe}_IEEE"
    save_figure(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate manuscript-style single-network lambda-sensitivity figures.")
    parser.add_argument("--input", type=str, default="All_Networks_Clean_Results.dat", help="Path to All_Networks_Clean_Results.dat")
    parser.add_argument("--output_dir", type=str, default="figures_ieee/lambda_sensitivity", help="Directory for output figures")
    parser.add_argument("--target_metric", type=str, default="CCE-G++", help="Metric to visualize across lambda values")
    parser.add_argument("--include_uspower", action="store_true", help="Include USPowerGrid if present")
    parser.add_argument("--legend_mode", choices=["separate", "first", "all", "none"], default="separate", help="Legend placement mode (default: separate)")
    parser.add_argument("--legend_ncol", type=int, default=5, help="Legend column count. Default 5 for separate legend figure")
    parser.add_argument("--legend_filename", type=str, default="Legend_LambdaSensitivity_IEEE", help="Base filename for standalone legend when legend_mode=separate")
    parser.add_argument("--no_inset", action="store_true", help="Disable inset zoom")
    args = parser.parse_args()

    configure_publication_style()
    df = load_results_data(args.input)
    networks = get_networks(df, exclude_uspower=not args.include_uspower)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.target_metric not in df.columns:
        raise ValueError(f"target_metric='{args.target_metric}' is not a valid column. Available columns: {', '.join(df.columns)}")

    print(f"Loaded {len(df)} rows from {args.input}")
    print(f"Generating lambda-sensitivity figures for metric={args.target_metric} across {len(networks)} networks...")

    for idx, network in enumerate(networks):
        show_legend = args.legend_mode == "all" or (args.legend_mode == "first" and idx == 0)
        plot_network_lambda_sensitivity(
            df=df,
            network=network,
            target_metric=args.target_metric,
            output_dir=outdir,
            show_legend=show_legend,
            legend_ncol=max(1, int(args.legend_ncol)),
            add_inset=not args.no_inset,
        )
        print(f"  [OK] {network}")

    if args.legend_mode == "separate":
        handles, labels = build_lambda_legend_items()
        save_standalone_legend(
            outdir / args.legend_filename,
            handles,
            labels,
            ncol=max(1, int(args.legend_ncol)),
            width=6.6,
            legend_fontsize=15.5,
        )
        print(f"  [OK] standalone legend: {(outdir / args.legend_filename).with_suffix('.png').name}")

    print(f"Done. Figures saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
