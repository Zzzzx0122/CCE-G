#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# Backend and global plot style
matplotlib.use('Agg')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 2.0

UNIFIED_LW = 3.5
UNIFIED_MS = 10

MODERN_COLORS = ['#1F77B4', '#E31A1C', '#33A02C', '#FF7F00', '#6A3D9A',
                 '#B15928', '#F781BF', '#999999', '#4DAF4A', '#000000']
MARKERS_POOL = ['o', 's', '^', 'D', 'v', 'p', '*', 'h', 'H', 'd']

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


# Parse .dat result file into DataFrame
def load_results_data(input_file):
    data = []
    current_lambda, current_network, columns = None, None, None

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Header line
            if line.startswith("Beta"):
                columns = line.split()
                continue

            # Metadata: extract lambda and network name
            if line.startswith("#"):
                tokens = line.replace("#", "").replace("=", " ").replace(":", " ") \
                             .replace("(", " ").replace(")", " ").split()
                if "lambda" in tokens:
                    try:
                        idx = tokens.index("lambda")
                        val_str = tokens[idx + 1].replace("<", "").replace(">", "")
                        current_lambda = float(val_str)
                    except:
                        pass
                if "Network" in tokens:
                    try:
                        current_network = tokens[tokens.index("Network") + 1]
                    except:
                        pass
                continue

            # Data rows
            if (line[0].isdigit() or line.startswith('.')) and columns:
                parts = line.split()
                if len(parts) >= len(columns):
                    try:
                        vals = [float(p) for p in parts[:len(columns)]]
                        row = dict(zip(columns, vals))
                        row['Lambda'] = current_lambda
                        row['Network'] = current_network
                        data.append(row)
                    except ValueError:
                        continue

    return pd.DataFrame(data)


# Lambda sensitivity: one plot per network + legend
def plot_lambda_sensitivity(df, output_dir, target_metric='CCE-G++'):
    os.makedirs(output_dir, exist_ok=True)

    unique_lambdas = sorted(df['Lambda'].dropna().unique())
    color_map = {lam: MODERN_COLORS[i % len(MODERN_COLORS)] for i, lam in enumerate(unique_lambdas)}
    marker_map = {lam: MARKERS_POOL[i % len(MARKERS_POOL)] for i, lam in enumerate(unique_lambdas)}

    networks = [n for n in df['Network'].dropna().unique() if n != 'USPowerGrid']

    print(f"Plotting lambda sensitivity for {len(networks)} networks...")

    for net in networks:
        print(f"  - {net}")
        net_data = df[df['Network'] == net]

        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_axes([0.15, 0.15, 0.75, 0.65])
        y_values_all = []

        for lam in unique_lambdas:
            subset = net_data[net_data['Lambda'] == lam].sort_values('Beta')
            if subset.empty:
                continue

            ax.plot(subset['Beta'], subset[target_metric],
                    color=color_map[lam],
                    marker=marker_map[lam],
                    label=f"$\\lambda={lam}$",
                    markersize=UNIFIED_MS,
                    linewidth=UNIFIED_LW,
                    linestyle='-',
                    alpha=0.9,
                    markeredgecolor='white',
                    markeredgewidth=1.0)
            y_values_all.extend(subset[target_metric].values)

        ax.set_title("")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis='both', labelsize=22)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')

        ax.text(-0.02, 1.08, r'($\tau$)', transform=ax.transAxes,
                fontsize=24, fontweight='bold', va='bottom', ha='right')
        ax.text(1.0, -0.12, r'($\beta / \beta_c$)', transform=ax.transAxes,
                fontsize=24, fontweight='bold', va='top', ha='center')
        ax.grid(True, axis='y', linestyle='--', alpha=0.5, linewidth=1.5)

        # Dynamic Y-axis range
        if y_values_all:
            y_min, y_max = min(y_values_all), max(y_values_all)
            margin = (y_max - y_min) * 0.1 if y_max != y_min else 0.05
            if margin == 0:
                margin = 0.05
            ax.set_ylim(y_min - margin, y_max + margin)

        save_path = os.path.join(output_dir, f"{net}_Lambda_Comparison.png")
        plt.savefig(save_path, dpi=300)
        plt.close()

    # Legend figure
    print("  - Legend")
    fig_leg = plt.figure(figsize=(9, 7))
    ax_leg = fig_leg.add_axes([0.15, 0.15, 0.75, 0.65])

    for lam in unique_lambdas:
        ax_leg.plot([], [],
                    color=color_map[lam],
                    marker=marker_map[lam],
                    label=f"$\\lambda={lam}$",
                    linewidth=UNIFIED_LW,
                    markersize=UNIFIED_MS,
                    markeredgecolor='white',
                    markeredgewidth=1.0)

    ax_leg.axis('off')
    legend = ax_leg.legend(loc='center', ncol=3, fontsize=22,
                           frameon=True, edgecolor='#333333',
                           borderpad=2.0, labelspacing=1.5,
                           columnspacing=2.0, handletextpad=0.8)
    legend.get_frame().set_linewidth(2.0)

    plt.savefig(os.path.join(output_dir, "Legend_Matrix_Reference.png"), dpi=300)
    plt.close()

    print(f"Lambda sensitivity plots saved to: {output_dir}")


# Bar chart: average tau per method across networks
def plot_performance_comparison(df, output_dir, lambda_val=2.5):
    os.makedirs(output_dir, exist_ok=True)

    # Select closest lambda if exact not available
    available_lambdas = sorted(df['Lambda'].dropna().unique())
    if lambda_val not in available_lambdas:
        closest = min(available_lambdas, key=lambda x: abs(x - lambda_val))
        print(f"Warning: Lambda={lambda_val} not found, using closest Lambda={closest}")
        lambda_val = closest
    df_lambda = df[df['Lambda'] == lambda_val]

    metrics = ['DC', 'KS', 'CC', 'EC', 'DCGM', 'GGC', 'EHCC',
               'DC+', 'DCGM+', 'DCGM++', 'CCE-G', 'CCE-G++']
    networks = [n for n in df_lambda['Network'].dropna().unique() if n != 'USPowerGrid']

    avg_data = []
    for net in networks:
        net_data = df_lambda[df_lambda['Network'] == net]
        row = {'Network': net}
        for metric in metrics:
            if metric in net_data.columns:
                row[metric] = net_data[metric].mean()
        avg_data.append(row)

    df_avg = pd.DataFrame(avg_data)

    x = np.arange(len(networks))
    width = 0.07

    metrics = [m for m in metrics if m in df_avg.columns]
    n_methods = len(metrics)

    if n_methods == 0:
        print("Warning: no metric data available, skipping comparison plot")
        return

    fig = plt.figure(figsize=(16, 8))
    ax = fig.add_axes([0.10, 0.18, 0.80, 0.62])

    bar_colors = [MODERN_COLORS[i % len(MODERN_COLORS)] for i in range(n_methods)]

    for i, metric in enumerate(metrics):
        offset = (i - n_methods/2) * width
        ax.bar(x + offset, df_avg[metric], width, label=metric, color=bar_colors[i])

    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")

    ax.set_xticks(x)
    ax.set_xticklabels(networks, rotation=45, ha='right')
    ax.tick_params(axis='both', labelsize=18)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')

    ax.text(-0.02, 1.08, r"($\tau$)", transform=ax.transAxes,
            fontsize=24, fontweight='bold', va='bottom', ha='right')

    legend = ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=6,
                       fontsize=12, frameon=True, edgecolor='#333333',
                       borderpad=1.0, labelspacing=0.8,
                       columnspacing=1.0, handletextpad=0.5)
    legend.get_frame().set_linewidth(2.0)

    ax.set_ylim(0, 1)
    ax.grid(True, axis='y', linestyle='--', alpha=0.5, linewidth=1.5)

    save_path = os.path.join(output_dir, f"Performance_Comparison_Lambda_{lambda_val}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Performance comparison saved to: {save_path}")


# Kendall tau vs beta/beta_c for all methods
def plot_beta_trends(df, output_dir, lambda_val=2.5):
    os.makedirs(output_dir, exist_ok=True)

    available_lambdas = sorted(df['Lambda'].dropna().unique())
    if lambda_val not in available_lambdas:
        closest = min(available_lambdas, key=lambda x: abs(x - lambda_val))
        print(f"Warning: Lambda={lambda_val} not found, using closest Lambda={closest}")
        lambda_val = closest
    df_lambda = df[df['Lambda'] == lambda_val]
    networks = [n for n in df_lambda['Network'].dropna().unique() if n != 'USPowerGrid']

    methods = ['DC', 'KS', 'CC', 'EC', 'DCGM', 'GGC', 'EHCC',
               'DC+', 'DCGM+', 'DCGM++', 'CCE-G', 'CCE-G++']
    method_colors = {m: MODERN_COLORS[i % len(MODERN_COLORS)] for i, m in enumerate(methods)}
    method_markers = {m: MARKERS_POOL[i % len(MARKERS_POOL)] for i, m in enumerate(methods)}

    print(f"Plotting beta trends for {len(networks)} networks...")

    for net in networks:
        print(f"  - {net}")
        net_data = df_lambda[df_lambda['Network'] == net].sort_values('Beta')

        if net_data.empty:
            continue

        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_axes([0.15, 0.15, 0.75, 0.65])

        y_values_all = []

        for method in methods:
            if method in net_data.columns:
                ax.plot(net_data['Beta'], net_data[method],
                        color=method_colors[method],
                        marker=method_markers[method],
                        label=method,
                        markersize=UNIFIED_MS,
                        linewidth=UNIFIED_LW,
                        linestyle='-',
                        alpha=0.9,
                        markeredgecolor='white',
                        markeredgewidth=1.0)
                y_values_all.extend(net_data[method].values)

        ax.set_title("")
        ax.set_xlabel("")
        ax.set_ylabel("")

        ax.tick_params(axis='both', labelsize=22)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')

        ax.text(-0.02, 1.08, r'($\tau$)', transform=ax.transAxes,
                fontsize=24, fontweight='bold', va='bottom', ha='right')
        ax.text(1.0, -0.12, r'($\beta / \beta_c$)', transform=ax.transAxes,
                fontsize=24, fontweight='bold', va='top', ha='center')

        ax.grid(True, axis='y', linestyle='--', alpha=0.5, linewidth=1.5)

        # Dynamic Y-axis range
        if y_values_all:
            y_min, y_max = min(y_values_all), max(y_values_all)
            margin = (y_max - y_min) * 0.1 if y_max != y_min else 0.05
            if margin == 0:
                margin = 0.05
            ax.set_ylim(y_min - margin, y_max + margin)

        save_path = os.path.join(output_dir, f"{net}_Beta_Trend.png")
        plt.savefig(save_path, dpi=300)
        plt.close()

    # Legend figure
    print("  - Legend")
    fig_leg = plt.figure(figsize=(9, 7))
    ax_leg = fig_leg.add_axes([0.15, 0.15, 0.75, 0.65])

    for method in methods:
        ax_leg.plot([], [],
                    color=method_colors[method],
                    marker=method_markers[method],
                    label=method,
                    linewidth=UNIFIED_LW,
                    markersize=UNIFIED_MS,
                    markeredgecolor='white',
                    markeredgewidth=1.0)

    ax_leg.axis('off')
    legend = ax_leg.legend(loc='center', ncol=3, fontsize=22,
                           frameon=True, edgecolor='#333333',
                           borderpad=2.0, labelspacing=1.5,
                           columnspacing=2.0, handletextpad=0.8)
    legend.get_frame().set_linewidth(2.0)

    plt.savefig(os.path.join(output_dir, "Legend_Reference.png"), dpi=300)
    plt.close()

    print(f"Beta trend plots saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='CCE-Gravity Visualization')
    parser.add_argument('--mode', type=str, default='all',
                        choices=['all', 'lambda', 'comparison', 'trend'],
                        help='Visualization mode')
    parser.add_argument('--input', type=str,
                        default='Aggregated_Output_CA_Final/All_Networks_Clean_Results.dat',
                        help='Input data file')
    parser.add_argument('--lambda_val', type=float, default=2.5,
                        help='Lambda value for comparison and trend plots')
    args = parser.parse_args()

    input_file = os.path.join(PROJECT_ROOT, args.input)
    if not os.path.exists(input_file):
        print(f"Error: input file not found {input_file}")
        return

    print(f"Loading data: {input_file}")
    df = load_results_data(input_file)

    if df.empty:
        print("Error: no data loaded")
        return

    print(f"Data loaded: {len(df)} records")
    print(f"Lambda values: {sorted(df['Lambda'].dropna().unique())}")
    print(f"Networks: {list(df['Network'].dropna().unique())}")

    output_base = os.path.join(PROJECT_ROOT, "figures")

    if args.mode in ['all', 'lambda']:
        plot_lambda_sensitivity(
            df,
            os.path.join(output_base, "lambda_sensitivity"),
            target_metric='CCE-G++'
        )

    if args.mode in ['all', 'comparison']:
        plot_performance_comparison(
            df,
            output_base,
            lambda_val=args.lambda_val
        )

    if args.mode in ['all', 'trend']:
        plot_beta_trends(
            df,
            os.path.join(output_base, "beta_trends"),
            lambda_val=args.lambda_val
        )

    print("\nVisualization complete!")


if __name__ == '__main__':
    main()
