#!/usr/bin/python3
# -*- coding: utf-8 -*-

from utils import *
import os

if __name__ == '__main__':

    # All 11 networks
    filename = [
        "Jazz", "Email", "Euroroad", "Blogs",
        "Power", "Router", "PG",
        "Minnesota", "OpenFlights", "USPowerGrid", "1138_bus"
    ]

    nums = 11
    gamma = 1.0  # Recovery rate
    tmin, tmax = 0.0, 50.0
    iterations = 1000
    report_times = np.linspace(tmin, tmax, 21)

    output_dir = "./standard_ranking_results"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for name in filename:
        output_path = os.path.join(output_dir, "standard_ranking_" + name + ".csv")

        # Skip if already computed
        if os.path.exists(output_path):
            print(f"[Skip] {name} already exists.")
            continue

        print(f"[Run] Starting SIR simulation for: {name}")

        try:
            G = load_graph_data(name)
            if G is None:
                print(f"  Error: Could not load graph {name}")
                continue

            N, M = len(G.nodes()), len(G.edges())
            print(f"  Nodes: {N}, Edges: {M}")

            # Epidemic threshold
            beta_c = get_beta_c(G, N)
            print("  beta_c: ", beta_c)
            beta_list = np.linspace(0.5, 1.5, nums) * beta_c

            SR = np.zeros((N, nums + 1))

            # Monte Carlo SIR simulation
            for j, beta in enumerate(beta_list):
                print(f"    - Simulating Beta {j + 1}/{nums}...")
                for i in G.nodes():
                    obs_R = 0 * report_times
                    for counter in range(iterations):
                        t, S, I, R = EoN.fast_SIR(G, beta, gamma, initial_infecteds=i, tmax=tmax)
                        obs_R += EoN.subsample(report_times, t, R)

                    SR[i, j + 1] = obs_R[-1] / iterations

            SR[:, 0] = np.array(list(G.nodes()))

            np.savetxt(output_path, SR, delimiter=',', fmt='%f')
            print(f"  [Saved] Results saved to {output_path}\n")

        except Exception as e:
            print(f"  [Error] Failed processing {name}: {e}\n")
