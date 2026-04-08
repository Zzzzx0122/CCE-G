

from utils import *
from ehcc import *
import numpy as np
import networkx as nx
import os
from tqdm import tqdm

if __name__ == '__main__':

    # All 11 networks
    filename = [
        "Jazz", "Email", "Euroroad", "Blogs",
        "Power", "Router", "PG",
        "Minnesota", "OpenFlights", "USPowerGrid", "1138_bus"
    ]

    R = 2
    nums = 11  # Number of beta sampling points

    output_dir = "./Aggregated_Output_CA_Final"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_file_path = os.path.join(output_dir, "All_Networks_Clean_Results.dat")
    print(f"Results will be written to (OVERWRITE mode): {output_file_path}")

    # Lambda range: 0.5 to 4.5, step 1.0
    lambda_values = np.arange(0.5, 5.5, 1)
    print(f"Testing Lambda values: {lambda_values}")

    # Overwrite mode
    with open(output_file_path, 'w', encoding='utf-8') as outf:

        header = "Beta DC KS CC EC DCGM GGC EHCC DC+ DCGM+ DCGM++ CCE-G CCE-G++\n"
        outf.write(header)
        outf.flush()

        # Outer loop: Lambda values
        for lambda_param in lambda_values:
            lambda_str = f"{lambda_param:.1f}"

            outf.write(f"\n# ==========================================\n")
            outf.write(f"# >>> Parameter Set: lambda = {lambda_str} <<<\n")
            outf.write(f"# ==========================================\n")
            outf.flush()

            print(f"\nProcessing Lambda = {lambda_str} ...")

            # Inner loop: all networks
            for name in tqdm(filename, desc=f"Lambda {lambda_str}", unit="net"):

                G = load_graph_data(name)
                if G is None:
                    tqdm.write(f"  [Error] Could not load {name}")
                    continue

                N = len(G.nodes())
                beta_c = get_beta_c(G, N)

                try:
                    # Basic centrality metrics
                    DC = dict(nx.degree(G))
                    KS = nx.core_number(G)
                    CC = nx.closeness_centrality(G)
                    EC = nx.eigenvector_centrality(G, max_iter=10000)
                    SP = cal_SP(G)
                    EHCC = EHCC_main(G, 0.5)
                    DC_AND = DC_plus(G)
                    nodes = list(G.nodes())

                    # Gravity models
                    DM = get_distance_matrix(G, N)
                    DCGM, GGC, DCGM1, DCGM2 = GM_model(R, nodes, DM, DC, SP, DC_AND)

                    # Communicability matrix
                    try:
                        CM = get_communicability_matrix(G, N)
                    except Exception as e:
                        tqdm.write(f"  [Error] CM Matrix failed for {name}: {e}")
                        CM = None

                    if CM is None:
                        outf.write(f"# Network: {name} (SKIPPED: Memory Error during CM)\n\n")
                        outf.flush()
                        continue

                    # Core CCE-Gravity algorithm
                    CA_S, CA_S_Plus = Coulomb_Communicability_Model(
                        nodes, CM, DC_AND, G, lambda_param=lambda_param
                    )

                except Exception as e:
                    tqdm.write(f"  [CRITICAL ERROR] Failed during metric calculation for {name}: {e}")
                    continue

                # Prepare metric value lists (order matches header)
                X_list = [
                    list(DC.values()), list(KS.values()), list(CC.values()), list(EC.values()),
                    list(DCGM.values()), list(GGC.values()), list(EHCC.values()), list(DC_AND.values()),
                    list(DCGM1.values()), list(DCGM2.values()), list(CA_S.values()), list(CA_S_Plus.values())
                ]

                beta_list = np.linspace(0.5, 1.5, nums) * beta_c
                SR_path = "./standard_ranking_results/standard_ranking_" + name + ".csv"

                # Compare with SIR ground truth
                if os.path.exists(SR_path):
                    SR = np.loadtxt(SR_path, delimiter=',', dtype=np.float64)

                    lines_buffer = []
                    lines_buffer.append(f"# Network: {name} (lambda={lambda_str})\n")

                    calc_success = True
                    for i, beta in enumerate(beta_list):
                        try:
                            SRi = SR[:, i + 1]
                            Y = list(SRi)

                            row_vals = []
                            for X_data in X_list:
                                row_vals.append(cal_Kendall_tau_coefficient(X_data, Y))

                            line_str = str(beta / beta_c) + " " + " ".join(map(str, row_vals))
                            lines_buffer.append(line_str + "\n")
                        except Exception as e:
                            tqdm.write(f"  [Error] Tau calc error at step {i}: {e}")
                            calc_success = False
                            break

                    # Write only if all beta points completed
                    if calc_success:
                        outf.write("".join(lines_buffer))
                        outf.write("\n")
                        outf.flush()
                    else:
                        tqdm.write(f"  [Warning] Data incomplete for {name}, skipping write.")

                else:
                    tqdm.write(f"  [Warning] Missing standard ranking file for {name}")

    print("\nAll tasks finished. Clean dataset ready at:", output_file_path)
