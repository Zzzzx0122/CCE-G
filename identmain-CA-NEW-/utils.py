#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import networkx as nx
import igraph as ig
import EoN
from scipy import stats
from scipy.linalg import expm
from scipy.sparse.linalg import expm as sparse_expm, eigsh
import scipy.sparse as sp

_UTILS_ROOT = os.path.dirname(os.path.abspath(__file__))
EDGELIST_DIR = os.path.join(_UTILS_ROOT, "network_edgelist")


# Load graph from edgelist, relabel nodes to 0..N-1
def load_graph_data(name):
    edgelist_path = os.path.join(EDGELIST_DIR, f"{name}.edgelist")
    if not os.path.exists(edgelist_path):
        print(f"[Error] Network file not found: {edgelist_path}")
        return None

    G = nx.read_edgelist(edgelist_path, nodetype=np.int64)

    N = nx.number_of_nodes(G)
    mapping = dict(zip(G.nodes(), range(N)))
    G = nx.relabel_nodes(G, mapping)

    return G


# Basic network topology statistics
def get_network_stats(G):
    N = G.number_of_nodes()
    M = G.number_of_edges()

    degrees = [d for n, d in G.degree()]
    avg_k = np.mean(degrees)
    max_k = max(degrees)

    if N < 5000:
        L = nx.average_shortest_path_length(G)
    else:
        # Sampling estimation for large networks
        sample_nodes = np.random.choice(list(G.nodes()), min(500, N), replace=False)
        lengths = []
        for node in sample_nodes:
            path_lengths = nx.single_source_shortest_path_length(G, node)
            lengths.extend(path_lengths.values())
        L = np.mean(lengths)

    C = nx.average_clustering(G)
    beta_c = get_beta_c(G, N)

    return {
        'N': N, 'M': M, 'avg_degree': avg_k, 'max_degree': max_k,
        'avg_path_length': L, 'clustering': C, 'beta_c': beta_c
    }


# Epidemic threshold: beta_c = <k> / (<k^2> - <k>)
def get_beta_c(G, N=None):
    if N is None:
        N = G.number_of_nodes()
    k_sum = sum(G.degree(i) for i in G.nodes())
    k2_sum = sum(G.degree(i) ** 2 for i in G.nodes())
    k = k_sum / N
    k2 = k2_sum / N
    return k / (k2 - k)


# DC+: degree * average neighbor degree
def DC_plus(G):
    avg_nei_deg = nx.average_neighbor_degree(G)
    return {i: G.degree(i) * avg_nei_deg[i] for i in G.nodes()}


# SP metric for GGC: exp(-2*C_i) * k_i
def cal_SP(G):
    return {i: np.exp(-2.0 * nx.clustering(G, i)) * G.degree(i) for i in G.nodes()}


# Shortest path distance matrix (via igraph)
def get_distance_matrix(G, N):
    g = ig.Graph.from_networkx(G)
    return np.array(g.shortest_paths()).reshape(N, N)


# Communicability matrix: C = exp(A)
# Exact for N<5000, eigen-approximation for larger networks
def get_communicability_matrix(G, N):
    print(f"    > Computing Communicability Matrix for N={N}...")

    A = nx.adjacency_matrix(G, nodelist=list(G.nodes())).asformat('csc').asfptype()

    if N < 5000:
        try:
            return sparse_expm(A).toarray()
        except Exception as e:
            print(f"    > Exact method failed ({e}), switching to approximation...")

    try:
        k_approx = min(N - 1, 300)
        print(f"    > Using Eigen-decomposition approximation (k={k_approx})...")

        evals, evecs = eigsh(A, k=k_approx, which='LA')

        exp_evals = np.exp(evals)
        exp_evals[np.isinf(exp_evals)] = 0

        W = evecs * np.sqrt(exp_evals)
        return W @ W.T

    except Exception as e:
        print(f"    > [CRITICAL ERROR] Communicability calculation failed: {e}")
        return None


# Low-rank communicability: C ~ V diag(exp(lambda)) V^T
def compute_communicability_lowrank(G, k=300):
    N = G.number_of_nodes()
    A = nx.adjacency_matrix(G, nodelist=list(G.nodes())).asformat('csc').asfptype()
    k_approx = min(N - 1, max(1, k))
    evals, evecs = eigsh(A, k=k_approx, which='LA')
    exp_evals = np.exp(evals)
    exp_evals[np.isinf(exp_evals)] = 0
    W = evecs * np.sqrt(exp_evals)
    return W @ W.T


# Truncated gravity models: DCGM, GGC, DCGM+, DCGM++
def GM_model(R, nodes, DM, DC, SP, DC_AND, alpha=2.0):
    DCGM, GGC, DCGM1, DCGM2 = {}, {}, {}, {}

    for i in nodes:
        s1 = s2 = s3 = 0.0
        neighbors_idx = np.argwhere(DM[i] <= R).flatten()

        for j in neighbors_idx:
            dij = DM[i, j]
            if dij > 0:
                inv = float(dij) ** (-alpha)
                s1 += DC[i] * DC[j] * inv
                s2 += SP[i] * SP[j] * inv
                s3 += DC_AND[i] * DC_AND[j] * inv

        DCGM[i] = s1
        GGC[i] = s2
        DCGM1[i] = s3   # DCGM+
        DCGM2[i] = DC_AND[i] * s1  # DCGM++

    return DCGM, GGC, DCGM1, DCGM2


# Wrapper: gravity models from graph G
def gravity_models_truncated(G, R=2, alpha=2.0, DC=None, SP=None, DCp=None):
    N = G.number_of_nodes()
    nodes = list(G.nodes())
    if DC is None:
        DC = dict(nx.degree(G))
    if SP is None:
        SP = cal_SP(G)
    if DCp is None:
        DCp = DC_plus(G)
    DM = get_distance_matrix(G, N)
    return GM_model(R, nodes, DM, DC, SP, DCp, alpha)


# Communicability-based gravity model (C_ij replaces 1/d^alpha)
def GM_model_Communicability(nodes, CM, DC, SP, DC_AND):
    DCGM, GGC, DCGM1, DCGM2 = {}, {}, {}, {}

    for i in nodes:
        s1 = s2 = s3 = 0.0
        for j in nodes:
            if i == j:
                continue
            comm_val = CM[i, j]
            s1 += DC[i] * DC[j] * comm_val
            s2 += SP[i] * SP[j] * comm_val
            s3 += DC_AND[i] * DC_AND[j] * comm_val

        DCGM[i] = s1
        GGC[i] = s2
        DCGM1[i] = s3
        DCGM2[i] = DC_AND[i] * s1

    return DCGM, GGC, DCGM1, DCGM2


# Jaccard similarity: |N(i) ∩ N(j)| / |N(i) ∪ N(j)|
def get_jaccard_similarity(G, i, j):
    neighbors_i = set(G.neighbors(i))
    neighbors_j = set(G.neighbors(j))

    intersection = len(neighbors_i & neighbors_j)
    union = len(neighbors_i | neighbors_j)

    return float(intersection) / union if union > 0 else 0.0


# Precompute lambda-independent terms for fast multi-lambda CCE-G
def precompute_cce_terms(G, comm, DC_AND):
    nodes = list(G.nodes())
    N = len(nodes)
    M_vec = np.array([DC_AND[i] for i in nodes], dtype=np.float64)
    base = np.zeros(N)
    penalty = np.zeros(N)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            ni, nj = nodes[i], nodes[j]
            M_i, M_j = DC_AND[ni], DC_AND[nj]
            C_ij = comm[i, j]
            base[i] += M_i * M_j * C_ij
            J_ij = get_jaccard_similarity(G, ni, nj)
            penalty[i] += J_ij * M_i * M_j * C_ij
    return M_vec, base, penalty


# CCE-G / CCE-G++ from precomputed terms
def compute_cce_scores_from_terms(M_vec, base, penalty, lambda_param=2.5):
    cce_g = base - lambda_param * penalty
    cce_gpp = M_vec * cce_g
    return cce_g, cce_gpp


# CCE-Gravity: Omega_ij = (1 - lambda * J_ij), M_i = DC+, C_ij = exp(A)_ij
def Coulomb_Communicability_Model(nodes, CM, DC_plus_values, G, lambda_param=2.5):
    CCE_G = {}
    CCE_G_Plus = {}

    for i in nodes:
        total_force = 0.0

        for j in nodes:
            if i == j:
                continue

            comm_val = CM[i, j]
            sim = get_jaccard_similarity(G, i, j)
            omega = 1.0 - lambda_param * sim
            charge_product = DC_plus_values[i] * DC_plus_values[j]
            force = omega * charge_product * comm_val
            total_force += force

        CCE_G[i] = total_force
        CCE_G_Plus[i] = DC_plus_values[i] * total_force  # CCE-G++

    return CCE_G, CCE_G_Plus


# Shortest-path Coulomb model (baseline comparison)
def Coulomb_Model(nodes, DM, DC_plus_values, G, lambda_param=1.5, R=2):
    Coulomb_Score = {}
    Coulomb_Score_Plus = {}

    for i in nodes:
        total_force = 0.0
        neighbors_idx = np.argwhere(DM[i] <= R).flatten()

        for j in neighbors_idx:
            if i == j:
                continue
            dij = DM[i, j]
            if dij == 0:
                continue

            charge_product = DC_plus_values[i] * DC_plus_values[j]
            geo_factor = 1.0 / (dij ** 2)
            sim = get_jaccard_similarity(G, i, j)
            sign_factor = 1.0 - lambda_param * sim

            total_force += sign_factor * charge_product * geo_factor

        Coulomb_Score[i] = total_force
        Coulomb_Score_Plus[i] = DC_plus_values[i] * total_force

    return Coulomb_Score, Coulomb_Score_Plus


# Heat kernel: H = exp(-L*t), L = D - A
def get_heat_kernel_matrix(G, t=1.0):
    A = nx.to_numpy_array(G)
    D = np.diag(np.sum(A, axis=1))
    L = D - A
    return expm(-L * t)


# SIR ground truth: average final infected size per node
def get_SIR_ranking(G, beta, gamma, tmax, report_times, iterations):
    SR = {}
    for i in G.nodes():
        obs_R = 0 * report_times
        for _ in range(iterations):
            t, S, I, R = EoN.fast_SIR(G, beta, gamma, initial_infecteds=i, tmax=tmax)
            obs_R += EoN.subsample(report_times, t, R)
        SR[i] = obs_R[-1] / iterations
    return SR


# Kendall's tau
def cal_Kendall_tau_coefficient(X, Y):
    tau, _ = stats.kendalltau(X, Y)
    return tau


# Spearman's rho
def cal_spearman_r_coefficient(X, Y):
    return stats.spearmanr(X, Y)[0]


# Compute all centrality metrics for a network
def compute_all_metrics(G, R=2, lambda_param=2.5):
    N = G.number_of_nodes()
    nodes = list(G.nodes())

    DC = dict(nx.degree(G))
    KS = nx.core_number(G)
    CC = nx.closeness_centrality(G)
    try:
        EC = nx.eigenvector_centrality(G, max_iter=10000)
    except:
        EC = {n: 0.0 for n in nodes}

    SP = cal_SP(G)
    DC_AND = DC_plus(G)

    DM = get_distance_matrix(G, N)
    DCGM, GGC, DCGM1, DCGM2 = GM_model(R, nodes, DM, DC, SP, DC_AND)

    CM = get_communicability_matrix(G, N)
    if CM is not None:
        CCE_G, CCE_G_Plus = Coulomb_Communicability_Model(
            nodes, CM, DC_AND, G, lambda_param=lambda_param
        )
    else:
        CCE_G = CCE_G_Plus = {n: 0.0 for n in nodes}

    return {
        'DC': DC, 'KS': KS, 'CC': CC, 'EC': EC,
        'DCGM': DCGM, 'GGC': GGC, 'DCGM+': DCGM1, 'DCGM++': DCGM2,
        'DC+': DC_AND, 'CCE-G': CCE_G, 'CCE-G++': CCE_G_Plus
    }
