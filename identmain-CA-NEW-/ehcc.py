import networkx as nx
import copy


# Return keys with the minimum value in dict x
def arg_min(x):
    y = min([x[key] for key in x.keys()])
    z = []
    for key in x.keys():
        if x[key] == y:
            z.append(key)
    return z


# Compute extended degree: weighted sum of node degree and neighbor degrees
def ex_deg(g, delta):
    dict_exdeg = {}
    for node in g.nodes():
        exdeg = delta * g.degree[node]
        for neighbor in g.neighbors(node):
            exdeg += (1 - delta) * g.degree[neighbor]
        dict_exdeg[node] = exdeg
    return dict_exdeg


# E-shell decomposition: iteratively peel nodes with minimum extended degree
def E_shell_decomp(g, delta):
    pos = {}
    pos_index = 0
    while g:
        pos_index += 1
        dict_exdeg = ex_deg(g, delta)
        min_nodes = arg_min(dict_exdeg)
        for i in min_nodes:
            pos[i] = pos_index
        g.remove_nodes_from(min_nodes)
    return pos


# Main EHCC algorithm: combine normalized extended degree and E-shell position
def EHCC_main(g, delta):
    g_1 = copy.deepcopy(g)
    extended_degree = ex_deg(g, delta)
    pos = E_shell_decomp(g_1, delta)
    # Normalize by max values
    max_exdeg = max([extended_degree[node] for node in g.nodes()])
    max_pos = max([pos[node] for node in g.nodes()])
    # HCC = normalized extended degree + normalized E-shell position
    hcc = {}
    for node in g.nodes():
        hcc[node] = extended_degree[node] / max_exdeg + pos[node] / max_pos
    # EHCC = HCC of node + sum of HCC of its neighbors
    ehcc = {}
    for node in g.nodes():
        temp = hcc[node]
        for neighbor in g.neighbors(node):
            temp += hcc[neighbor]
        ehcc[node] = temp
    return ehcc
