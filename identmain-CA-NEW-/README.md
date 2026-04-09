# CCE-Gravity: Communicability-Coulomb-Enhanced Gravity Model

A complex network node importance evaluation model based on Communicability and **Coulomb's Law**.

## Abstract

This project implements the CCE-Gravity model for identifying key nodes in complex networks. The model:
- Uses **Communicability Matrix** instead of traditional shortest paths to capture global multi-path propagation capabilities
- Introduces an electrostatic repulsion mechanism based on **Coulomb's Law**, reducing structural redundancy through Jaccard similarity
- Employs **DC+** (node degree × average neighbor degree) as node mass

## Nomenclature Note

To maintain consistency with the paper, `CCE-G++` in the code corresponds to **CCE-G+** in the paper. Both refer to the same model; the naming difference is solely for symbol compatibility considerations.

### Core Formula

```
CCE-G(i) = Σ_{j≠i} [Ω_ij × M_i × M_j × C_ij]

where：
- Ω_ij = (1 - λ × J_ij)：Coulomb repulsion adjustment factor
- M_i = DC+_i：Node mass
- C_ij = (e^A)_ij：Communicability
- λ：Repulsion tuning parameter (default: 2.5)
```

## Project Structure

```
CCE-Gravity/
├── utils.py                    # Core utilities (all algorithm implementations)
├── ehcc.py                     # EHCC algorithm implementation
├── main_compute_kendall.py     # Main computation script（Kendall τ）
├── main_generate_sir_ranking.py # SIR ground truth generation script
├── visualize.py                # Unified visualization module
├── requirements.txt            # Dependencies
│
├── network_edgelist/           # Network edge list data
│   ├── Jazz.edgelist
│   ├── Email.edgelist
│   └── ...
│
├── standard_ranking_results/   # SIR ground truth rankings
│   ├── standard_ranking_Jazz.csv
│   └── ...
│
├── Aggregated_Output_CA_Final/ # Computation results
│   └── All_Networks_Clean_Results.dat
│
└── figures/                    # Generated figures
    ├── lambda_sensitivity/     # Lambda sensitivity plots
    ├── beta_trends/            # Beta trend plots
    └── Performance_Comparison_Lambda_2.5.png
```


## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt

### Generate SIR Ground Truth Rankings (if not available)

```bash
python main_generate_sir_ranking.py --networks Jazz Email
```

### 3. Compute Kendall τ

```bash
# Using default parameters (10 networks, λ=0.5,1.5,2.5,3.5,4.5)
python main_compute_kendall.py

# Custom parameters
python main_compute_kendall.py --lambda_values 1.5 2.5 --networks Jazz Email Blogs
```

### 4. Generate Visualizations

```bash
# Generate all figures
python visualize.py --mode all

# Lambda sensitivity plots only
python visualize.py --mode lambda

# Performance comparison only
python visualize.py --mode comparison --lambda_val 2.5
```

## Experimental Networks

| Network | N | M | ⟨k⟩ | k_max | L | C | β_c |
|------|---|---|-----|-------|---|---|-----|
| Jazz | 198 | 2742 | 27.70 | 100 | 2.235 | 0.617 | 0.0259 |
| Email | 1133 | 5451 | 9.62 | 71 | 3.606 | 0.220 | 0.0535 |
| Euroroad | 1039 | 1305 | 2.51 | 10 | 18.395 | 0.019 | 0.3240 |
| Blogs | 1222 | 16714 | 27.36 | 351 | 2.738 | 0.320 | 0.0123 |
| Power | 4941 | 6594 | 2.67 | 19 | 18.462 | 0.080 | 0.2583 |
| Router | 5022 | 6258 | 2.49 | 106 | 6.376 | 0.012 | 0.0729 |
| PG | 6299 | 20776 | 6.60 | 97 | 3.798 | 0.011 | 0.0566 |
| Minnesota | 2640 | 3302 | 2.50 | 5 | 42.667 | 0.016 | 0.3670 |
| OpenFlights | 11461 | 32730 | 5.71 | 2432 | 2.997 | 0.352 | 0.0045 |
| 1138_bus | 1138 | 1458 | 2.56 | 17 | 12.724 | 0.087 | 0.2611 |

## Comparison Methods

- **Traditional Centrality**: DC, KS, CC, EC
- **Improved Local Indices**: DC+
- **Gravity Model Series**: DCGM, GGC, EHCC, DCGM+, DCGM++
- **Proposed Methods**: CCE-G, CCE-G++

## Evaluation Metrics

**Kendall's τ** coefficient is used to measure the agreement between method rankings and SIR ground truth rankings:

```
τ_b = (n_c - n_d) / √[(n_0 - n_1)(n_0 - n_2)]
```

## Lambda Parameter Selection

Based on sensitivity analysis, **λ = 2.5** is recommended:
- Model performance remains stable for λ ∈ [0.5, 2.5]
- Performance degrades and variance increases when λ ≥ 3.5
- Low-connectivity, large-diameter networks (e.g., Power, Minnesota) tend to prefer larger λ
- High-density social networks (e.g., Jazz) are sensitive to λ

## Requirements

- Python >= 3.9
- networkx >= 3.0
- numpy >= 1.24, < 2.0
- scipy >= 1.10
- igraph >= 0.10
- EoN >= 1.1
- matplotlib >= 3.5
- pandas >= 1.3
- tqdm >= 4.60

## Citation

If this project is helpful for your research, please cite:

```bibtex
@article{cce_gravity_2024,
  title={CCE-Gravity: A Communicability and Coulomb-based Gravity Model},
  author={...},
  journal={...},
  year={2024}
}
```

## References

1. Chen D, Su H. Identification of influential nodes in complex networks with degree and average neighbor degree. IEEE JETCAS, 2023.
2. Li H, Shang Q, Deng Y. A generalized gravity model for influential spreaders identification in complex networks. Chaos, Solitons & Fractals, 2021.
3. Estrada E, Hatano N. Communicability in complex networks. Physical Review E, 2008.
4. Liu J, Zheng J. Identifying important nodes in complex networks based on extended degree and E-shell hierarchy decomposition. Scientific Reports, 2023.
