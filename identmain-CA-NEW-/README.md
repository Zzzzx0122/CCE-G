# CCE-Gravity: Communicability-Coulomb-Enhanced Gravity Model

基于可达性与库仑定律的复杂网络节点重要性评估模型。

## 论文摘要

本项目实现了 CCE-Gravity 模型，用于识别复杂网络中的关键节点。该模型：
- 使用 **可达性矩阵** (Communicability) 替代传统最短路径，捕获全局多路径传播能力
- 引入基于 **库仑定律** 的静电斥力机制，通过 Jaccard 相似度减少结构冗余
- 使用 **DC+** (节点度 × 邻居平均度) 作为节点质量

### 核心公式

```
CCE-G(i) = Σ_{j≠i} [Ω_ij × M_i × M_j × C_ij]

其中：
- Ω_ij = (1 - λ × J_ij)：库仑斥力调整因子
- M_i = DC+_i：节点质量
- C_ij = (e^A)_ij：可达性
- λ：斥力调节参数（默认 2.5）
```

## 项目结构

```
CCE-Gravity/
├── utils.py                    # 核心工具模块（所有算法实现）
├── ehcc.py                     # EHCC 算法实现
├── main_compute_kendall.py     # 主计算脚本（Kendall τ）
├── main_generate_sir_ranking.py # SIR 真值生成脚本
├── visualize.py                # 统一可视化模块
├── requirements.txt            # 依赖列表
│
├── network_edgelist/           # 网络边列表数据
│   ├── Jazz.edgelist
│   ├── Email.edgelist
│   └── ...
│
├── standard_ranking_results/   # SIR 真值排名
│   ├── standard_ranking_Jazz.csv
│   └── ...
│
├── Aggregated_Output_CA_Final/ # 计算结果
│   └── All_Networks_Clean_Results.dat
│
└── figures/                    # 生成的图表
    ├── lambda_sensitivity/     # Lambda 敏感性图
    ├── beta_trends/            # Beta 趋势图
    └── Performance_Comparison_Lambda_2.5.png
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 生成 SIR 真值排名（如果没有）

```bash
python main_generate_sir_ranking.py --networks Jazz Email
```

### 3. 计算 Kendall τ

```bash
# 使用默认参数（10个网络，λ=0.5,1.5,2.5,3.5,4.5）
python main_compute_kendall.py

# 指定参数
python main_compute_kendall.py --lambda_values 1.5 2.5 --networks Jazz Email Blogs
```

### 4. 生成可视化

```bash
# 生成所有图表
python visualize.py --mode all

# 仅生成 Lambda 敏感性图
python visualize.py --mode lambda

# 仅生成性能对比图
python visualize.py --mode comparison --lambda_val 2.5
```

## 实验网络

| 网络 | N | M | ⟨k⟩ | k_max | L | C | β_c |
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

## 对比方法

- **传统中心性指标**: DC, KS, CC, EC
- **改进局部指标**: DC+
- **重力模型系列**: DCGM, GGC, EHCC, DCGM+, DCGM++
- **本文方法**: CCE-G, CCE-G++

## 评估指标

使用 **Kendall's τ** 系数衡量各方法排名与 SIR 真值排名的一致性：

```
τ_b = (n_c - n_d) / √[(n_0 - n_1)(n_0 - n_2)]
```

## Lambda 参数选择

根据敏感性分析，推荐使用 **λ = 2.5**：
- 在 λ ∈ [0.5, 2.5] 范围内，模型性能稳定
- λ ≥ 3.5 时，性能下降且方差增大
- 低连通度大直径网络（如 Power, Minnesota）倾向于更大的 λ
- 高密度社交网络（如 Jazz）对 λ 敏感

## 环境要求

- Python >= 3.9
- networkx >= 3.0
- numpy >= 1.24, < 2.0
- scipy >= 1.10
- igraph >= 0.10
- EoN >= 1.1
- matplotlib >= 3.5
- pandas >= 1.3
- tqdm >= 4.60

## 引用

如果本项目对您的研究有帮助，请引用：

```bibtex
@article{cce_gravity_2024,
  title={CCE-Gravity: A Communicability and Coulomb-based Gravity Model},
  author={...},
  journal={...},
  year={2024}
}
```

## 参考文献

1. Chen D, Su H. Identification of influential nodes in complex networks with degree and average neighbor degree. IEEE JETCAS, 2023.
2. Li H, Shang Q, Deng Y. A generalized gravity model for influential spreaders identification in complex networks. Chaos, Solitons & Fractals, 2021.
3. Estrada E, Hatano N. Communicability in complex networks. Physical Review E, 2008.
4. Liu J, Zheng J. Identifying important nodes in complex networks based on extended degree and E-shell hierarchy decomposition. Scientific Reports, 2023.
