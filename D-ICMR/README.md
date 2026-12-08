# D-ICMR repository

## Architecture

<p align="center">
  <img src="D-ICMR_architecture.svg" width="60%" alt="D-ICMR architecture">
</p>

*Figure 1: Overview of D-ICMR. [Caption: encoder → BIRCH → merging.]* 

## Repository structure

```
.
├── app.py             # Main script: training, clustering, merging, evaluation.
├── app_ablation.py    # Ablation study.
├── app_robustness.py  # Robustness experiment.
├── gnn_cmp.py         # GNN comparison experiment.
├── utils_common.py    # Datasets, model, losses, metrics, training loop, constants.
├── results/           # Auto-created; logs saved here.
└── README.md
```

## Requirements

- Python 3.11+ (required by the pinned NumPy 2.4 / SciPy 1.17 / scikit-learn 1.8)
- Linux with an NVIDIA GPU and CUDA 12.4 drivers for the pinned build (`torch==2.6.0+cu124`)
- Pinned dependencies are in `req.txt`

## Installation

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r req.txt \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
```

The `+cu124` builds of `torch`, `torch_scatter`, `torch_sparse`, `torch_cluster`, and `torch_spline_conv` are not on PyPI. The extra index and the PyG wheel page above are what resolve them.

**CPU-only / other CUDA versions:** edit `req.txt` to match your setup. Replace `torch==2.6.0+cu124` and the four PyG extensions (`+pt26cu124`) with the builds for your platform, and drop the `nvidia-*` and `triton` lines. Use the matching index/wheel URLs (e.g. `.../whl/cpu` and `.../whl/torch-2.6.0+cpu.html`). Then run with `--device cpu`.

## Usage
### For executing the main D-ICMR framework
```bash
# All datasets, defaults
python app.py

# Specific datasets on GPU with GAT
python app.py --datasets cora citeseer --device cuda:0 --base_model gat --epochs 300

# Allow small NMI drops during merging
python app.py --allow_nmi_decrease 0.005 --merge_iterations 20
```
Lambda values and seeds are set by `LAMBDAS` and `SEEDS` in `utils_common.py`.

## Metrics

Reported for both BIRCH-only and after merging, averaged over seeds (×100):

- **Q**: modularity
- **C**: average conductance (lower is better)
- **NMI**: normalized mutual information
- **F1**: sampled F1 score
- **k**: number of clusters

Each run also prints ΔQ, ΔC, ΔNMI, ΔF1 and how many of the 4 metrics improved.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--device` | `cpu` | `cpu`, `cuda:0` to `cuda:3` (falls back to CPU if CUDA is unavailable) |
| `--epochs` | `300` | Training epochs |
| `--base_model` | `gcn` | `gcn`, `gat`, `gin`, `sage` |
| `--merge_iterations` | `10` | Maximum merge passes |
| `--min_q_gain` | `0.0` | Minimum ΔQ to accept a merge |
| `--allow_nmi_decrease` | `0.0` | Tolerated NMI decrease per merge (0 = strict) |
| `--datasets` | all | Datasets to run (defined in `utils_common.DATASETS`) |


## Output

Console output is mirrored to `results/tables_output_v10_<YYYYMMDD_HHMMSS>.txt`, including per-run logs and per-dataset summary tables.

## Experiments

All scripts import datasets, metrics and constants from `utils_common.py` and mirror console output to a text file.

### Ablation study

`app_ablation.py` measures what each component contributes by comparing four configurations:

| Config | Encoder | Merging |
|---|---|---|
| `baseline` | Single-scale GCN (last layer only) | No |
| `multiscale` | Multi-scale GCN (256+128+64 concatenated) | No |
| `merging` | Single-scale GCN | Yes |
| `full` | Multi-scale GCN | Yes |

```bash
# Default: λ=0.8, all 7 datasets, seeds 0-4
python app_ablation.py --device cuda:0

# Full table over three λ values
python app_ablation.py --device cuda:0 --lambdas 0.0 0.2 0.8

# Subset of datasets and seeds
python app_ablation.py --datasets cora citeseer --seeds 0 1 2 --output ablation_small.txt
```

| Argument | Default | Description |
|---|---|---|
| `--device` | `cpu` | `cpu`, `cuda:0` to `cuda:3` |
| `--epochs` | `300` | Training epochs |
| `--lambdas` | `0.8` | Auxiliary-loss weights to test |
| `--datasets` | `cora citeseer pubmed computers photo coauthorcs coauthorphysics` | Datasets to run |
| `--seeds` | `0 1 2 3 4` | Random seeds |
| `--output` | `ablation_results.txt` | Output file |

**Output:** three tables (also printed to console), averaged over datasets and seeds:
1. NMI / F1 per configuration, grouped by λ
2. Full metrics (Q, C, NMI, F1) per λ
3. Improvement over the baseline at λ=0.8

> The table code assumes λ ∈ {0.0, 0.2, 0.8}. Table 1 has fixed column headers and Table 3 is hard-coded to λ=0.8, so include `0.8` in `--lambdas` or the script fails at the summary stage.

### Robustness experiment

`app_robustness.py` tests how the method degrades under edge noise. For each perturbation rate ρ, it removes ρ·|E| intra-cluster edges and adds the same number of inter-cluster edges. It then retrains from scratch on the perturbed graph, with a fresh perturbation of the original graph for each run. Q and C are always evaluated on the **clean** graph.

```bash
# Single dataset, default sweep
python app_robustness.py --robustness --datasets cora --device cuda:0

# Custom ρ and λ values
python app_robustness.py --robustness --datasets cora citeseer \
    --rho_values 0.0 0.1 0.3 0.5 --rob_lambdas 0.0 0.8 --rob_dir results
```

| Argument | Default | Description |
|---|---|---|
| `--robustness` | off | **Required** to run the sweep; without it the script runs the standard pipeline |
| `--rho_values` | `0.0 0.05 0.1 0.2 0.3 0.4 0.5` | Perturbation rates |
| `--rob_lambdas` | `0.0 0.8` | Auxiliary-loss weights |
| `--rob_dir` | `results` | Output directory |
| `--datasets`, `--device`, `--epochs`, `--base_model` | as in [Arguments](#arguments) | Shared with the main script |

Seeds come from `SEEDS` in `utils_common.py`.

**Output** (in `--rob_dir`):
- `robustness_<dataset>.json`: per-run metrics for BIRCH and merged results, saved after every run so a session timeout does not lose progress
- `robustness_output_<timestamp>.txt`: console log with a mean ± std table over seeds for each (λ, ρ)

### GNN architecture comparison

`gnn_cmp.py` swaps the base GNN layer in the multi-scale encoder (GCN, GAT, GIN, GraphSAGE), keeping everything else fixed (BIRCH, then merging).

```bash
# All four architectures, all datasets
python gnn_cmp.py --device cuda:0

# Selected models and datasets
python gnn_cmp.py --models gcn gat --datasets cora citeseer --lam 0.8
```

| Argument | Default | Description |
|---|---|---|
| `--device` | `cpu` | `cpu`, `cuda:0` to `cuda:3` |
| `--epochs` | `300` | Training epochs |
| `--models` | `gcn gat gin sage` | Architectures to compare |
| `--datasets` | all (`DATASETS`) | Datasets to run |
| `--seeds` | `0 1 2 3 4` | Random seeds |
| `--lam` | `0.8` | Auxiliary-loss weight |
| `--alp` | `0.0` | Regularization-loss weight |
| `--out_dim` | `64` | Embedding dimension |
| `--output` | `gnn_comparison_results.txt` | Output file |

**Output:** (1) Q, C, NMI, F1 per model averaged over datasets, (2) NMI / F1 per model per dataset, (3) full metrics per dataset.

## Datasets

We use publicly available benchmark datasets downloaded from the [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) library. They are downloaded automatically on first run, so internet access is needed once.

| Dataset | CLI name | PyG loader | Nodes | Edges* | Features | Classes |
|---|---|---|---:|---:|---:|---:|
| Cora | `cora` | `Planetoid` | 2,708 | 10,556 | 1,433 | 7 |
| CiteSeer | `citeseer` | `Planetoid` | 3,327 | 9,104 | 3,703 | 6 |
| PubMed | `pubmed` | `Planetoid` | 19,717 | 88,648 | 500 | 3 |
| Amazon Computers | `computers` | `Amazon` | 13,752 | 491,722 | 767 | 10 |
| Amazon Photo | `photo` | `Amazon` | 7,650 | 238,162 | 745 | 8 |
| Coauthor CS | `coauthorcs` | `Coauthor` | 18,333 | 163,788 | 6,805 | 15 |
| Coauthor Physics | `coauthorphysics` | `Coauthor` | 34,493 | 495,924 | 8,415 | 5 |

\*Directed edge count as stored in PyG's `edge_index` (each undirected edge is counted twice).

## Citation

```bibtex
@article{[key],
  title   = {[title]},
  author  = {Panigrahi, Shashwat Kumar, Chakraborty, Souvik, Gaurav, Shreyash and Bhattacharjee, Panthadeep},
  journal = {[venue]},
  year    = {[year]}
}
```
