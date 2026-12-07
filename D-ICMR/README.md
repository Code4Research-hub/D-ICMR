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

## Output

Console output is mirrored to `results/tables_output_v10_<YYYYMMDD_HHMMSS>.txt`, including per-run logs and per-dataset summary tables.

## Citation

```bibtex
@article{[key],
  title   = {[title]},
  author  = {Panigrahi, Shashwat Kumar, Chakraborty, Souvik, Gaurav, Shreyash and Bhattacharjee, Panthadeep},
  journal = {[venue]},
  year    = {[year]}
}
```
