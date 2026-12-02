# CLEAR

Semi-supervised edge classification with structural and contextual students, uncertainty-filtered supervision, and a differentiable meta teacher. The topological encoder supports GAT, GCN, and ChebNet.

![Framework overview](overview.png)

This implementation retains the core CLEAR framework and adds an attribute skip classifier, component-wise LayerNorm, and class-prevalence correction. It is an extended implementation rather than an exact reproduction of the paper.

## Installation

Use Python 3.11 or newer. The local experiments used Python 3.12.7, PyTorch 2.6.0 with CUDA 12.6, and PyTorch Geometric 2.6.1. Dependency versions are listed in `pyproject.toml`.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e .
```

Full experiments are intended for CUDA. Small CPU runs are available with `--device cpu`.

## Data

Place the datasets under `data/`, or pass their parent directory with `--data-root`.

```text
data/
  bitcoin_alpha.csv
  intrusion.csv
  epinions/pyg_data.pth
  reddit/reddit/reddit.pth
  ppi/PPI/ppi.pth
  mag/MAG/mag.pth
```

Bitcoin Alpha uses `source`, `target`, `comment`, and `rating` columns. Only the comment is encoded as an edge attribute, using the fixed `sentence-transformers/all-MiniLM-L6-v2` encoder. The rating defines the target and is excluded from input features. Feature and neighborhood caches are created under `cache/`.

NID uses the numeric traffic columns in `clear/data/benchmarks.py`. The `Attack` and `Label` columns are excluded from its features. Other datasets use the supplied `edge_index`, `edge_attr`, and target fields. The training provenance of those supplied embeddings is not fully documented in the local dataset files.

Data, pretrained weights, checkpoints, and caches are not included in this repository.

## Training

```bash
python -m clear train --config configs/bitcoin_gat.json --output runs/bitcoin_gat
python -m clear train --config configs/bitcoin_gcn.json --output runs/bitcoin_gcn
python -m clear train --config configs/bitcoin_cheb.json --output runs/bitcoin_cheb
```

The same entry point supports the remaining datasets:

```bash
python -m clear train --config configs/nid.json --output runs/nid
python -m clear train --config configs/mag.json --output runs/mag
```

All provided configs use seed 1028. The backbone changes only the structural encoder; the contextual encoder remains a two-layer MLP. ChebNet uses two `ChebConv` layers with order 2 and symmetric Laplacian normalization.

Run two validation-only smoke steps before a longer experiment:

```bash
python -m clear train --config configs/bitcoin_gat.json --output runs/smoke --smoke
```

Smoke runs save `smoke.json` and do not score the test set. For a full validation-only run, use `--validation-only`.

## Sequential experiments

```bash
python -m clear queue --configs configs/bitcoin_gat.json configs/bitcoin_gcn.json configs/bitcoin_cheb.json --output runs/bitcoin_backbones
```

```bash
python -m clear queue --configs configs/mag.json configs/nid.json configs/epinions.json configs/reddit.json configs/ppi.json --output runs/benchmarks
```

Each job runs in a separate process. The queue copies its source and configs before starting, records stdout and stderr separately, and continues to the next job after a failure. Progress is written to `state.json` and `summary.csv` in the queue directory. Output directories must be new.

## Evaluation protocol

Unordered node pairs are disjoint across student, meta, unlabeled, validation, and test roles. The train pool occupies about 20% of edges; validation and test each occupy about 40%.

Student and meta labels together occupy at most 1% of all edges. This is the parameter-learning label budget. The independent validation set provides additional labels for checkpoint selection and early stopping; those labels are not included in the 1% figure.

Student labels provide direct supervision and prior statistics. Meta labels update only the teacher through the differentiable inner step. Meta, validation, and test targets do not enter student supervision, pseudo-label evidence, or prior class counts. The training graph's target tensor is masked, and each objective receives its allowed target tensor explicitly.

Validation Macro-F1 selects the checkpoint, with balanced accuracy breaking ties. The selected checkpoint is loaded before test scoring. Prediction uses the equal mean of the two calibrated posteriors followed by argmax. There is no fitted decision threshold or fusion weight.

The default calibration is

$$
q_c \propto \bar p_c\sqrt{\pi_c/\beta_c},
$$

where the local prior is $\pi_c$ and the smoothed student-label class frequency is $\beta_c$. This adjustment is applied to pseudo-labels and inference. The selected configs use ordinary cross-entropy.

The graph is transductive: observed topology and attributes, including held-out edges without their targets, are available. Source loading materializes dataset targets, but held-out target values are excluded from the model's learning inputs and losses.

## Dataset-specific computation

Bitcoin Alpha uses full observed propagation and exact distinct distance-1/2 context buckets. Its split contains 194 student labels, 48 meta labels, 4,599 unlabeled edges, 9,682 validation edges, and 9,684 test edges.

The larger datasets stream attributes from CPU memory, fit numeric scaling on train-pool features only, and use a fixed seeded cap of four outgoing neighbors per node for GAT propagation. Full topology remains available for prior walks and for excluding observed edges from reconstruction negatives. Context targets use lazy two-hop line walks with target-return exclusion; the teacher receives a graph-only walk-size estimate rather than an exact distinct neighborhood count.

Bitcoin validation runs after each optimizer step. The larger datasets validate every five steps. The default budget is 400 optimizer steps with patience 80; these are step counts, not epochs. Group sizes can make the larger-dataset split ratios approximate. Missing learning classes are reported without reading extra labels to fill them.

## Recorded results

These are single-seed test results from the retained development runs. The source organization has been checked against those runs; full training has not been repeated after this cleanup.

| Dataset | Backbone | BAcc | Macro-F1 |
|---|---|---:|---:|
| Bitcoin Alpha | GAT | 81.05% | 81.78% |
| Bitcoin Alpha | GCN | 78.66% | 80.09% |
| Bitcoin Alpha | ChebNet | 81.78% | 82.82% |
| Epinions | GAT | 60.56% | 62.45% |
| HSPPI | GAT | 57.44% | 57.83% |
| Reddit | GAT | 69.25% | 72.53% |
| NID | GAT | 62.09% | 49.91% |
| MAG | GAT | 31.30% | 34.30% |

Exact values and learning-label counts are in [results/summary.csv](results/summary.csv). HSPPI training was stopped on request; its validation-best checkpoint at step 155 was evaluated. The supplied Epinions graph has 20,480 nodes and 268,097 edges, differing from the paper's graph size. MAG class 7 and NID class 6 had no examples in the sampled learning budget.

Bitcoin test outcomes had been observed in earlier development. Together with the single seed, grouped splits, joint label budget, and method extensions, this limits direct comparison with the paper's multi-seed tables. CUDA scatter operations can also introduce small numerical differences.

## Outputs

Each run saves `config.json`, `protocol.json`, `runtime.json`, `source.json`, `splits.pt`, `history.jsonl`, `best.pt`, and `last.pt`. Completed test evaluation adds `result.json` and `test_predictions.npz`.

To evaluate a validation-only run:

```bash
python -m clear evaluate --run runs/bitcoin_gat
```

If a test result already exists, this command returns the saved result. It does not repeat inference.

## Tests

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

The tests cover grouped label budgets, held-out label isolation, meta gradients for all three backbones, missing classes, context aggregation, checkpoint selection, and smoke-run evaluation boundaries.
