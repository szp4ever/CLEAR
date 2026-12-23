# CLEAR


This paper studies the problem of semi-supervised edge classification, which aims to identify edge relations using both labeled and unlabeled data. This problem is highly challenging due to the inherent asymmetry of edge relations and strong prediction biases from imbalanced homophilous and heterophilous edges. Towards this end, this paper proposes a novel approach named Complementary Tripartite Play with Bayesian Calibration (CLEAR) for semi-supervised edge classification. The core of our CLEAR is to incorporate asymmetric semantic branches and a meta-teacher into a tripartite-play framework, enabling reliable guidance and optimization under label scarcity. In particular, our CLEAR introduces a topological branch and a contextual branch which extracts graph semantics, generating pseudo-labeling in complementary views. To improve the reliability of pseudo-labels, we filter low-quality pseudo-labels using epistemic uncertainty, and then calibrate posterior distributions using the prior from neighborhood-informed priors. More importantly, we utilize a meta-consoler to guide the optimization of two branches by outputting the objective coefficients, ensuring a reliable pseudo-labeling process in a tripartite play framework. Extensive experiments on benchmark frameworks validates the superiority of the proposed CLEAR in comparison to various baselines.

![Framework overview](overview.png)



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
