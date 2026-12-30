# Hierarchically Metric Structured Knowledge Graph Embeddings (HMSKGE)

Official implementation of **"Hierarchically Metric Structured Knowledge Graph Embeddings"**, accepted at Transactions on Machine Learning Research (TMLR). [[Paper]](https://openreview.net/forum?id=a2CrD4rkPx)

HMSKGE reformulates RESCAL as a latent distance model with random effects. It is trained with a hierarchical approximation of the full likelihood, without negative sampling, and infers a hierarchy over the entities as part of training.

## Requirements

Python 3, `torch`, `torch_sparse`, `numpy`, `scipy`, `scikit-learn`, `networkx`, `tqdm`

`torch_sparse` must match your PyTorch and CUDA versions. A GPU is recommended.

## Repository Structure

- `run.py`: main entry point (training, evaluation, cross-validation)
- `models/HMSKGE.py`: HMSKGE model
- `models/hierarchy.py`, `models/kmeans.py`: hierarchy construction over the entities
- `models/baselines.py`: Bernoulli, Poisson, and LDM, with optional random effects
- `models/rescal.py`: RESCAL with alternating least squares (standalone script)
- `link_prediction/link_prediction.py`: negative test samples, ROC-AUC, and HITS@k
- `graphbase/graphbase.py`: graph utilities

## Data

| Folder | Dataset |
|---|---|
| `data/kinships/` | Kinships |
| `data/wordnet/` | WN18RR |
| `data/freebase/` | FB15k-237 |
| `data/yago/` | YAGO3-10 |

Each folder contains `train.edgelist` and `test.edgelist`, with one triple per line as integer ids: `head relation tail`.

## Usage

The procedure (`train_test`, `fold`, `train`, `evaluate`) must come after the general options.

### HMSKGE

```bash
python run.py \
  --dataset ./data/kinships/ \
  --save_path ./results/kinships/ \
  --dim 20 \
  --epoch_num 20000 \
  --likelihood HMSKGE \
  --lr 0.01 \
  --clamp 1 \
  train_test
```

### Baselines

Set `--likelihood` to `bernoulli`, `poisson`, or `ldm`. Add `--effects True` for random effects (e.g., Bernoulli-RE), and omit the flag to disable them.

### RESCAL

```bash
cd models && python rescal.py
```

Datasets, ranks, and seeds are set in `main()`.

### Main Options

| Option | Description | Default |
|---|---|---|
| `--dim` | Embedding dimension | 2 |
| `--epoch_num` | Number of epochs | 500 |
| `--lr` | Learning rate | 0.1 |
| `--RH` | Epochs between hierarchy rebuilds | 25 |
| `--tree_factor` | Leaf size factor (multiplies ln N) | 3 |
| `--clamp` | Upper bound on the random effects | 9 |
| `--seed` | Random seed | 43 |

## Output

`train_test` writes `results.json` (metrics), `loss.pkl` (training loss), and `model.pt` (model parameters) to `--save_path`.
