import numpy as np
import random
import csv
from pathlib import Path
from tqdm import tqdm
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score


# ---------------------------
# Data Loading & Preprocessing
# ---------------------------
def load_triples(path):
    """
    Load triples from a text file.

    Parameters
    ----------
    path : str
        Path to the triple file. Each line should be "head relation tail".

    Returns
    -------
    List[Tuple[int, int, int]]
        List of triples as (head, relation, tail) tuples.
    """
    triples = []
    with open(path, 'r') as f:
        for line in f:
            h, r, t = line.strip().split()
            triples.append((int(h), int(r), int(t)))
    return triples


def build_mappings(train, test):
    """
    Build entity and relation index mappings.

    Parameters
    ----------
    train, test : List[Tuple[int, int, int]]
        Training and test triples.

    Returns
    -------
    Tuple[dict, dict]
        (entity to index mapping, relation to index mapping)
    """
    entities = sorted(set([h for h, _, t in train + test] + [t for h, _, t in train + test]))
    relations = sorted(set([r for _, r, _ in train + test]))
    ent2idx = {e: i for i, e in enumerate(entities)}
    rel2idx = {r: i for i, r in enumerate(relations)}
    return ent2idx, rel2idx


def triples_to_tensor(triples, ent2idx, rel2idx):
    """
    Convert triples to sparse adjacency matrices per relation.

    Parameters
    ----------
    triples : List[Tuple[int, int, int]]
        List of triples.
    ent2idx : dict
        Entity to index mapping.
    rel2idx : dict
        Relation to index mapping.

    Returns
    -------
    List[scipy.sparse.lil_matrix]
        Sparse matrices for each relation.
    """
    n, m = len(ent2idx), len(rel2idx)
    X = [sp.lil_matrix((n, n), dtype=np.float32) for _ in range(m)]
    for h, r, t in triples:
        X[rel2idx[r]][ent2idx[h], ent2idx[t]] = 1.0
    return X


# ---------------------------
# RESCAL Tensor Factorization
# ---------------------------
def rescal_als(X, rank=200, lambda_A=0.1, lambda_R=0.1, max_iter=100, conv=1e-4):
    """
    RESCAL ALS decomposition for knowledge graph.

    Parameters
    ----------
    X : List[scipy.sparse.lil_matrix]
        Sparse adjacency matrices per relation.
    rank : int
        Rank of latent factorization.
    lambda_A, lambda_R : float
        Regularization parameters.
    max_iter : int
        Maximum iterations.
    conv : float
        Convergence tolerance.

    Returns
    -------
    Tuple[np.ndarray, List[np.ndarray]]
        Entity matrix A and relation matrices R.
    """
    n, m = X[0].shape[0], len(X)
    A = np.random.randn(n, rank).astype(np.float32) * 0.1
    R = [np.random.randn(rank, rank).astype(np.float32) * 0.1 for _ in range(m)]
    I_r = np.eye(rank, dtype=np.float32)

    for _ in range(max_iter):
        # Update relation matrices
        AtA = A.T @ A + lambda_R * I_r
        AtA_inv = np.linalg.inv(AtA)
        for k in range(m):
            Ak = X[k].dot(A)
            R[k] = AtA_inv @ (A.T @ Ak) @ AtA_inv

        # Update entity matrix
        numer = np.zeros((n, rank), dtype=np.float32)
        denom = np.zeros((rank, rank), dtype=np.float32)
        for k in range(m):
            XkA = X[k].dot(A)
            XkTA = X[k].T.dot(A)
            numer += XkA @ R[k].T + XkTA @ R[k]
            denom += R[k] @ (A.T @ A) @ R[k].T + R[k].T @ (A.T @ A) @ R[k]

        A_new = np.linalg.solve(denom + lambda_A * I_r, numer.T).T
        if np.linalg.norm(A_new - A) / np.linalg.norm(A) < conv:
            A = A_new
            break
        A = A_new

    return A, R


# ---------------------------
# Scoring and Evaluation
# ---------------------------
def score(A, R, s, r, o):
    """Compute RESCAL score for triple (s, r, o)."""
    return float(A[s, :] @ R[r] @ A[o, :])


def ranking_metrics(A, R, ent2idx, rel2idx, train_triples, test_triples):
    """
    Compute MRR and Hits@10 for link prediction.

    Parameters
    ----------
    A : np.ndarray
        Entity matrix.
    R : List[np.ndarray]
        Relation matrices.
    train_triples, test_triples : List[Tuple[int,int,int]]

    Returns
    -------
    Tuple[float, float]
        Mean reciprocal rank (MRR) and Hits@10.
    """
    train_set = set((ent2idx[h], rel2idx[r], ent2idx[t]) for h, r, t in train_triples)
    hits10, rr = 0, 0
    for h, r, t in test_triples:
        si, ri, oi = ent2idx[h], rel2idx[r], ent2idx[t]

        # Head prediction
        scores_h = [score(A, R, c, ri, oi) if (c, ri, oi) not in train_set or c == si else -np.inf
                    for c in range(len(ent2idx))]
        rank_h = np.argsort(scores_h)[::-1].tolist().index(si) + 1

        # Tail prediction
        scores_t = [score(A, R, si, ri, c) if (si, ri, c) not in train_set or c == oi else -np.inf
                    for c in range(len(ent2idx))]
        rank_t = np.argsort(scores_t)[::-1].tolist().index(oi) + 1

        rank = min(rank_h, rank_t)
        rr += 1 / rank
        if rank <= 10:
            hits10 += 1

    mrr = rr / len(test_triples)
    hits10 = hits10 / len(test_triples)
    return mrr, hits10


def auc_with_negatives(A, R, ent2idx, rel2idx, train_triples, test_triples):
    """
    Compute ROC-AUC with randomly generated negative triples.

    Parameters
    ----------
    A : np.ndarray
    R : List[np.ndarray]

    Returns
    -------
    float
        AUC score.
    """
    n_test = len(test_triples)
    train_set = set((ent2idx[h], rel2idx[r], ent2idx[t]) for h, r, t in train_triples)
    ents = list(ent2idx.values())
    rels = list(rel2idx.values())

    # Generate negatives
    negs = []
    while len(negs) < n_test:
        s, r, o = random.choice(ents), random.choice(rels), random.choice(ents)
        if (s, r, o) not in train_set:
            negs.append((s, r, o))

    # Scores and labels
    y_true, y_score = [], []
    for h, r, t in test_triples:
        si, ri, oi = ent2idx[h], rel2idx[r], ent2idx[t]
        y_true.append(1)
        y_score.append(score(A, R, si, ri, oi))
    for s, r, o in negs:
        y_true.append(0)
        y_score.append(score(A, R, s, r, o))

    return roc_auc_score(y_true, y_score)


# ---------------------------
# Experiment Runner
# ---------------------------
def run_experiment(dataset, rank, seeds):
    """
    Run RESCAL experiments on a dataset with multiple seeds.

    Parameters
    ----------
    dataset : str
    rank : int
    seeds : List[int]

    Returns
    -------
    Tuple of mean and std for MRR, Hits@10, and AUC
    """
    train = load_triples(f"../data/{dataset}/train.edgelist")
    test = load_triples(f"../data/{dataset}/test.edgelist")
    ent2idx, rel2idx = build_mappings(train, test)
    X = triples_to_tensor(train, ent2idx, rel2idx)

    mrrs, hits, aucs = [], [], []
    for seed in tqdm(seeds, desc=f"{dataset}-{rank}", leave=False):
        random.seed(seed)
        np.random.seed(seed)
        A, R = rescal_als(X, rank=rank, lambda_A=0.1, lambda_R=0.1, max_iter=200)
        mrr, hit10 = ranking_metrics(A, R, ent2idx, rel2idx, train, test)
        auc = auc_with_negatives(A, R, ent2idx, rel2idx, train, test)
        mrrs.append(mrr); hits.append(hit10); aucs.append(auc)
        print(f"Seed {seed}: MRR={mrr:.4f}, Hits@10={hit10:.4f}, AUC={auc:.4f}")

    return (np.mean(mrrs), np.std(mrrs),
            np.mean(hits), np.std(hits),
            np.mean(aucs), np.std(aucs))


# ---------------------------
# Main Entry
# ---------------------------
def main():
    datasets = ["yago"]
    ranks = [10, 20, 30]
    seeds = [42, 43, 44]

    results = []
    for ds in tqdm(datasets, desc="Datasets"):
        for r in tqdm(ranks, desc=f"{ds} ranks", leave=False):
            mrr_m, mrr_s, hit_m, hit_s, auc_m, auc_s = run_experiment(ds, r, seeds)
            results.append([ds, r, mrr_m, mrr_s, hit_m, hit_s, auc_m, auc_s])

    # Save results to CSV
    out_path = Path("results_many_many.csv")
    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Dataset", "Rank",
            "MRR_Mean", "MRR_Std",
            "Hits@10_Mean", "Hits@10_Std",
            "AUC_Mean", "AUC_Std"
        ])
        writer.writerows(results)


if __name__ == "__main__":
    main()
