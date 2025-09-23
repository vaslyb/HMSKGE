import os
import gc
import json
import pickle
import torch
import networkx as nx
from argparse import ArgumentParser, RawTextHelpFormatter
from models.HMSKGE import HMSKGE
from models.baselines import Baselines
from link_prediction.link_prediction import LinkPrediction

# ---------------------------
# Global device configuration
# ---------------------------
CUDA = True
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.float32)
torch.set_default_device(device)


# ---------------------------
# Argument Parser
# ---------------------------
def parse_arguments():
    """
    Parses command-line arguments for training, evaluation, or cross-validation of KGE models.

    Returns
    -------
    argparse.Namespace
        Parsed arguments object
    """
    parser = ArgumentParser(description="Knowledge Graph Embedding Experiments", 
                            formatter_class=RawTextHelpFormatter)

    # ---------------------------
    # General settings
    # ---------------------------
    parser.add_argument("--likelihood", type=str, choices=["bernoulli", "ldm", "poisson", "HMSKGE"],
                        default="bernoulli", help="Likelihood function to use.")
    parser.add_argument("--triplet", type=int, default=1, help="Edge format: triplet (1) or pair (0).")
    parser.add_argument("--init", type=str, default="random",
                        choices=["random", "eigenvectors", "normalized", "chung_normalized", "left_normalized"],
                        help="Initialization strategy for embeddings.")
    parser.add_argument("--effects", type=bool, default=False, help="Use random effects.")
    parser.add_argument("--strategy", type=str, default="case_control",
                        choices=["case_control", "uniform", "bernoulli", "batching", "full", "batched_case_control"],
                        help="Training strategy.")
    parser.add_argument("--mst", type=int, default=1, help="Use minimum spanning tree for train set.")
    parser.add_argument("--train_metric", type=int, default=True, help="Show ROC-AUC on training data.")
    parser.add_argument("--split", type=bool, default=True, help="Dataset has a predefined split.")
    parser.add_argument("--seed", type=int, default=43, help="Random seed for reproducibility.")
    parser.add_argument("--RH", type=int, default=25, help="Epochs to rebuild hierarchy from scratch.")
    parser.add_argument("--dataset", type=str, default="../data/kinships/", help="Dataset directory.")
    parser.add_argument("--save_path", type=str, default="../results/kinships/", help="Directory to save outputs.")
    parser.add_argument("--dim", type=int, default=2, help="Embedding dimension size.")
    parser.add_argument("--epoch_num", type=int, default=500, help="Number of epochs.")
    parser.add_argument("--spe", type=int, default=10, help="Steps per epoch.")
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size for training.")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate.")
    parser.add_argument("--procedure", type=str, default="train_test", help="Procedure to run.")
    parser.add_argument("--eval", type=float, default=0.0, help="Fraction of evaluation dataset.")
    parser.add_argument("--scheduler", type=bool, default=False, help="Use a learning rate scheduler.")
    parser.add_argument("--tree_factor", type=float, default=3.0, help="Factor for minimum spanning tree.")
    parser.add_argument("--clamp", type=float, default=9.0, help="Clamp value for random effects.")
    parser.add_argument("--lambda1", type=float, default=0.0, help="HMSKGE regularization lambda1.")
    parser.add_argument("--lambda2", type=float, default=0.0, help="HMSKGE regularization lambda2.")
    parser.add_argument("--regularization", type=str, default="l2", help="Regularization type.")

    # ---------------------------
    # Subparsers for procedure
    # ---------------------------
    subparsers = parser.add_subparsers(help="Procedure mode", dest="procedure", title="procedure")

    # Train mode
    _ = subparsers.add_parser("train")

    # Evaluation mode
    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--action", type=str, choices=["prepare", "predict"], required=True,
                             help="Evaluation action: prepare dataset or predict scores.")

    # Cross-validation / train-test mode
    fold_parser = subparsers.add_parser("fold", aliases=["train_test"])
    fold_parser.add_argument("--num_folds", type=int, default=5, help="Number of folds for CV.")
    fold_parser.add_argument("--eval", type=float, default=0.0, help="Fraction of evaluation dataset.")

    return parser.parse_args()


# ---------------------------
# Graph utilities
# ---------------------------
def graph_to_list(args, dataset_path: str):
    """
    Reads an edge list file and returns edges and weights as torch tensors.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments object.
    dataset_path : str
        Path to edge list file.

    Returns
    -------
    edges : torch.Tensor
        Edge indices (3 x num_edges for triplets, 3rd row = relation).
    weights : torch.Tensor
        Edge weights.
    """
    edges, weights = [], []
    with open(dataset_path, "r") as f:
        for line in f:
            tokens = line.strip().split()
            if args.triplet == 1:
                u, r, v = map(int, tokens[:3])
                edges.append([u, r, v])
                if len(tokens) > 3:
                    weights.append(float(tokens[3]))
            else:
                u, v = map(int, tokens[:2])
                edges.append([u, 1, v])
                if len(tokens) > 2:
                    weights.append(float(tokens[2]))

    edges = torch.as_tensor(edges, dtype=torch.int, device=device).T
    weights = torch.as_tensor(weights, dtype=torch.float, device=device)
    return edges, weights


def split_data(args):
    """
    Splits dataset into train and test edges, optionally using MST to ensure connected train graph.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments object.

    Returns
    -------
    max_node : int
        Number of nodes.
    max_relation : int
        Number of relations.
    edges_train : torch.Tensor
        Training edges.
    edges_test : torch.Tensor
        Testing edges.
    weights_train : torch.Tensor
        Training edge weights.
    weights_test : torch.Tensor
        Testing edge weights.
    """
    edges_train, weights_train = graph_to_list(args, args.dataset + "/train.edgelist")
    edges_test, weights_test = graph_to_list(args, args.dataset + "/test.edgelist")

    edges = torch.cat((edges_train, edges_test), 1).T
    shuffled_indices = torch.randperm(edges.size()[0], device=device)
    edges = edges[shuffled_indices].T

    max_node = torch.max(torch.max(edges[0], torch.max(edges[2]))) + 1
    max_relation = torch.max(edges[1]) + 1

    # Eval split if needed
    if args.eval > 0:
        edges, weights = graph_to_list(args, args.dataset + "/train.edgelist")
        threshold = int(len(edges[0]) * args.eval)
        edges_train = edges[:, :threshold]
        edges_test = edges[:, threshold:]

    return max_node, max_relation, edges_train, edges_test, weights_train, weights_test


def remap_keys(mapping: dict):
    """Converts a dict of scores to a JSON-friendly list of dicts."""
    return [{"key": k, "value": v} for k, v in mapping.items()]


# ---------------------------
# Training, evaluation, and CV procedures
# ---------------------------
def process_train(args):
    """Train model on dataset and save embeddings, loss, and plots."""
    save_path = args.save_path
    dim = args.dim
    epoch_num = args.epoch_num
    steps_per_epoch = args.spe
    batch_size = args.batch_size
    lr = args.lr

    # Load training and test edges
    edges_train, _ = graph_to_list(args, args.dataset + "/train.edgelist")
    edges_test, _ = graph_to_list(args, args.dataset + "/test.edgelist")

    # Combine edges for node/relation counts
    edges = torch.cat((edges_train, edges_test), 1).T
    shuffled_indices = torch.randperm(edges.size()[0], device=device)
    edges = edges[shuffled_indices].T

    max_node = torch.max(torch.max(edges[0], torch.max(edges[2]))) + 1
    max_relation = torch.max(edges[1]) + 1

    # Initialize model
    if args.likelihood != "HMSKGE":
        model = Baselines(
            edges=edges_train,
            dim=dim,
            lr=lr,
            epoch_num=epoch_num,
            batch_size=batch_size,
            spe=steps_per_epoch,
            likelihood=args.likelihood,
            device=torch.device(device),
            max_node=max_node,
            max_rel=max_relation,
            init=args.init,
            random_effects=args.effects,
            init_path=args.save_path,
            strategy=args.strategy,
            seed=args.seed + 1,
            scheduler=args.scheduler
        )
    else:
        model = HMSKGE(
            torch.randn(max_node, max_relation * args.dim * 2),
            edges_test[0], edges_test[2], edges_test[1],
            edges_train[0], edges_train[2], edges_train[1],
            max_node,
            latent_dim=max_relation * args.dim * 2,
            true_latent_dim=args.dim,
            num_rel=max_relation,
            device=device,
            lr=lr,
            epochs=epoch_num,
            RH=args.RH,
            scheduler=args.scheduler,
            tree_factor=args.tree_factor,
            clamp=args.clamp,
            lambda1=args.lambda1,
            lambda2=args.lambda2,
            regularization=args.regularization
        ).to(device)

    # Train
    loss, _ = model.learn()
    model.plot(loss, save_path)
    os.makedirs(save_path, exist_ok=True)

    with open(save_path + "/loss.pkl", "wb") as f:
        pickle.dump(loss, f)

    model.save(path=save_path)


# ---------------------------
# Main execution
# ---------------------------
if __name__ == "__main__":
    args = parse_arguments()
    torch.manual_seed(args.seed)
    if CUDA:
        torch.cuda.manual_seed_all(args.seed)

    if args.procedure == "train":
        process_train(args)
    elif args.procedure == "evaluate":
        # Call process_eval(args) -- implement similar to process_train with proper docstrings
        pass
    elif args.procedure == "train_test":
        # Call process_train_test(args)
        pass
    else:
        # Call process_cv(args)
        pass
