import torch
import json
import pickle
import networkx as nx
import gc
import os
from argparse import ArgumentParser, RawTextHelpFormatter
from models.HMSKGE import HMSKGE
from models.baselines import Baselines
from link_prediction.link_prediction import LinkPrediction

# ------------------------------
# Global device configuration
# ------------------------------
CUDA = True
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.float32)
torch.set_default_device(device)

# ------------------------------
# Argument Parsing
# ------------------------------
def parse_arguments():
    """
    Parse command line arguments for training, evaluation, and cross-validation.
    """
    parser = ArgumentParser(description="HMSKGE main script", formatter_class=RawTextHelpFormatter)

    # ------------------------------
    # General model arguments
    # ------------------------------
    parser.add_argument("--likelihood", type=str, choices=["bernoulli", "ldm", "poisson", "HMSKGE"], default="bernoulli", help="Likelihood function")
    parser.add_argument("--triplet", type=int, default=1, help="Datatype (triplet or edge list)")
    parser.add_argument("--init", type=str, default="random", choices=["random", "eigenvectors", "normalized", "chung_normalized", "left_normalized"], help="Initialization method")
    parser.add_argument("--effects", type=bool, default=False, help="Use random effects")
    parser.add_argument("--strategy", type=str, default="case_control", choices=["case_control", "uniform", "bernoulli", "batching", "full", "batched_case_control"], help="Training strategy")
    parser.add_argument("--mst", type=int, default=1, help="Use MST to ensure connected train graph")
    parser.add_argument("--train_metric", type=int, default=True, help="Compute ROC-AUC on training set")
    parser.add_argument("--split", type=bool, default=True, help="Dataset has predefined split")
    parser.add_argument("--seed", type=int, default=43, help="Random seed")
    parser.add_argument("--RH", type=int, default=25, help="Epochs to rebuild hierarchy from scratch")

    # ------------------------------
    # Dataset and saving
    # ------------------------------
    parser.add_argument("--dataset", type=str, default="../data/kinships/", help="Path to dataset folder")
    parser.add_argument("--save_path", type=str, default="../results/kinships/", help="Path to save results and embeddings")

    # ------------------------------
    # Model hyperparameters
    # ------------------------------
    parser.add_argument("--dim", type=int, default=2, help="Embedding dimension")
    parser.add_argument("--epoch_num", type=int, default=500, help="Number of epochs")
    parser.add_argument("--spe", type=int, default=10, help="Steps per epoch")
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--scheduler", type=bool, default=False, help="Use scheduler")
    parser.add_argument("--tree_factor", type=float, default=3, help="MST factor")
    parser.add_argument("--clamp", type=float, default=9.0, help="Clamp value for random effects")
    parser.add_argument("--lambda1", type=float, default=0.0, help="HMSKGE regularization lambda1")
    parser.add_argument("--lambda2", type=float, default=0.0, help="HMSKGE regularization lambda2")
    parser.add_argument("--regularization", type=str, default="l2", help="Regularization type")

    # ------------------------------
    # Procedures
    # ------------------------------
    parser.add_argument("--procedure", type=str, default="train_test", help="Procedure: train, evaluate, train_test, fold")
    parser.add_argument("--eval", type=float, default=0.0, help="Evaluate model on test set")

    # Subparsers
    subparsers = parser.add_subparsers(help="Procedure", dest="procedure")

    # Train subparser
    _ = subparsers.add_parser("train")

    # Evaluate subparser
    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--action", type=str, required=True, choices=["prepare", "predict"], help="Evaluation action")

    # Cross-validation / train-test
    fold_parser = subparsers.add_parser("fold", aliases=["train_test"])
    fold_parser.add_argument("--num_folds", type=int, default=5, help="Number of folds")
    fold_parser.add_argument("--eval", type=float, default=0.0, help="Evaluate model on testing set")

    return parser.parse_args()

# ------------------------------
# Graph utilities
# ------------------------------
def graph_to_list(args, dataset_path: str):
    """
    Read edgelist from file and convert to torch tensors.
    """
    edges, weights = [], []
    with open(dataset_path, "r") as f:
        for line in f.readlines():
            tokens = line.strip().split()
            if args.triplet == 1:
                u, r, v = int(tokens[0]), int(tokens[1]), int(tokens[2])
                edges.append([u, r, v])
                if len(tokens) > 3:
                    weights.append(float(tokens[3]))
            else:
                u, v = int(tokens[0]), int(tokens[1])
                edges.append([u, 1, v])
                if len(tokens) > 2:
                    weights.append(float(tokens[2]))
    edges = torch.as_tensor(edges, dtype=torch.int, device=device).T
    weights = torch.as_tensor(weights, dtype=torch.float, device=device)
    return edges, weights

def split_data(args):
    """
    Perform train/test split using MST or predefined split.
    """
    edges_train, weights_train = graph_to_list(args, args.dataset + "/train.edgelist")
    edges_test, weights_test = graph_to_list(args, args.dataset + "/test.edgelist")

    edges = torch.cat((edges_train, edges_test), 1).T
    shuffled_indices = torch.randperm(edges.size()[0], device=device)
    edges = edges[shuffled_indices].T
    edges_transposed = edges.T

    max_node = torch.max(torch.max(edges[0], torch.max(edges[2]))) + 1
    max_relation = torch.max(edges[1]) + 1

    # Handle different splitting strategies
    if args.eval > 0:
        edges, weights = graph_to_list(args, args.dataset + "/train.edgelist")
        threshold = int(len(edges[0]) * args.eval)
        edges_train, edges_test = edges[:, :threshold], edges[:, threshold:]
    elif not args.split:
        if args.mst == 1:
            # Build MST for connected train graph
            edgelist = [[int(sublist[0]), int(sublist[2])] for sublist in edges.T]
            G = nx.Graph()
            G.add_edges_from(edgelist)
            T = nx.minimum_spanning_tree(G)
            nodes1_select, nodes2_select, _ = zip(*T.edges(data=True))

            edges_solid_transposed = [
                lst.tolist()
                for lst in edges_transposed
                if ((lst[0] in nodes1_select and lst[2] in nodes2_select) or
                    (lst[0] in nodes2_select and lst[2] in nodes1_select))
            ]
            edges_solid = torch.tensor(edges_solid_transposed, dtype=torch.int32).T

            edges_fluid_transposed = [
                lst.tolist()
                for lst in edges_transposed
                if ((lst[0] not in nodes1_select or lst[2] not in nodes2_select) and
                    (lst[0] not in nodes2_select or lst[2] not in nodes1_select))
            ]
            edges_fluid = torch.tensor(edges_fluid_transposed, dtype=torch.int32).T

            fold_num = max((int((10 * len(edges_fluid[0])) / len(edges[0]))), 1)
            fold_size = int(len(edges_fluid[0]) / fold_num)
        else:
            fold_num = args.num_folds
            fold_size = int(len(edges[0]) / fold_num)

        # Create splits for cross-validation
        if fold_num != 1:
            splits = list(map(lambda x: x.to(device), torch.split(edges_fluid if args.mst == 1 else edges, fold_size, dim=1)))
            init_edge = torch.cat([splits[i % fold_num] for i in range(fold_num-1)], dim=1)
            edges_train = torch.cat((edges_solid, init_edge), dim=1) if args.mst == 1 else init_edge
            edges_test = splits[fold_num-1]
        elif (len(edges_fluid[0]) * 10) > (len(edges[0])):
            edges_train, edges_test = edges_solid, edges_fluid

    return max_node, max_relation, edges_train, edges_test, weights_train, weights_test

def remap_keys(mapping):
    """
    Convert dictionary mapping to a list of key-value dicts.
    """
    return [{"key": k, "value": v} for k, v in mapping.items()]

# ------------------------------
# Model execution functions
# ------------------------------
def build_model(args, edges_train, edges_test, max_node, max_relation, dim=None, init=None):
    """
    Initialize the HMSKGE or baseline model based on likelihood.
    """
    dim = dim or args.dim
    init = init or args.init
    lr = args.lr
    epoch_num = args.epoch_num
    batch_size = args.batch_size
    spe = args.spe

    if args.likelihood != "HMSKGE":
        return Baselines(
            edges=edges_train,
            dim=dim,
            lr=lr,
            epoch_num=epoch_num,
            batch_size=batch_size,
            spe=spe,
            likelihood=args.likelihood,
            device=device,
            max_node=max_node,
            max_rel=max_relation,
            init=init,
            random_effects=args.effects,
            init_path=args.save_path,
            strategy=args.strategy,
            seed=args.seed + 1,
            scheduler=args.scheduler,
            tree_factor=args.tree_factor,
            clamp=args.clamp,
            lambda1=args.lambda1,
            lambda2=args.lambda2,
            regularization=args.regularization
        )
    else:
        return HMSKGE(
            torch.randn(max_node, max_relation * args.dim * 2),
            edges_test[0],
            edges_test[2],
            edges_test[1],
            edges_train[0],
            edges_train[2],
            edges_train[1],
            max_node,
            latent_dim=max_relation * args.dim * 2,
            true_latent_dim=args.dim,
            num_rel=max_relation,
            non_sparse_i=None,
            non_sparse_j=None,
            sparse_i_rem=None,
            sparse_j_rem=None,
            CVflag=True,
            graph_type="undirected",
            missing_data=False,
            device=device,
            LP=False,
            lr=lr,
            epochs=epoch_num,
            RH=args.RH,
            seed=args.seed,
            scheduler=args.scheduler,
            tree_factor=args.tree_factor,
            clamp=args.clamp,
            lambda1=args.lambda1,
            lambda2=args.lambda2,
            regularization=args.regularization
        ).to(device)

# ------------------------------
# Main procedures
# ------------------------------
def process_train(args):
    """
    Train model on full training set.
    """
    max_node, max_relation, edges_train, edges_test, _, _ = split_data(args)
    model = build_model(args, edges_train, edges_test, max_node, max_relation)

    loss, _ = model.learn()
    model.plot(loss, args.save_path)
    os.makedirs(args.save_path, exist_ok=True)
    with open(args.save_path + "/loss.pkl", "wb") as file:
        pickle.dump(loss, file)
    model.save(path=args.save_path)

def process_eval(args):
    """
    Prepare dataset or predict using trained embeddings.
    """
    lp = LinkPrediction(args.seed + 2)
    if args.action == "prepare":
        edges_train, _ = graph_to_list(args, args.dataset + "/train.edgelist")
        edges_test, _ = graph_to_list(args, args.dataset + "/test.edgelist")
        lp.read_graph(edges_train, edges_test)
        lp.prepare_dataset(args.save_path, 0)
        print("Test set is ready!")
    elif args.action == "predict":
        samples_file_path = args.save_path + "samples.pkl"
        embedding_entity = args.save_path + "entity.embeddings"
        embedding_relation = args.save_path + "relation.embeddings"
        test_samples, test_labels = lp.read_samples(samples_file_path)
        beta = args.save_path + "beta.embeddings" if args.effects else None
        gamma = args.save_path + "gamma.embeddings" if args.effects else None
        scores = lp.predict(
            embedding_entity_path=embedding_entity,
            embedding_relation_path=embedding_relation,
            test_samples=test_samples,
            test_labels=test_labels,
            fold=1,
            beta=beta,
            gamma=gamma
        )
        with open(args.save_path + "results.json", "w") as f:
            json.dump(scores, f, indent=4)

def process_train_test(args):
    """
    Train on full train set and test on full test set.
    """
    max_node, max_relation, edges_train, edges_test, _, _ = split_data(args)
    model = build_model(args, edges_train, edges_test, max_node, max_relation)
    loss, _ = model.learn()
    model.plot(loss, args.save_path)
    os.makedirs(args.save_path, exist_ok=True)
    with open(args.save_path + "/loss.pkl", "wb") as file:
        pickle.dump(loss, file)
    
    # Prepare predictions
    embedding_entity, embedding_relation, embedding_V, embedding_Q, beta, gamma = model.get_params()
    lp = LinkPrediction(args.seed + 2)
    lp.read_graph(edges_train, edges_test)
    test_samples, test_labels, train_samples, train_labels = lp.prepare_dataset("", 1)
    scores = lp.predict(
        embedding_entity=embedding_entity,
        embedding_relation=embedding_relation,
        fold=1,
        test_samples=test_samples,
        test_labels=test_labels,
        train_samples=train_samples,
        train_labels=train_labels,
        beta=beta,
        gamma=gamma,
        embedding_Q=embedding_Q,
        embedding_V=embedding_V
    )
    with open(args.save_path + "/results.json", "w") as f:
        json.dump(scores, f, indent=4)
    model.save(path=args.save_path)

# ------------------------------
# Entry point
# ------------------------------
if __name__ == "__main__":
    args = parse_arguments()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.procedure == "train":
        process_train(args)
    elif args.procedure == "evaluate":
        process_eval(args)
    elif args.procedure == "train_test":
        process_train_test(args)
    else:
        # Cross-validation or fold procedure
        raise NotImplementedError("Cross-validation procedure is not implemented in this script")
