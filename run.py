import torch
from argparse import ArgumentParser, RawTextHelpFormatter
from models.ldm import LDM
from models.rescal_bernoulli import RESCAL_BE
from link_prediction.link_prediction import *

# Global control for device
CUDA = True
device = "cuda:0" if torch.cuda.is_available() else "cpu"
if (CUDA) and (device == "cuda:0"):
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
else:
    torch.set_default_tensor_type('torch.FloatTensor')


def parse_arguments():
    parser = ArgumentParser(description="Examples: \n",
                            formatter_class=RawTextHelpFormatter)

    parser.add_argument(
        '--model_type', type=str, required=True, help="The model's name"
    )

    subparsers = parser.add_subparsers(help='the name of the procedure',
                                       dest="procedure")

    train_parser = subparsers.add_parser('train')

    train_parser.add_argument(
        '--dataset', type=str, required=True, help='Direcotry of the dataset'
    )
    train_parser.add_argument(
        '--model_path', type=str, required=True, help='Path to save the model'
    )
    train_parser.add_argument(
        '--embed_path', type=str, required=True, help='Path to save the embeddings'
    )  
    train_parser.add_argument(
        '--dim', type=int, default=2, required=False, help='Dimension size of the embeddings'
    )
    train_parser.add_argument(
        '--epoch_num', type=int, default=500, required=False, help='Number of epochs'
    )
    train_parser.add_argument(
        '--spe', type=int, default=10, required=False, help='Number of steps per epoch'
    )
    train_parser.add_argument(
        '--batch_size', type=int, default=100, required=False, help='Batch size'
    )
    train_parser.add_argument(
        '--lr', type=float, default=0.1, required=False, help='Learning rate'
    )
    train_parser.add_argument(
        '--seed', type=int, default=19, required=False, help='Seed value to control the randomization'
    )
    train_parser.add_argument(
        '--verbose', type=bool, default=1, required=False, help='Verbose'
    )

    evaluate_parser = subparsers.add_parser('evaluate')
    evaluate_parser = evaluate_parser.add_subparsers(help='action in evaluation',
                                                 dest="action")

    evaluate_split_parser = evaluate_parser.add_parser('prepare')

    evaluate_split_parser.add_argument(
        '--dataset', type=str, required=True, help='Direcotry of the dataset'
        )
    evaluate_split_parser.add_argument(
        '--test_folder', type=str, default=None, required=False, help='folder path for the pickle files'
        )

    evaluate_predict_parser = evaluate_parser.add_parser('predict')
    evaluate_predict_parser.add_argument(
        '--emb', type=str, required=True, help='Embedding file path'
        )
    evaluate_predict_parser.add_argument(
        '--sample_file', type=str, required=True, help='pickle samples file path'
        )
    evaluate_predict_parser.add_argument(
        '--output_file', type=str, default=None, required=False, help='output pickle file path'
        )

    evaluate_predict_parser = evaluate_parser.add_parser('read')
    evaluate_predict_parser.add_argument(
        '--input_file', type=str, required=True, help='The input file in pickle file format'
        )
    evaluate_predict_parser.add_argument(
        '--set', type=str, default='testing', required=False, choices=['training', 'testing'], help='Show the scores for testing or training set.'
        )

    return parser.parse_args()

def graph_to_int(args, dataset_path): # transform graph to int   

    if(args.model_type == "rescal_bernoulli"):

        mapping_entities = {}
        mapping_relations = {}     
        edges, weights = [],[]

        with open(dataset_path, 'r') as f:    
            for line in f.readlines():

                tokens = line.strip().split()
                entities = [tokens[0],tokens[2]]
                relations = [tokens[1]]

                for word in entities:
                    if word not in mapping_entities:
                        mapping_entities[word] = len(mapping_entities)
                for word in relations:
                    if word not in mapping_relations:
                        mapping_relations[word] = len(mapping_relations)               

                u, r, v = int(mapping_entities[tokens[0]]), int(mapping_relations[tokens[1]]), int(mapping_entities[tokens[2]])

                # Add the edge
                edges.append([u, r, v])
                if len(tokens) > 3:
                    weights.append(float(tokens[3]))

        edges = torch.as_tensor(edges, dtype=torch.int, device=torch.device("cpu")).T
        weights = torch.as_tensor(weights, dtype=torch.float, device=torch.device("cpu"))
            
    return edges, weights

def process_train(args):

    dataset_path = args.dataset
    model_path = args.model_path
    dim = args.dim
    epoch_num = args.epoch_num
    steps_per_epoch = args.spe
    batch_size = args.batch_size
    lr = args.lr
    seed = args.seed
    verbose = args.verbose    
    edges, weights = graph_to_int(args, dataset_path)

    rescal_be = RESCAL_BE(
        edges=edges, dim=dim, lr=lr, epoch_num=epoch_num, batch_size=batch_size, spe=steps_per_epoch,
        device=torch.device(device), verbose=verbose, seed=seed
    )

    # Learn the embeddings
    rescal_be.learn()
    # Save the model
    rescal_be.save(path=model_path)
    # Save the embeddings
    rescal_be.save_embs(path=args.embed_path)

def process_eval(args):

    params = {}

    lp = LinkPrediction()

    if args.action == "prepare":
    
        edges_train, _ = graph_to_int(args, args.dataset+"/train.edgelist")
        edges_test, _ = graph_to_int(args, args.dataset+"/test.edgelist")

        # where to store the pickle files
        target_folder = args.test_folder

        lp.read_graph(edges_train, edges_test)
        print("The network has been read!")
        
        lp.prepare_dataset(target_folder)
        print("The test set is ready!")

    elif args.action == 'predict':

        samples_file_path = args.sample_file
        embedding_file = args.emb

        train_samples, train_labels, test_samples, test_labels = lp.read_samples(samples_file_path)
        scores = lp.predict(embedding_file_path=embedding_file,
                            train_samples=train_samples, train_labels=train_labels,
                            test_samples=test_samples, test_labels=test_labels)

        if args.output_file is not None:

            with open(args.output_file, "w") as fp:
                for op in ["hadamard", "average", "l1", "l2"]:    
                    fp.write("{} {}\n".format(op, scores[op]['test'][0]))
        else:
            print(scores)

    elif args.action == 'read':

        input_file_path = args.input_file
        pf = pickle.load(open(input_file_path, 'rb'))

        total_scores = pf #pf[0]

        for metric in total_scores:
            print("{}: {}".format(metric, total_scores[metric][args.set][0]))

if __name__ == "__main__":
    args = parse_arguments()
    if(args.procedure == "train"):
        process_train(args)    
    else:
        process_eval(args)
