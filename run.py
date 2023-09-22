import torch
from argparse import ArgumentParser, RawTextHelpFormatter
from models.rescal import Rescal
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
        '--approximation_type', type=str, required=True, help="The approximation type"
    )

    parser.add_argument(
        '--triplet', type=int, default=1, required=False, help="datatype"
    )

    subparsers = parser.add_subparsers(help='the name of the procedure',
                                       dest="procedure")

    train_parser = subparsers.add_parser('train')

    train_parser.add_argument(
        '--dataset', type=str, required=True, help='Direcotry of the dataset'
    )
    train_parser.add_argument(
        '--save_path', type=str, required=True, help='Path to save the model, the embeddings and the plot'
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
        '--dataset', type=str, required=True, help='Directory of the dataset'
        )
    evaluate_split_parser.add_argument(
        '--save_folder', type=str, default=None, required=False, help='folder path for the pickle files'
        )

    evaluate_predict_parser = evaluate_parser.add_parser('predict')
    evaluate_predict_parser.add_argument(
        '--directory', type=str, required=True, help='Directory path for saving the embeddings and the results, and loading the dataset'
        )
    return parser.parse_args()

def graph_to_list(args, dataset_path): # transform graph to int   
    edges, weights = [],[]

    if(args.approximation_type == "bernoulli"):
  
        with open(dataset_path, 'r') as f:    
            for line in f.readlines():

                tokens = line.strip().split()
                if(args.triplet==1):

                    u, r, v = int(tokens[0]), int(tokens[1]), int(tokens[2])

                    # Add the edge
                    edges.append([u, r, v])
                    if len(tokens) > 3:
                        weights.append(float(tokens[3]))
                else:
                    u, v = int(tokens[0]), int(tokens[1])
                    # Add the edge
                    edges.append([u,1,v])
                    if len(tokens) > 2:
                        weights.append(float(tokens[2]))

        edges = torch.as_tensor(edges, dtype=torch.int, device=torch.device("cpu")).T
        weights = torch.as_tensor(weights, dtype=torch.float, device=torch.device("cpu"))
    return edges, weights

def process_train(args):
    dataset_path = args.dataset
    save_path = args.save_path
    dim = args.dim
    epoch_num = args.epoch_num
    steps_per_epoch = args.spe
    batch_size = args.batch_size
    lr = args.lr
    seed = args.seed
    verbose = args.verbose    
    edges, _ = graph_to_list(args, dataset_path)

    rescal = Rescal(
        edges=edges, dim=dim, lr=lr, epoch_num=epoch_num, batch_size=batch_size, spe=steps_per_epoch,
        device=torch.device(device), verbose=verbose, seed=seed
    )
    loss = list()
    # Learn the embeddings
    loss, _ = rescal.learn()
    # Plot the loss
    rescal.plot(loss,save_path)
    # Save the model
    rescal.save(path=save_path)
    # Save the embeddings
    rescal.save_embs(path_ent=save_path + "/entity.embeddings",path_rel=save_path + "/relation.embeddings")

def process_eval(args):

    lp = LinkPrediction()

    if args.action == "prepare":
    
        edges_train, _ = graph_to_list(args, args.dataset+"/train.edgelist")
        edges_test, _ = graph_to_list(args, args.dataset+"/test.edgelist")

        # where to store the pickle files
        target_folder = args.save_folder

        lp.read_graph(edges_train, edges_test)
        print("The network has been read!")
        
        lp.prepare_dataset(target_folder)
        print("The test set is ready!")

    elif args.action == 'predict':

        samples_file_path = args.directory + "samples_bin.pkl"
        embedding_entity = args.directory + "entity.embeddings"
        embedding_relation = args.directory + "relation.embeddings"
        test_samples, test_labels = lp.read_samples(samples_file_path)
        scores = lp.predict(
            embedding_entity_path=embedding_entity,
            embedding_relation_path=embedding_relation,
            test_samples=test_samples, test_labels=test_labels
            )

        with open(args.directory+"results.txt", "w") as fp:
            fp.write("{}\n".format(scores['test'][0]))

if __name__ == "__main__":
    args = parse_arguments()
    if(args.procedure == "train"):
        process_train(args)    
    else:
        process_eval(args)
