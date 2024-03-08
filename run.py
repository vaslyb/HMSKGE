import torch
from argparse import ArgumentParser, RawTextHelpFormatter
from models.smkge import RESCAL_SMKGE
from models.rescal import RESCAL_ALS
from link_prediction.link_prediction import *
import json
import pickle
import networkx as nx
import gc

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
    # General settings
    parser.add_argument(
        '--likelihood', type=str, choices=['bernoulli','ldm','poisson'], required=True, help="The propability function"
    )
    parser.add_argument(
        '--triplet', type=int, default=1, required=False, help="Datatype"
    )
    parser.add_argument(
        '--init', type=str, default="random",choices=['random','eigenvectors','normalized','chung_normalized','left_normalized'], required=False, help="How to initialise your model"
    )
    parser.add_argument(
        '--effects', type=bool, default=False, required=False, help="Whether to use random effects or not"
    )
    parser.add_argument(
        '--strategy', type=str, default="full", choices=['case_control','uniform','bernoulli','batching','full'], required=False, help="The strategy of training"
    )
    parser.add_argument(
        '--mst', type=int, default=1, required=False, help="If we use minimum spanning tree for calculating the training set"
    )
    parser.add_argument(
        '--train_metric', type=int, default=True, required=False, help="Show ROC-AUC in training data"
    )
    parser.add_argument(
        '--split', type=bool, default=False, required=False, help="If the dataset has certain split"
    )
    parser.add_argument(
        '--seed', type=int, default=43, required=False, help="Seed for the random processes"
    )
    parser.add_argument(
        '--cluster_num', type=int, default=4, required=False, help="The number of clusters for smkge"
    )    
    parser.add_argument(
        '--patience', type=int, default=200, required=False, help="Parameter for early stopping"
    ) 
    subparsers = parser.add_subparsers(help='the name of the procedure', dest="procedure")

    # Training mode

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

    # Evaluation mode
    evaluate_parser = subparsers.add_parser('evaluate')
    evaluate_parser = evaluate_parser.add_subparsers(help='action in evaluation', dest="action")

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
    
    # Cross validation mode / train-test mode
    fold_parser = subparsers.add_parser('fold', aliases=['train_test'])

    fold_parser.add_argument(
        '--dataset', type=str, required=True, help='Direcotry of the dataset'
    )
    fold_parser.add_argument(
        '--save_path', type=str, required=True, help='Path to save the model, the embeddings and the plot'
    ) 
    fold_parser.add_argument(
        '--dim', type=int, default=2, required=False, help='Dimension size of the embeddings'
    )
    fold_parser.add_argument(
        '--epoch_num', type=int, default=500, required=False, help='Number of epochs'
    )
    fold_parser.add_argument(
        '--spe', type=int, default=10, required=False, help='Number of steps per epoch'
    )
    fold_parser.add_argument(
        '--batch_size', type=int, default=100, required=False, help='Batch size'
    )
    fold_parser.add_argument(
        '--lr', type=float, default=0.1, required=False, help='Learning rate'
    )
    fold_parser.add_argument(
        '--num_folds', type=int, default=5, required=False, help='The number of folds'
    )
    fold_parser.add_argument(
        '--eval', type=float, default=0.0, required=False, help='Whether we evaluate the model or not'
    )
    return parser.parse_args()

def process_train(args):

    # Train the model and save the embeddings
    dataset_path = args.dataset
    save_path = args.save_path
    dim = args.dim
    epoch_num = args.epoch_num
    steps_per_epoch = args.spe
    batch_size = args.batch_size
    lr = args.lr 
    edges_train, _ = graph_to_list(args, dataset_path+"/train.edgelist")
    edges_test, _ = graph_to_list(args, dataset_path+"/test.edgelist")
    edges = torch.cat((edges_train,edges_test),1).T
    max_node = torch.max(torch.max(edges[0],torch.max(edges[2])))+1
    max_relation = torch.max(edges[1])+1

    if(args.likelihood == "als"):

        # Transform data to desirable format, list of sparse matrices
        T = transform_data_to_list(edges_train, max_node, max_relation)

        rescal = RESCAL_ALS(T, dim, init='nvecs', conv=1e-3, lambda_A=10, lambda_R=10)

        embedding_entity, embedding_relation = rescal.als()
        embedding_relation = torch.stack(embedding_relation, dim = 0).reshape(dim, max_relation, dim)
        
        with open(save_path, 'w') as f:
            f.write(f"{max_node} {dim}\n")
            for i in range(max_node):
                f.write("{} {}\n".format(i, ' '.join(str(float(value)) for value in embedding_entity[i, :])))
        with open(save_path, 'w') as f:
            torch.save(embedding_relation, save_path)
    else:
        # Initialize the model
        rescal = RESCAL_SMKGE(
            edges=edges_train, dim=dim, lr=lr, epoch_num=epoch_num, batch_size=batch_size
            , spe=steps_per_epoch, likelihood=args.likelihood, device=torch.device(device),
            max_node=max_node, max_rel=max_relation, init=args.init, random_effects=args.effects,
            init_path = args.save_path, strategy = args.strategy, seed=args.seed+1, cluster=args.cluster_num, 
            patience= args.patience
        )

        # Learn the embeddings
        loss, _ = rescal.learn()    
        # Plot the loss
        rescal.plot(loss, save_path)
        # Save the loss
        with open(save_path + "/loss.pkl", 'wb') as file:
            pickle.dump(loss, file)
        # Save the model
        rescal.save(path=save_path)
        if(args.effects):
            rescal.save_embs(path_ent=save_path + "/entity.embeddings",path_rel=save_path + "/relation.embeddings", path_beta=save_path + "/beta.embeddings", path_gamma=save_path + "/gamma.embeddings")
        else:
            # Save the embeddings
            rescal.save_embs(path_ent=save_path + "/entity.embeddings",path_rel=save_path + "/relation.embeddings")

def process_eval(args):

    # Preparing the dataset by creating negative samples 
    # equal to the number of positive samples and then 
    # predicting their probabilities with the trained model
    
    lp = LinkPrediction(args.seed+2)

    if args.action == "prepare":
        
        edges_train, _ = graph_to_list(args, args.dataset+"/train.edgelist")
        edges_test, _ = graph_to_list(args, args.dataset+"/test.edgelist")

        # where to store the pickle files
        target_folder = args.save_folder

        lp.read_graph(edges_train, edges_test)
        print("The network has been read!")
        
        lp.prepare_dataset(target_folder,0)
        print("The test set is ready!")

    elif args.action == 'predict':

        samples_file_path = args.directory + "samples.pkl"
        embedding_entity = args.directory + "entity.embeddings"
        embedding_relation = args.directory + "relation.embeddings"
        test_samples, test_labels = lp.read_samples(samples_file_path)
        embedding_beta = args.directory + "beta.embeddings" if args.effects else None
        embedding_gamma = args.directory + "gamma.embeddings" if args.effects else None         
        scores = lp.predict(
            embedding_entity_path=embedding_entity,
            embedding_relation_path=embedding_relation,
            test_samples=test_samples, 
            test_labels=test_labels,
            fold=1, beta = embedding_beta, 
            gamma = embedding_gamma
            )

        json_string = json.dumps(scores, indent=4)  

        with open(args.save_path+"results.json", "w") as json_file:
            json_file.write(json_string)    

def process_cv(args):

    # For cv we divide the dataset to train and test set 
    # based on the condition that the train set will be connected
    # then we apply cross-validation to define the the dimenions
    # and then apply it to test set with the best dimension

    # Gridsearch for the best dimension
    dims = [1,2,3,4,8,16,32,64,128]
 
    # Gridsearch for the best initialization
    initializations = ["eigenvectors", "chung_normalized", "random", "normalized", "left_normalized"]
   
    epoch_num = args.epoch_num
    steps_per_epoch = args.spe
    batch_size = args.batch_size
    lr = args.lr
    # Make the train-test split based on minimum spanning tree or certain split in the dataset
    max_node, max_relation, edges_train, edges_test,_,_ = split_data(args)
    
    fold_size = int(len(edges_train[0])/args.num_folds)
    splits = list()
    splits = list(map(lambda x: x.to(device),torch.split(edges_train, fold_size, dim=1)))

    scores_search = {}
    for initialization in initializations:
        total_scores = dict()
        for dim in dims:
            try:
                if(dim+1 <= max_node): # We cannot have more dimensions than nodes because of the initialization techniques
                    fold_num = args.num_folds
                    total_scores[dim] = 0
                    print("Initialization: ", initialization)
                    print("Dimension: ", dim)
                    
                    # Cross-validation in the training set
                    for num_fold in range(args.num_folds):
                        init_edge = torch.tensor([],dtype=torch.int) 
                        for i in range((args.num_folds-1)):
                            init_edge = torch.cat((init_edge,splits[(i+num_fold)%args.num_folds]),dim=1)
                        edges_train_fold = init_edge
                        edges_val_fold = splits[(num_fold + args.num_folds-1)%args.num_folds]
                                
                        print("Fold: ", num_fold)

                        # Initialize the model
                        rescal = RESCAL_SMKGE(
                            edges=edges_train_fold, dim=dim, lr=lr, epoch_num=epoch_num, batch_size=batch_size
                            , spe=steps_per_epoch, likelihood=args.likelihood, device=torch.device(device),
                            max_node=max_node, max_rel=max_relation, init=initialization, random_effects=args.effects,
                            init_path = args.save_path, strategy = args.strategy, seed=args.seed+1, cluster=args.cluster_num
                            , patience= args.patience
                        )

                        # Learn the embeddings
                        loss, _ = rescal.learn()

                        # Check if loss is nan/inf
                        if(loss==-1):
                            fold_num -= 1
                            continue  
                                
                        # Get the embeddings
                        embedding_entity, embedding_relation, embedding_V, embedding_Q, beta, gamma = rescal.get_params()

                        lp = LinkPrediction(args.seed+2)

                        lp.read_graph(edges_train_fold, edges_val_fold)
                        
                        # Create test set
                        val_samples_fold, val_labels_fold, train_samples_fold, train_labels_fold = lp.prepare_dataset(_,1)
                        
                        scores = lp.predict(
                            embedding_entity=embedding_entity,
                            embedding_relation=embedding_relation,
                            fold=1, test_samples=val_samples_fold, test_labels=val_labels_fold,
                            train_samples=train_samples_fold, train_labels=train_labels_fold
                            ,beta = beta, gamma = gamma, embedding_Q = embedding_Q,
                            embedding_V = embedding_V
                            )
                        
                        total_scores[dim] = scores['ROC-AUC'] + total_scores[dim]

                        # Empty the cache manually
                        for p in rescal.parameters():
                            if p.grad is not None:
                                del p.grad 
                        del rescal, lp
                        torch.cuda.empty_cache()
                        gc.collect()
                        
                    total_scores[dim] = total_scores[dim]/fold_num if fold_num!=0 else 0
                    
                    scores_search[(initialization,dim)] = total_scores[dim]
                    
            except RuntimeError as e:
                if 'out of memory' in str(e):
                    print(str(e))
                    # Emtpty the cache
                    if(rescal!='None'):
                        for p in rescal.parameters():
                            if p.grad is not None:
                                del p.grad  
                        del rescal
                        torch.cuda.empty_cache()   
                        gc.collect() 
                    continue
                else:
                    raise e
        
    best_hyper = max(scores_search, key=scores_search.get)
    best_dim = best_hyper[1]
    best_init = best_hyper[0]
    print("Best dimension: ", best_dim)
    print("Best initialization: ", best_init)
    
    # Run the model with the best hyperparameters
    
    # Initialize the model
    rescal = RESCAL_SMKGE(
        edges=edges_train, dim=best_dim, lr=lr, epoch_num=epoch_num, batch_size=batch_size
        , spe=steps_per_epoch, likelihood=args.likelihood, device=torch.device(device),
        max_node=max_node, max_rel=max_relation, init=best_init, random_effects=args.effects,
        init_path = args.save_path, strategy = args.strategy, seed=args.seed+1, cluster=args.cluster_num
        , patience = args.patience
    )

    # Learn the embeddings
    loss, _ = rescal.learn()

    rescal.plot(loss, args.save_path)
    with open(args.save_path + "/loss.pkl", 'wb') as file:
        pickle.dump(loss, file)
            
    # Get the embeddings
    embedding_entity, embedding_relation, embedding_V, embedding_Q, beta, gamma = rescal.get_params()

    lp = LinkPrediction(args.seed+2)

    lp.read_graph(edges_train, edges_test)

    # Create test set
    test_samples, test_labels, train_samples, train_labels_ = lp.prepare_dataset(_,1)

    scores = lp.predict(
        embedding_entity=embedding_entity,
        embedding_relation=embedding_relation,
        fold=1, test_samples=test_samples, test_labels=test_labels,
        train_samples=train_samples, train_labels=train_labels_
        ,beta = beta, gamma = gamma, embedding_Q = embedding_Q,
        embedding_V = embedding_V
        )
    scores['Best Dimension'] = best_dim
    scores['Best Initialization'] = best_init    

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path) 

    json_string = json.dumps(remap_keys(scores_search), indent=4)  

    with open(args.save_path+"results.json", "w") as json_file:
        json_file.write(json_string)  

    json_string = json.dumps(scores, indent=4)  

    with open(args.save_path+"best_results.json", "w") as json_file:
        json_file.write(json_string)   
    
def process_train_test(args):
    
    # We train the model on the whole training set 
    # and we test it on the whole test set the split 
    # is done based on Minimum Spanning Tree
    # or if there is a certain split in the dataset
    # we use it. We can also train the model with  
    # the train set and evaluate it with the eval set
    # if args.eval > 0.0
    
    dim = args.dim
    epoch_num = args.epoch_num
    steps_per_epoch = args.spe
    batch_size = args.batch_size
    lr = args.lr

    max_node, max_relation, edges_train, edges_test, weight_train, weight_test = split_data(args)
    if(args.likelihood == "als"):

        T = transform_data_to_list(edges_train, max_node, max_relation)
            
        # Calculate the embeddings with ALS      
        rescal = RESCAL_ALS(T, dim, init='nvecs', lambda_A=42, lambda_R=0)
        embedding_entity, embedding_relation = rescal.als()
        embedding_relation = torch.stack(embedding_relation, dim = 0).reshape(dim, max_relation, dim)
        embedding_V, embedding_Q, beta, gamma = None, None, None, None
    else:
        # Initialize the model
        rescal = RESCAL_SMKGE(
            edges=edges_train, dim=dim, lr=lr, epoch_num=epoch_num, batch_size=batch_size
            , spe=steps_per_epoch, likelihood=args.likelihood, device=torch.device(device),
            max_node=max_node, max_rel=max_relation, init=args.init, random_effects=args.effects,
            init_path = args.save_path, strategy = args.strategy, seed=args.seed+1, cluster=args.cluster_num
            , patience = args.patience, weights=weight_train
        )

        # Learn the embeddings
        loss, _ = rescal.learn()
        if(loss!=-1):
            rescal.plot(loss,args.save_path)
        with open(args.save_path + "/loss.pkl", 'wb') as file:
            pickle.dump(loss, file)
                
        # Get the embeddings
        embedding_entity, embedding_relation, embedding_V, embedding_Q, beta, gamma = rescal.get_params()

    lp = LinkPrediction(args.seed+2)

    lp.read_graph(edges_train, edges_test)
    
    # Create test set
    test_samples, test_labels, train_samples, train_labels = lp.prepare_dataset("",1)
    
    # Make the predictions
    if(args.train_metric):
        scores = lp.predict(
            embedding_entity=embedding_entity,
            embedding_relation=embedding_relation,
            fold=1, test_samples=test_samples, test_labels=test_labels,
            train_samples=train_samples, train_labels=train_labels
            ,beta = beta, gamma = gamma, embedding_Q = embedding_Q,
            embedding_V = embedding_V
            )
    else:
        scores = lp.predict(
            embedding_entity=embedding_entity,
            embedding_relation=embedding_relation,
            fold=1, test_samples=test_samples, test_labels=test_labels,
            beta = beta, gamma = gamma, embedding_Q = embedding_Q,
            embedding_V = embedding_V
            )

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path) 

    json_string = json.dumps(scores, indent=4)  

    with open(args.save_path+"/results.json", "w") as json_file:
        json_file.write(json_string)

def graph_to_list(args, dataset_path):

    # Read the graph to a list
    edges, weights = [],[]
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

    edges = torch.as_tensor(edges, dtype=torch.int, device=device).T
    weights = torch.as_tensor(weights, dtype=torch.float, device=device)
    return edges, weights

def transform_data_to_list(edges_train, max_node, max_relation):
    
    # Transform data to desirable format, list of sparse matrices
    triplets_by_relation = {}
    for subject, relation, object in edges_train.T:
        if int(relation) not in triplets_by_relation:
            triplets_by_relation[int(relation)] = []
        triplets_by_relation[int(relation)].append((subject, object))
    if len(triplets_by_relation)!=max_relation:
        for i in range(max_relation):
            if i not in triplets_by_relation:
                triplets_by_relation[i] = [-1,-1]
    T = list()
    for relation, relation_triplets in triplets_by_relation.items():
        if relation_triplets[0] == -1:

            sparse_torch = torch.sparse.FloatTensor(*torch.Size([max_node , max_node]))
            T.append(sparse_torch)
        else:
            # Extract row indices, column indices, and data for the sparse matrix
            rows, cols = zip(*relation_triplets)
            rows = torch.tensor([int(value) for value in rows], dtype=torch.float32)
            cols = torch.tensor([int(value) for value in cols], dtype=torch.float32)
        
            data = torch.ones(len(rows), dtype=torch.float32)  
            shape = (max_node, max_node)

            sparse_torch = torch.sparse_coo_tensor(torch.stack([rows, cols]), data, shape)
            T.append(sparse_torch) 
    return T

def split_data(args):
    
    # Train test split based on minimum spanning tree 
    # in order the train graph to be connected
    # or if there is a certain split in the dataset
    # we use it
    
    edges_train, weigths_train = graph_to_list(args, args.dataset+"/train.edgelist")
    edges_test, weights_test = graph_to_list(args, args.dataset+"/test.edgelist")
        
    edges = torch.cat((edges_train,edges_test),1).T
    
    shuffled_indices = torch.randperm(edges.size()[0], device = device)
    edges = edges[shuffled_indices].T
    edges_transposed = edges.T
 
    max_node = torch.max(torch.max(edges[0],torch.max(edges[2])))+1
    max_relation = torch.max(edges[1])+1
    # If using proccess_train_test as evaluation
    if(args.eval>0):
        edges, weights = graph_to_list(args, args.dataset+"/train.edgelist")
        threshold = int(len(edges[0])* args.eval)
        edges_train = edges[:, :threshold]
        edges_test = edges[:, threshold:]
    # If there is a certain split in the dataset
    elif(not args.split):
        # If we want connected train graph
        if(args.mst == 1):
            # Calculating the minimum spanning tree
            edgelist = [[int(sublist[0]), int(sublist[2])] for sublist in edges.T]
            G = nx.Graph()
            G.add_edges_from(edgelist)
            T = nx.minimum_spanning_tree(G)  
            nodes1_select, nodes2_select, _ = zip(*T.edges(data=True))
        
            # Stable edges
            edges_solid_transposed = [lst.tolist() for lst in edges_transposed if (((lst[0] in nodes1_select) and (lst[2] in nodes2_select)) or ((lst[0] in nodes2_select) and (lst[2] in nodes1_select)))]
            edges_solid = torch.tensor(edges_solid_transposed,dtype = torch.int32).T
        
            # Edges used for folding
            edges_fluid_transposed = [lst.tolist() for lst in edges_transposed if (((lst[0] not in nodes1_select) or (lst[2] not in nodes2_select)) and ((lst[0] not in nodes2_select) or (lst[2] not in nodes1_select)))]
            edges_fluid = torch.tensor(edges_fluid_transposed,dtype = torch.int32).T
            
            # Calculate the number of folds
            fold_num = max((int((10*len(edges_fluid[0]))/len(edges[0]))),1)
            fold_size = int(len(edges_fluid[0])/fold_num)
        else:      
            fold_num = args.num_folds
            fold_size = int(len(edges[0])/fold_num)
            
        # If we can apply cross-validation
        if(fold_num!=1):
            
            splits = list()
            if(args.mst ==1):
                splits = list(map(lambda x: x.to(device),torch.split(edges_fluid, fold_size, dim=1)))
            else:
                splits = list(map(lambda x: x.to(device),torch.split(edges, fold_size, dim=1)))
                
            init_edge = torch.tensor([],dtype=torch.int) 
            for i in range((fold_num-1)):
                init_edge = torch.cat((init_edge,splits[(i)%fold_num]),dim=1)
            if(args.mst ==1):
                edges_train = torch.cat((edges_solid,init_edge),dim=1)
            else:
                edges_train = init_edge
                
            edges_test = splits[fold_num-1]
            
        elif((len(edges_fluid[0])*10)>(len(edges[0]))):
            edges_train = edges_solid
            edges_test = edges_fluid
            
    return max_node, max_relation, edges_train, edges_test, weigths_train, weights_test

def remap_keys(mapping):
    return [{'key':k, 'value': v} for k, v in mapping.items()]

if __name__ == "__main__":
    args = parse_arguments()
    torch.cuda.manual_seed_all(args.seed)
    torch.manual_seed(args.seed)
    if(args.procedure == "train"):
        process_train(args)    
    elif(args.procedure == "evaluate"):
        process_eval(args)
    elif(args.procedure == "train_test"):
        process_train_test(args)
    else:
        if(args.likelihood == "als"):
            print("Cross-validation is not supported for ALS")
            exit(0)
        process_cv(args)
