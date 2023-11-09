import torch
from argparse import ArgumentParser, RawTextHelpFormatter
from models.rescal_smkge import RESCAL_SMKGE
from models.rescal_als import RESCAL_ALS
from link_prediction.link_prediction import *
import json
import pickle
import networkx as nx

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
        '--prop_func', type=str, required=True, help="The propability function"
    )
    parser.add_argument(
        '--triplet', type=int, default=1, required=False, help="datatype"
    )
    parser.add_argument(
        '--init', type=str, default="random", required=False, help="How to initialise your model"
    )
    parser.add_argument(
        '--effects', type=bool, default=False, required=False, help="Whether to use random effects or not"
    )
    parser.add_argument(
        '--strategy', type=str, default="batching", required=False, help="The strategy of training"
    )
    parser.add_argument(
        '--folding', type=int, default=1, required=False, help="if use dynamic folding"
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
    
    # Cross validation mode

    fold_parser = subparsers.add_parser('fold')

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
        '--num_folds', type=int, default=10, required=False, help='The number of folds'
    )
    return parser.parse_args()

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
    edges_train, _ = graph_to_list(args, dataset_path+"/train.edgelist")
    edges_test, _ = graph_to_list(args, dataset_path+"/test.edgelist")
    edges = torch.cat((edges_train,edges_test),1).T
    edges = edges[torch.randperm(edges.size()[0])].T
    max_node = torch.max(torch.max(edges[0],torch.max(edges[2])))+1
    max_relation = torch.max(edges[1])+1
    
    if(args.prop_func == "als"):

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
            , spe=steps_per_epoch, approximation=args.prop_func, device=torch.device(device),
            max_node=max_node, max_rel=max_relation, init=args.init, random_effects=args.effects,
            init_path = args.save_path, strategy = args.strategy
        )

        # Learn the embeddings
        loss, _ = rescal.learn()
        # Plot the loss
        rescal.plot(loss, save_path)
        # Save the loss
        with open(save_path + "loss.pkl", 'wb') as file:
            pickle.dump(loss, file)
        # Save the model
        rescal.save(path=save_path)
        if(args.effects):
            rescal.save_embs(path_ent=save_path + "/entity.embeddings",path_rel=save_path + "/relation.embeddings", path_beta=save_path + "/beta.embeddings", path_gamma=save_path + "/gamma.embeddings")
        else:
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
        
        lp.prepare_dataset(target_folder,0)
        print("The test set is ready!")

    elif args.action == 'predict':

        samples_file_path = args.directory + "samples.pkl"
        embedding_entity = args.directory + "entity.embeddings"
        embedding_relation = args.directory + "relation.embeddings"
        test_samples, test_labels = lp.read_samples(samples_file_path)
        if(args.effects):
            embedding_beta = args.directory + "beta.embeddings"
            embedding_gamma = args.directory + "gamma.embeddings"
            scores = lp.predict(
                embedding_entity_path=embedding_entity,
                embedding_relation_path=embedding_relation,
                test_samples=test_samples, 
                test_labels=test_labels,
                fold=1, beta = embedding_beta, 
                gamma = embedding_gamma
                )
        else:
            scores = lp.predict(
                embedding_entity_path=embedding_entity,
                embedding_relation_path=embedding_relation,
                test_samples=test_samples, 
                test_labels=test_labels,
                fold=1                
                )
        json_string = json.dumps(scores, indent=4)  

        with open(args.save_path+"results.json", "w") as json_file:
            json_file.write(json_string)    


def process_fold(args):

    # For folding we calculate firstly the minimum spanning tree, 
    # secondly we keep the tree as part of training dataset 
    # and the rest of the graph we use it as a folding dataset
    # we apply folding with number of folds choosen in a way that 
    # the whole test set will be the 1/10 of the whole graph

    dim = args.dim
    epoch_num = args.epoch_num
    steps_per_epoch = args.spe
    batch_size = args.batch_size
    lr = args.lr

    total_scores = dict() 
    total_scores['ROC-AUC'] = 0
    total_scores['PR-AUC'] = 0
    total_scores['MR'] = 0
    total_scores['MRR'] = 0
    total_scores['HITS@1'] = 0
    total_scores['HITS@3'] = 0
    total_scores['HITS@10'] = 0

    # # Load data
    edges_train, _ = graph_to_list(args, args.dataset+"/train.edgelist")
    edges_test, _ = graph_to_list(args, args.dataset+"/test.edgelist")
    edges = torch.cat((edges_train,edges_test),1).T
    # Shuffling the data
    shuffled_indices = torch.randperm(edges.size()[0])
    edges = edges[shuffled_indices].T
    edges_transposed = edges.T
    max_node = torch.max(torch.max(edges[0],torch.max(edges[2])))+1
    max_relation = torch.max(edges[1])+1

    if(args.folding ==1):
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

    if(fold_num!=1):
        # Split the data
        splits = list()
        if(args.folding ==1):
            for fold in torch.split(edges_fluid, fold_size, dim=1):
                splits.append(fold.to(device))  
        else:
            for fold in torch.split(edges,fold_size, dim=1):
                splits.append(fold.to(device))
            
    for num_fold in range(fold_num):

        scores = dict() 
        if(fold_num!=1):
            init_edge = torch.tensor([],dtype=torch.int) 
            for i in range((fold_num-1)):
                init_edge = torch.cat((init_edge,splits[(i+num_fold)%fold_num]),dim=1)
            if(args.folding ==1):
                edges_train = torch.cat((edges_solid,init_edge),dim=1)
            else:
                edges_train = init_edge
            edges_test = splits[(num_fold + fold_num-1)%fold_num]
        elif((len(edges_fluid[0])*10)>(len(edges[0]))):
            edges_train = edges_solid
            edges_test = edges_fluid
            
        print("Fold: ",num_fold)
        if(args.prop_func == "als"):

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
              
            # Calculate the embeddings with ALS      
            rescal = RESCAL_ALS(T, args.dim, init='nvecs', conv=1e-3, lambda_A=10, lambda_R=10)
            embedding_entity, embedding_relation = rescal.als()
            embedding_relation = torch.stack(embedding_relation, dim = 0).reshape(args.dim, max_relation, args.dim)
            
        else:
            # Initialize the model
            rescal = RESCAL_SMKGE(
                edges=edges_train, dim=dim, lr=lr, epoch_num=epoch_num, batch_size=batch_size
                , spe=steps_per_epoch, approximation=args.prop_func, device=torch.device(device),
                max_node=max_node, max_rel=max_relation, init=args.init, random_effects=args.effects,
                init_path = args.save_path, strategy = args.strategy
            )

            # Learn the embeddings
            loss, _ = rescal.learn()

            if(num_fold + 1 == fold_num):
                rescal.plot(loss,args.save_path)
                with open(args.save_path + "loss.pkl", 'wb') as file:
                    pickle.dump(loss, file)
                    
            # get the embeddings
            if(args.prop_func!='ldm'):
                if(args.effects):
                    embedding_relation, embedding_entity, beta, gamma = rescal.get_params()                
                else:
                    embedding_relation, embedding_entity = rescal.get_params()
            else:
                if(args.effects):
                    embedding_V, embedding_Q,embedding_entity, beta, gamma = rescal.get_params()                
                else:
                    embedding_V, embedding_Q, embedding_entity = rescal.get_params()

        lp = LinkPrediction()

        lp.read_graph(edges_train, edges_test)
        
        # Create test set
        test_samples, test_labels, train_samples, train_labels = lp.prepare_dataset(_,1)
        # Make the predictions
        if(args.prop_func!='ldm'):
            if(args.effects):
                scores = lp.predict(
                    embedding_entity_path=embedding_entity,
                    embedding_relation_path=embedding_relation,
                    fold=1, test_samples=test_samples, test_labels=test_labels,
                    train_samples=train_samples, train_labels=train_labels
                    ,beta = beta, gamma = gamma
                    )
            else:
                scores = lp.predict(
                    embedding_entity_path=embedding_entity,
                    embedding_relation_path=embedding_relation,             
                    fold=1, test_samples=test_samples, test_labels=test_labels,
                    train_samples=train_samples, train_labels=train_labels
                    )
        else:
            if(args.effects):
                scores = lp.predict(
                    embedding_entity_path=embedding_entity,
                    embedding_relation_path=embedding_relation,
                    fold=1, test_samples=test_samples, test_labels=test_labels,
                    train_samples=train_samples, train_labels=train_labels
                    ,beta = beta, gamma = gamma, embedding_Q = embedding_Q,
                    embedding_V = embedding_Q
                    )
            else:
                scores = lp.predict(
                    embedding_entity_path=embedding_entity,
                    embedding_relation_path=embedding_relation,             
                    fold=1, test_samples=test_samples, test_labels=test_labels,
                    train_samples=train_samples, train_labels=train_labels,embedding_Q = embedding_Q,
                    embedding_V = embedding_Q
                    )            

        total_scores['ROC-AUC'] = scores['ROC-AUC'] + total_scores['ROC-AUC']
        total_scores['PR-AUC'] = scores['PR-AUC'] + total_scores['PR-AUC']
        total_scores['MR'] = scores['MR'] + total_scores['MR']
        total_scores['MRR'] = scores['MRR'] + total_scores['MRR']
        total_scores['HITS@1'] = scores['HITS@1'] + total_scores['HITS@1']
        total_scores['HITS@3'] = scores['HITS@3'] + total_scores['HITS@3']  
        total_scores['HITS@10'] = scores['HITS@10'] + total_scores['HITS@10']

    total_scores['ROC-AUC'] = total_scores['ROC-AUC']/fold_num
    total_scores['PR-AUC'] = total_scores['PR-AUC']/fold_num
    total_scores['MR'] = total_scores['MR']/fold_num
    total_scores['MRR'] = total_scores['MRR']/fold_num
    total_scores['HITS@1'] = total_scores['HITS@1']/fold_num
    total_scores['HITS@3'] = total_scores['HITS@3']/fold_num
    total_scores['HITS@10'] = total_scores['HITS@10']/fold_num

    print("Overall results")
    print(total_scores)

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path) 

    json_string = json.dumps(total_scores, indent=4)  

    with open(args.save_path+"results.json", "w") as json_file:
        json_file.write(json_string)

if __name__ == "__main__":
    args = parse_arguments()
    if(args.procedure == "train"):
        process_train(args)    
    elif(args.procedure == "evaluate"):
        process_eval(args)
    else:
        process_fold(args)
