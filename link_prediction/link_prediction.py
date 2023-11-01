from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import os
import pickle
import torch
from graphbase.graphbase import *
import random
from itertools import product

class LinkPrediction(GraphBase):

    def __init__(self):
        GraphBase.__init__(self)
    
    def create_negative_samples(self, triplestore, test_set_size = None, node_id = -1, edge_id = -1, nodes = -1, edges = -1):
        
        existing_edges =  {frozenset(edge) for edge in map(tuple, triplestore)}
        test_set_size = len(triplestore) if test_set_size is None else test_set_size
        nodes = nodes if nodes != -1 else max(set(torch.cat((self.g_train[0], self.g_train[2]),dim=0))) + 1
        edges = edges if edges != -1 else max(set(self.g_train[1])) + 1  
        if (node_id>0):
    
            # Generate all possible combinations of values for one_ran, edge_ran, and two_ran
            all_combinations = list(product([node_id], [edge_id], range(nodes)))
            # Shuffle the list of combinations
            random.shuffle(all_combinations)

            # Initialize the test_neg_samples list
            test_neg_samples = []

            # Iterate through the shuffled combinations and ensure uniqueness
            for combination in all_combinations:

                if frozenset(combination) not in existing_edges:
                    test_neg_samples.append(list(combination))
                    existing_edges.add(frozenset(combination))
                
                # Break the loop when you have enough samples
                if len(test_neg_samples) == test_set_size:
                    break

        else:
        
            # Generate all possible combinations of values for one_ran, edge_ran, and two_ran
            all_combinations = list(product(range(nodes), range(edges), range(nodes)))

            # Shuffle the list of combinations
            random.shuffle(all_combinations)

            # Initialize the test_neg_samples list
            test_neg_samples = []

            # Iterate through the shuffled combinations and ensure uniqueness
            for combination in all_combinations:
                if frozenset(combination) not in existing_edges:
                    test_neg_samples.append(list(combination))
                    existing_edges.add(frozenset(combination))
                
                # Break the loop when you have enough samples
                if len(test_neg_samples) == test_set_size:
                    break

        return test_neg_samples
    
    def prepare_dataset(self, target_folder,fold):

        # Take positive samples
        test_pos_samples = self.g_test.t().tolist()
        
        # Take negative samples    
        test_neg_samples = self.create_negative_samples(test_pos_samples)
        
        # Prepare the positive and negative samples for test set
        test_samples = test_pos_samples + test_neg_samples
        test_labels = [True for _ in test_pos_samples]  + [False for _ in test_neg_samples] 

        # CV mode or not
        if(fold==0):
            # Save positive and negative samples for training and test sets
            save_file_path_bin = os.path.join(target_folder, "samples.pkl")

            with open(save_file_path_bin, 'wb') as f:
                pickle.dump({
                            'test': {'edges':test_samples, 'labels': test_labels}
                         }, f, pickle.HIGHEST_PROTOCOL)
        else:
            return test_samples, test_labels
            
    def extract_scalar_from_embeddings(self, edges, embeddings_entities, embeddings_relations, beta=None, gamma=None):
        # Calculating ei*Rij*ej^T for each edge
        features = list()
        for i in range(len(edges)):
            edge = edges[i]
            if(type(list(embeddings_entities.keys())[0])==str):
                vec1 = torch.as_tensor(embeddings_entities[str(edge[0])],dtype=torch.float32)
                vec2 = torch.as_tensor(embeddings_entities[str(edge[2])],dtype=torch.float32)
            else:
                vec1 = torch.as_tensor(embeddings_entities[int(edge[0])],dtype=torch.float32)
                vec2 = torch.as_tensor(embeddings_entities[int(edge[2])],dtype=torch.float32)
            result = float(torch.matmul(
                                torch.matmul(
                                    vec1.unsqueeze(0).float(), 
                                    embeddings_relations[:, edge[1], :].squeeze().float()
                                    )
                                ,vec2.t().float()
                                ))
            if (beta!=None):
                result = float(result + beta[int(edge[0])] + gamma[int(edge[2])])
            features.append(result)

        return features

    def read_samples(self, file_path):
        # Read the samples from the file 
        with open(file_path, 'rb') as f:
            temp = pickle.load(f)
            test_samples, test_labels = temp['test']['edges'], temp['test']['labels']
            return test_samples, test_labels
    
    def metrics_rank(self, test_samples, test_labels, embeddings_entities, embeddings_relations):
        # Calculate the metrics of our model for (*,k,j) and for (i,k,*)
        pos_test_samples = [test_samples[i] for i in range(len(test_labels)) if test_labels[i]==True]
        rank1 = list()
        rank2 = list()
        embeddings_entities = torch.tensor(list(embeddings_entities.values()),dtype=torch.float32)
        for sample in pos_test_samples:
            # Calculate the values for (i,k,*)
            val1 = torch.matmul(
                        torch.matmul(
                            embeddings_entities[sample[0]].float(), 
                            embeddings_relations[:,sample[1],:]).float()
                        ,embeddings_entities.t().float()
                        )
            # Calculate the values for (*,k,j)
            val2 = torch.matmul(
                        torch.matmul(
                            embeddings_entities[sample[2]].float(), 
                            embeddings_relations[:,sample[1],:]).float()
                        ,embeddings_entities.t().float()
                        )

            # Calculate rank1
            rank1.append(int(torch.where(torch.argsort(val1,descending=True) == sample[2])[0][0] + 1))
            # Calculate rank2
            rank2.append(int(torch.where(torch.argsort(val2,descending=True) == sample[0])[0][0] + 1))

        rank1_tensor = torch.tensor(rank1, dtype=torch.float32)
        rank2_tensor = torch.tensor(rank2, dtype=torch.float32)
        
        # Calculate mean rank
        mr = (torch.mean(rank1_tensor) + torch.mean(rank2_tensor)) / 2
        
        # Calculate mean reciprocal rank
        mrr = (torch.mean(1 / rank1_tensor) + torch.mean(1 / rank2_tensor)) / 2
        
        # Calculate Hits@1, Hits@3, and Hits@10
        hits1 = (torch.mean((rank1_tensor <= 1).float()) + torch.mean((rank2_tensor <= 1).float())) / 2
        hits3 = (torch.mean((rank1_tensor <= 3).float()) + torch.mean((rank2_tensor <= 3).float())) / 2
        hits10 = (torch.mean((rank1_tensor <= 10).float()) + torch.mean((rank2_tensor <= 10).float())) / 2
        
        return mr.item(), mrr.item(), hits1.item(), hits3.item(), hits10.item()

    def predict(self, embedding_entity_path, embedding_relation_path, test_samples, test_labels, fold, beta=None, gamma= None):
        # CV mode or not
        if(fold==0):
            embeddings_entities = {}
            embeddings_relations = torch.load(embedding_relation_path)
            with open(embedding_entity_path, 'r') as fin:
                # skip the first line
                _, _ = fin.readline().strip().split()
                # read the embeddings
                for line in fin.readlines():
                    tokens = line.strip().split()
                    embeddings_entities[tokens[0]] = [float(v) for v in tokens[1:]]
        else:   
            embeddings_relations = embedding_relation_path
            embeddings_entities = {i: list(sublist) for i, sublist in enumerate(embedding_entity_path)}
            if(beta!=None):
                beta = {i: scalar for i, scalar in enumerate(beta)}
                gamma = {i: scalar for i, scalar in enumerate(gamma)}

        # Take the predictions from the model
        if(beta!=None):
            test_preds = self.extract_scalar_from_embeddings(
                edges=test_samples,
                embeddings_entities = embeddings_entities,
                embeddings_relations = embeddings_relations,
                beta = beta,
                gamma = gamma
                )
        else:
            test_preds = self.extract_scalar_from_embeddings(
                edges=test_samples,
                embeddings_entities = embeddings_entities,
                embeddings_relations = embeddings_relations
                )

        # Calculate the metrics of our model
        test_roc = roc_auc_score(y_true=test_labels, y_score=test_preds)
        precision, recall, _ = precision_recall_curve(y_true=test_labels, probas_pred=test_preds)
        auc_precision_recall = auc(recall, precision)
        mr,mrr,hits1,hits3,hits10 = self.metrics_rank(test_samples, test_labels, embeddings_entities, embeddings_relations)

        print("ROC-AUC result: ",test_roc)
        print("PR-AUC result: ",auc_precision_recall)
        print("MR result: ",mr)
        print("MRR result: ",mrr)
        print("HITS@1 result: ",hits1)
        print("HITS@3 result: ",hits3)
        print("HITS@10 result: ",hits10)

        scores = dict()
        scores['ROC-AUC'] = test_roc
        scores['PR-AUC'] = auc_precision_recall
        scores['MR'] = mr
        scores['MRR'] = mrr
        scores['HITS@1'] = hits1
        scores['HITS@3'] = hits3
        scores['HITS@10'] = hits10

        return scores
