import networkx as nx
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import os
import pickle
import torch
from graphbase.graphbase import *
import random
from sklearn.metrics import roc_auc_score

class LinkPrediction(GraphBase):

    def __init__(self):
        GraphBase.__init__(self)
    
    def create_edge_set(self,triplestore):
    # Create a set of edges using frozensets for efficient edge existence checking
        return {frozenset(edge) for edge in map(tuple, triplestore)}

    def prepare_dataset(self, target_folder,fold):

      # Take positive samples
        test_pos_samples = self.g_test.t().tolist()

      # Generate the negative samples
        test_set_size = len(test_pos_samples)

      # Find the non-edges in the graph
        test_neg_samples = []
        nodes = max(set(torch.cat((self.g_train[0], self.g_train[2]),dim=0))) + 1
        edges = max(set(self.g_train[1])) + 1
        existing_edges = self.create_edge_set(test_pos_samples)

        for _ in range(test_set_size):
            count = 0 
            while (count==0):
                one_ran = random.randrange(nodes)
                edge_ran = random.randrange(edges)
                two_ran = random.randrange(nodes)
                if frozenset([one_ran, edge_ran, two_ran]) not in existing_edges:
                    test_neg_samples.append([one_ran, edge_ran, two_ran])
                    existing_edges.add(frozenset([one_ran, edge_ran, two_ran]))
                    count += 1
        # Prepare the positive and negative samples for test set
        test_samples = test_pos_samples + test_neg_samples
        
        test_labels = [True for _ in test_pos_samples]  + [False for _ in test_neg_samples] 

        if(fold==0):
            # Save positive and negative samples for training and test sets
            save_file_path_bin = os.path.join(target_folder, "samples.pkl")

            with open(save_file_path_bin, 'wb') as f:
                pickle.dump({
                            'test': {'edges':test_samples, 'labels': test_labels}
                         }, f, pickle.HIGHEST_PROTOCOL)
        else:
            return test_samples, test_labels
            
    def extract_scalar_from_embeddings(self, edges, embeddings_entities, embeddings_relations):
        features = list()
        for i in range(len(edges)):
            edge = edges[i]
            vec1 = torch.as_tensor(np.asarray(embeddings_entities[str(edge[0])]),dtype=torch.float32)
            vec2 = torch.as_tensor(np.asarray(embeddings_entities[str(edge[2])]),dtype=torch.float32)
            result = float(torch.sigmoid(torch.matmul(torch.einsum('j,jl->l', vec1, embeddings_relations[:,edge[1],:]),vec2.t())))
            features.append(result)
        features = np.asarray(features)

        return features

    def read_samples(self, file_path):

        with open(file_path, 'rb') as f:
            temp = pickle.load(f)
            test_samples, test_labels = temp['test']['edges'], temp['test']['labels']

            return test_samples, test_labels

    def predict(self, embedding_entity_path, embedding_relation_path, test_samples, test_labels,fold):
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
            print(embeddings_entities)
        else:   
            embeddings_entities = embedding_entity_path
            embeddings_relations = embedding_relation_path
            embeddings_entities = {i: list(sublist) for i, sublist in enumerate(embeddings_entities)}

            print(embeddings_entities)
        scores = {'test': []}
        test_preds = self.extract_scalar_from_embeddings(
            edges=test_samples,
            embeddings_entities = embeddings_entities,
            embeddings_relations = embeddings_relations
            )
        test_roc = roc_auc_score(y_true=test_labels, y_score=test_preds)
        print("ROC-AUC result: ",test_roc)
        scores['test'].append(test_roc)

        return scores
