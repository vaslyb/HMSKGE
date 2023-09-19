import networkx as nx
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import sys
import os
from sklearn.linear_model import LogisticRegression
from sklearn import metrics, model_selection, pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from sklearn import preprocessing
import scipy.io as sio
from scipy.sparse import csr_matrix
import pickle
import torch
from graphbase.graphbase import *
from scipy.spatial import distance
import random
from sklearn.metrics import roc_auc_score
from statistics import mean

class LinkPrediction(GraphBase):

    def __init__(self):
        GraphBase.__init__(self)

    def prepare_dataset(self,target_folder):

      # Take positive samples
        train_pos_samples = torch.vstack((self.g_train[0],self.g_train[2])).t().tolist()
        test_pos_samples = torch.vstack((self.g_test[0],self.g_test[2])).t().tolist()
     
      # Generate the negative samples
        graph_train = nx.Graph()
        graph_train.add_edges_from(train_pos_samples)
        graph_test = nx.Graph()
        graph_test.add_edges_from(test_pos_samples)
        test_set_size = len(graph_test)

      # Find the non-edges in the graph
        test_neg_samples = []
        nodes = max(set(torch.cat((self.g_train[0],self.g_train[2]),dim=0)))
        count = 0
        for i in range(test_set_size):
            while count < test_set_size:
                one_ran = random.randrange(nodes)
                two_ran = random.randrange(nodes)
                if [one_ran,two_ran] not in test_pos_samples:
                    test_neg_samples.append([one_ran,two_ran])
                    count += 1

        # Prepare the positive and negative samples for test set
        test_samples = test_pos_samples + test_neg_samples
        test_labels_mul = list(map(lambda x : x+ 1, self.g_test[1].tolist())) + [0 for _ in test_neg_samples] 
        test_labels_bin = list(map(lambda x : (x+ 1)>0, self.g_test[1].tolist())) + [0 for _ in test_neg_samples] 

        # Save positive and negative samples for training and test sets
        save_file_path_bin = os.path.join(target_folder, "samples_bin.pkl")
        save_file_path_mul = os.path.join(target_folder, "samples_mul.pkl")

        with open(save_file_path_mul, 'wb') as f:
            pickle.dump({
                         'test': {'edges':test_samples, 'labels': test_labels_mul}
                         }, f, pickle.HIGHEST_PROTOCOL)
        with open(save_file_path_bin, 'wb') as f:
            pickle.dump({
                         'test': {'edges':test_samples, 'labels': test_labels_bin}
                         }, f, pickle.HIGHEST_PROTOCOL)
    def extract_scalar_from_embeddings(self, edges, embeddings_entities, embeddings_relations):

        features = []
        for i in range(len(edges)):
            edge = edges[i]
            vec1 = np.asarray(embeddings_entities[str(edge[0])])
            vec2 = np.asarray(embeddings_entities[str(edge[1])])
            rel = embeddings_relations.values()
            avg_rel = list(map(mean, zip(*rel)))
            rel_2d = np.reshape(avg_rel, (2, -1))  
            value = np.matmul(np.matmul( vec1, rel_2d),vec2.T)
            features.append(value)


        features = np.asarray(features)

        return features


    def read_samples(self, file_path):

        with open(file_path, 'rb') as f:
            temp = pickle.load(f)
            test_samples, test_labels = temp['test']['edges'], temp['test']['labels']

            return test_samples, test_labels

    def predict(self, embedding_file_path, test_samples, test_labels):

        embeddings_entities = {}
        embeddings_relations = {}
        with open(embedding_file_path, 'r') as fin:
            # skip the first line
            num_of_nodes, dim = fin.readline().strip().split()
            # read the embeddings
            for line in fin.readlines():
                tokens = line.strip().split()
                if(len(tokens)<=(int(dim) + 1)):
                    embeddings_entities[tokens[0]] = [float(v) for v in tokens[1:]]
                else:
                    embeddings_relations[tokens[0]] = [float(v) for v in tokens[1:]]

        scores = {'test': []}

        test_preds = self.extract_scalar_from_embeddings(
            edges=test_samples,
            embeddings_entities=embeddings_entities,
            embeddings_relations= embeddings_relations
            )
        
        test_roc = roc_auc_score(y_true=test_labels, y_score=test_preds)

        scores['test'].append(test_roc)

        return scores
