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

_operators = ["hadamard", "average", "l1", "l2"]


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
        nodes = len(set(self.g_train[0]+self.g_train[2]))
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
        test_labels = list(map(lambda x : x+ 1, self.g_train[1].tolist())) + [0 for _ in test_neg_samples] 

        # Save positive and negative samples for training and test sets
        save_file_path = os.path.join(target_folder, "samples.pkl")

        with open(save_file_path, 'wb') as f:
            pickle.dump({
                         'test': {'edges':test_samples, 'labels': test_labels}
                         }, f, pickle.HIGHEST_PROTOCOL)

    def extract_feature_vectors_from_embeddings(self, edges, embeddings, binary_operator):

        features = []
        for i in range(len(edges)):
            edge = edges[i]
            vec1 = np.asarray(embeddings[edge[0]])
            vec2 = np.asarray(embeddings[edge[1]])

            value = 0
            if binary_operator == "hadamard":
                value = [vec1[i]*vec2[i] for i in range(len(vec1))]
            if binary_operator == "average":
                value = 0.5 * (vec1 + vec2)
            if binary_operator == "l1":
                value = abs(vec1 - vec2)
            if binary_operator == "l2":
                value = abs(vec1 - vec2)**2
            if binary_operator == "hamming":
                value = 1.0 - distance.hamming(vec1, vec2)
            if binary_operator == "cosine":
                value = distance.cosine(vec1, vec2)

            features.append(value)


        features = np.asarray(features)
        # Reshape the feature vector if it is 1d vector
        if binary_operator in ["hamming", "cosine"]:
            features = features.reshape(-1, 1)

        return features


    def read_samples(self, file_path):

        with open(file_path, 'rb') as f:
            temp = pickle.load(f)
            #residual_g = temp['residual_g']
            train_samples, train_labels = temp['train']['edges'], temp['train']['labels']
            test_samples, test_labels = temp['test']['edges'], temp['test']['labels']

            return train_samples, train_labels, test_samples, test_labels

    def predict(self, embedding_file_path, train_samples, train_labels, test_samples, test_labels):

        embeddings = {}
        with open(embedding_file_path, 'r') as fin:
            # skip the first line
            num_of_nodes, dim = fin.readline().strip().split()
            # read the embeddings
            for line in fin.readlines():
                tokens = line.strip().split()
                embeddings[tokens[0]] = [float(v) for v in tokens[1:]]

        scores = {op: {'train': [], 'test': []} for op in _operators}

        for op in _operators:

            train_features = self.extract_feature_vectors_from_embeddings(edges=train_samples,
                                                                          embeddings=embeddings,
                                                                          binary_operator=op)

            test_features = self.extract_feature_vectors_from_embeddings(edges=test_samples,
                                                                         embeddings=embeddings,
                                                                         binary_operator=op)

            clf = LogisticRegression()
            clf.fit(train_features, train_labels)

            train_preds = clf.predict_proba(train_features)[:, 1]
            test_preds = clf.predict_proba(test_features)[:, 1]

            train_roc = roc_auc_score(y_true=train_labels, y_score=train_preds)
            test_roc = roc_auc_score(y_true=test_labels, y_score=test_preds)

            scores[op]['train'].append(train_roc)
            scores[op]['test'].append(test_roc)

        return scores
