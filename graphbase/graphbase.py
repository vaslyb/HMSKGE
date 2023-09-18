import os
import networkx as nx
import matplotlib.pyplot as plt
from os.path import basename, splitext


class GraphBase:
    def __init__(self):
        self.g_train = None
        self.g_test = None

    def read_graph(self, graph_train, graph_test):
        self.g_train = graph_train
        self.g_test = graph_test

    def set_graph_name(self, graph_name):
        self.graph_name = graph_name

    def get_graph_name(self):
        return self.graph_name

    def set_graph(self, nxg):
        self.g = nxg

    def get_graph(self):
        return self.g
