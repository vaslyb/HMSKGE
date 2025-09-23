class GraphBase:
    """
    A base class for handling graphs for training and testing purposes.

    Attributes
    ----------
    g_train : object
        The training graph.
    g_test : object
        The testing graph.
    graph_name : str
        Name of the graph.
    g : object
        A general-purpose graph object.
    """

    def __init__(self):
        """Initialize the GraphBase with empty training, testing, and general graphs."""
        self.g_train = None
        self.g_test = None
        self.graph_name = None
        self.g = None

    def read_graph(self, graph_train, graph_test):
        """
        Assign training and testing graphs.

        Parameters
        ----------
        graph_train : object
            The graph used for training.
        graph_test : object
            The graph used for testing.
        """
        self.g_train = graph_train
        self.g_test = graph_test

    def set_graph_name(self, graph_name):
        """
        Set the name of the graph.

        Parameters
        ----------
        graph_name : str
            The name to assign to the graph.
        """
        self.graph_name = graph_name

    def get_graph_name(self):
        """
        Get the name of the graph.

        Returns
        -------
        str
            The name of the graph.
        """
        return self.graph_name

    def set_graph(self, nxg):
        """
        Set a general-purpose graph.

        Parameters
        ----------
        nxg : object
            The graph to assign.
        """
        self.g = nxg

    def get_graph(self):
        """
        Get the general-purpose graph.

        Returns
        -------
        object
            The graph assigned.
        """
        return self.g
