import torch
import math
import time


class Baselines(torch.nn.Module):
    """
    Baselines: A PyTorch module for learning node and relation embeddings in graphs.
    
    Supports Bernoulli, Poisson, and Latent Distance Model (LDM) likelihoods with
    optional random effects, various embedding initializations, and multiple training strategies.
    """

    def __init__(
        self,
        edges: torch.Tensor,
        dim: int = 2,
        lr: float = 0.1,
        epoch_num: int = 100,
        batch_size: int = 0,
        spe: int = 1,
        likelihood: str = "bernoulli",
        device: torch.device = torch.device("cpu"),
        max_node: int = None,
        max_rel: int = None,
        init: str = "random",
        random_effects: bool = False,
        init_path: str = None,
        strategy: str = "case_control",
        seed: int = 44,
        weights=-1,
        scheduler: bool = False,
    ):
        """
        Initializes the Baselines model.

        Args:
            edges (torch.Tensor): Triplet tensor of shape [3, num_edges] (subject, relation, object).
            dim (int): Dimensionality of the embeddings.
            lr (float): Learning rate.
            epoch_num (int): Number of training epochs.
            batch_size (int): Batch size for training; defaults to number of nodes.
            spe (int): Steps per epoch (used in batching strategy).
            likelihood (str): One of ['bernoulli', 'poisson', 'ldm'].
            device (torch.device): Device for computation.
            max_node (int): Maximum number of nodes in the graph.
            max_rel (int): Maximum number of relations in the graph.
            init (str): Initialization method for embeddings.
            random_effects (bool): Include node-level random effects if True.
            init_path (str): Path to pretrained embeddings (optional).
            strategy (str): Training strategy: 'case_control', 'batching', 'uniform', or 'bernoulli'.
            seed (int): Random seed for reproducibility.
            weights (float or list): Optional edge weights.
            scheduler (bool): Use learning rate scheduler if True.
        """
        super(Baselines, self).__init__()
        
        # Seed setting for reproducibility
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.__seed = seed
        self.__strategy = strategy
        self.__random_effect = random_effects

        # Graph edges and weights
        self.__edges = edges.to(device)
        self.__weights = (
            weights
            if len(torch.tensor(weights).shape) != 1
            else torch.ones((self.__edges.shape[1],), dtype=torch.float, device=device)
        )

        self.__nodes_num = max_node
        self.__relations_num = max_rel
        self.__dim = dim
        self.__sampling_weights = torch.ones(self.__nodes_num, dtype=torch.float, device=device)
        self.__device = device
        self.__likelihood_type = likelihood

        # Embedding initialization
        if self.__likelihood_type in ["bernoulli", "poisson"]:
            self.__e = self.__initialize_embeddings(init)
            self.__R = torch.nn.Parameter(
                2 * torch.rand(self.__dim, self.__relations_num, self.__dim, dtype=torch.float64, device=self.__device) - 1,
                requires_grad=True,
            )
        else:  # Latent distance model
            self.__z = self.__initialize_embeddings(init)
            self.__V = torch.nn.Parameter(
                2 * torch.rand(self.__relations_num, self.__dim, self.__dim, dtype=torch.float64, device=self.__device) - 1,
                requires_grad=True,
            )
            self.__Q = torch.nn.Parameter(
                2 * torch.rand(self.__relations_num, self.__dim, self.__dim, dtype=torch.float64, device=self.__device) - 1,
                requires_grad=True,
            )

        # Random effects
        if self.__random_effect:
            self.__beta = torch.nn.Parameter(
                2 * torch.rand(self.__nodes_num, self.__relations_num, dtype=torch.float64, device=self.__device) - 1,
                requires_grad=True,
            )
            self.__gamma = torch.nn.Parameter(
                2 * torch.rand(self.__nodes_num, self.__relations_num, dtype=torch.float64, device=self.__device) - 1,
                requires_grad=True,
            )
        else:
            self.__beta = None
            self.__gamma = None

        # Training parameters
        self.__epoch_num = epoch_num
        self.__steps_per_epoch = spe
        self.__batch_size = batch_size if batch_size else self.__nodes_num
        self.__learning_rate = lr
        self.__optimizer = torch.optim.Adam(self.parameters(), lr=self.__learning_rate)
        self.scheduler_flag = scheduler
        if self.scheduler_flag:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.__optimizer, step_size=int(epoch_num * 0.3), gamma=0.1
            )
        self.__loss = []

    # -----------------------
    # Embedding Initialization
    # -----------------------
    def __initialize_embeddings(self, init: str):
        """
        Initialize node embeddings.

        Args:
            init (str): Initialization method ('random', 'eigenvectors', 'chung_normalized', 'normalized', 'left_normalized').

        Returns:
            torch.nn.Parameter: Initialized embeddings.
        """
        if init == "random":
            U_norm = 2 * torch.rand(self.__nodes_num, self.__dim, dtype=torch.float64, device=self.__device) - 1
        else:
            # Sparse adjacency tensor
            E = torch.sparse_coo_tensor(
                self.__edges,
                self.__weights,
                [self.__nodes_num, self.__relations_num, self.__nodes_num],
                dtype=torch.float64,
            )
            E_weighted = torch.sparse.sum(E, dim=1).to_dense()

            # Different initialization methods
            if init == "eigenvectors":
                eig_values, eig_vects = torch.linalg.eig(E_weighted)
                eig_values_real = eig_values.real
                _, indices = torch.topk(eig_values_real, self.__dim + 1, largest=True)
                U_norm = torch.index_select(eig_vects.real, dim=1, index=indices[1:])
            else:
                # Compute normalized Laplacian
                diags = torch.sum(E_weighted, dim=1)
                D = torch.diag(diags)
                L = D - E_weighted
                diags_inv = 1.0 / diags
                diags_inv[torch.isinf(diags_inv)] = 0
                DH = torch.diag(diags_inv)
                if init == "chung_normalized":
                    tem = ((DH @ (L @ DH)) + (DH @ (L.t() @ DH))) / 2
                elif init == "normalized":
                    tem = DH @ (L @ DH)
                elif init == "left_normalized":
                    tem = DH @ L
                else:
                    raise ValueError(f"{init} is not a valid initialization method.")
                eig_values, eig_vects = torch.linalg.eig(tem)
                eig_values_real = eig_values.real
                _, indices = torch.topk(eig_values_real, self.__dim + 1, largest=False)
                U_norm = torch.index_select(eig_vects.real, dim=1, index=indices[1:])
        return torch.nn.Parameter(U_norm, requires_grad=True)

    # -----------------------
    # Forward / Negative Likelihood
    # -----------------------
    def forward(self, edges, weights, nodes=None):
        """
        Compute the negative log-likelihood for the selected likelihood type.

        Args:
            edges (torch.Tensor): Triplets tensor.
            weights (torch.Tensor): Edge weights tensor.
            nodes (torch.Tensor, optional): Optional subset of nodes for batching.

        Returns:
            torch.Tensor: Negative log-likelihood.
        """
        if self.__likelihood_type == "bernoulli":
            return self.get_neg_likelihood_bernoulli(edges, weights, nodes)
        elif self.__likelihood_type == "poisson":
            return self.get_neg_likelihood_poisson(edges, weights, nodes)
        elif self.__likelihood_type == "ldm":
            return self.get_neg_likelihood_ldm(edges, weights, nodes)

    # Placeholder for likelihood functions
    def get_neg_likelihood_bernoulli(self, edges, weights, nodes=None):
        """Bernoulli negative log-likelihood computation."""
        pass

    def get_neg_likelihood_poisson(self, edges, weights, nodes=None):
        """Poisson negative log-likelihood computation."""
        pass

    def get_neg_likelihood_ldm(self, edges, weights, nodes=None):
        """Latent Distance Model negative log-likelihood computation."""
        pass

    # -----------------------
    # Training
    # -----------------------
    def learn(self):
        """
        Train the model for the specified number of epochs.

        Returns:
            loss_list (list): Epoch-wise training loss.
        """
        loss = []
        if self.__strategy in ["case_control", "batched_case_control"]:
            self.__weights_per_sample, self.__nodeid_per_sample, self.__edgeid_per_sample = self.__count_weigths()
        for epoch in range(self.__epoch_num):
            epoch_loss = float(self.__train_one_epoch(epoch))
            loss.append(epoch_loss)
            if not math.isfinite(epoch_loss):
                loss, self.__loss = -1, -1
                break
        return loss, self.__loss

    def __train_one_epoch(self, current_epoch):
        """
        Train the model for one epoch.

        Returns:
            float: Epoch loss.
        """
        init_time = time.time()
        self.__loss.append([])
        if self.__strategy in ["batching", "batched_case_control"]:
            total_batch_loss = 0
            for _ in range(self.__steps_per_epoch):
                batch_loss = self.__train_one_batch()
                self.__loss[-1].append(batch_loss.item())
                total_batch_loss += batch_loss.item()
                self.__optimizer.zero_grad()
                batch_loss.backward()
                self.__optimizer.step()
                if self.scheduler_flag:
                    self.scheduler.step()
            epoch_loss = total_batch_loss / float(self.__steps_per_epoch)
        else:
            epoch_loss = self.__train_case_control()
            self.__optimizer.zero_grad()
            epoch_loss.backward(retain_graph=True)
            self.__optimizer.step()
            if self.scheduler_flag:
                self.scheduler.step()
        if current_epoch % 10 == 0 or current_epoch == self.__epoch_num - 1:
            print(f"| Epoch = {current_epoch} | Loss/train: {epoch_loss} | Time: {time.time() - init_time}")
        return epoch_loss

    # -----------------------
    # Helper methods
    # -----------------------
    def get_params(self):
        """Return model parameters based on likelihood type and random effects."""
        if self.__likelihood_type != "ldm":
            return (self.__e, self.__R, None, None, self.__beta, self.__gamma) if self.__random_effect else (self.__e, self.__R, None, None, None, None)
        else:
            return (self.__z, None, self.__V, self.__Q, self.__beta, self.__gamma) if self.__random_effect else (self.__z, None, self.__V, self.__Q, None, None)

    def save(self, path):
        """
        Save model state and configuration.

        Args:
            path (str): Directory to save the model file.
        """
        kwargs = {
            "edges": self.__edges,
            "dim": self.__dim,
            "lr": self.__learning_rate,
            "epoch_num": self.__epoch_num,
            "batch_size": self.__batch_size,
            "spe": self.__steps_per_epoch,
            "device": self.__device,
            "likelihood": self.__likelihood_type,
            "effect": self.__random_effect,
        }
        torch.save([kwargs, self.state_dict()], path + "/model.pt")
        print(f"Model saved at {path}/model.pt")

    # Placeholder methods
    def __train_one_batch(self): pass
    def __train_case_control(self): pass
    def __count_weigths(self): pass
    def __sampling(self): pass
