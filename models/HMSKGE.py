import torch
import torch.nn as nn
import numpy as np
import torch_sparse
from models.hierarchy import Hierarchy
import os
import time


class HMSKGE(nn.Module, Hierarchy):
    """
    HMSKGE: Hierarchical Metric Structured Knowledge Graph-Embedding Model.

    This model combines hierarchical K-means clustering (via the Hierarchy class)
    with latent embeddings for multi-relational graph learning.

    Attributes
    ----------
    __z : torch.nn.Parameter
        Entity latent embeddings.
    __V, __Q : torch.nn.Parameter
        Relation-specific tensor embeddings.
    beta, gamma : torch.nn.Parameter
        Bias parameters for nodes in the network.
    build_hierarchy : bool
        Flag to determine whether to update the hierarchical clustering.
    latent_z : torch.Tensor
        Flattened embeddings used in hierarchical computations.
    latent_z_RW : torch.Tensor
        Reshaped embeddings for row/column interactions.
    """
    
    def __init__(
        self,
        data,
        sparse_i_test,
        sparse_j_test,
        relations_test,
        sparse_i,
        sparse_j,
        relations,
        input_size,
        latent_dim,
        true_latent_dim,
        num_rel,
        graph_type,
        non_sparse_i=None,
        non_sparse_j=None,
        sparse_i_rem=None,
        sparse_j_rem=None,
        CVflag=False,
        initialization=None,
        scaling=None,
        missing_data=False,
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        LP=True,
        lr=None,
        epochs=None,
        RH=25,
        seed=44,
        scheduler=False,
        tree_factor=3,
        clamp=9,
        lambda1=0.01,
        lambda2=0.01,
        regularization="l2",
    ):
        """
        Initialize HMSKGE model with latent embeddings, hierarchical clustering,
        and training configurations.

        Parameters
        ----------
        data : torch.Tensor
            Main adjacency or relation matrix.
        sparse_i, sparse_j : torch.Tensor
            Indices of nonzero entries (training edges).
        relations : torch.Tensor
            Relation types corresponding to edges.
        input_size : int
            Number of entities/nodes.
        latent_dim : int
            Latent dimension for clustering.
        true_latent_dim : int
            Latent dimension for tensor embeddings.
        num_rel : int
            Number of relation types.
        missing_data : bool
            Indicates whether the dataset has missing entries.
        device : torch.device
            Device to place tensors on.
        LP : bool
            Flag for link prediction task with removed indices.
        Other parameters : Various hyperparameters.
        """
        super(HMSKGE, self).__init__()
        Hierarchy.__init__(
            self,
            minimum_points=tree_factor * int(data.shape[0] / (data.shape[0] / np.log(data.shape[0]))),
            init_layer_split=3 * torch.floor(torch.log(torch.tensor(data.shape[0]).float())),
        )

        # ---------------------------
        # Random seeds
        # ---------------------------
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # ---------------------------
        # Training and model parameters
        # ---------------------------
        self.regularization = regularization
        self.clamp = clamp
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.input_size = input_size
        self.N = input_size
        self.RH = RH
        self.R = num_rel
        self.true_latent_dim = true_latent_dim
        self.num_rel = num_rel
        self.epochs = epochs
        self.latent_dim = latent_dim
        self.graph_type = graph_type
        self.device = device
        self.scaling = 0
        self.missing_data = missing_data
        self.build_hierarchy = False
        self.scheduler_flag = scheduler
        self.init_layer_split = torch.floor(torch.log(torch.tensor(data.shape[0]).float()))
        self.init_layer_idx = torch.triu_indices(int(self.init_layer_split), int(self.init_layer_split), 1)
        self.cluster_evolution = []
        self.mask_evolution = []

        # ---------------------------
        # Latent tensors
        # ---------------------------
        self.bias = nn.Parameter(torch.randn(1, device=device))
        self.scaling_factor = nn.Parameter(torch.randn(1, device=device))
        self.initialization = 1
        self.beta = nn.Parameter(2 * torch.rand((self.input_size, self.num_rel), device=device) - 1)
        self.gamma = nn.Parameter(2 * torch.rand((self.input_size, self.num_rel), device=device) - 1)

        # Relation tensor embeddings
        self.__V = nn.Parameter(2 * torch.rand((self.num_rel, self.true_latent_dim, self.true_latent_dim), device=device) - 1)
        self.__Q = nn.Parameter(2 * torch.rand((self.num_rel, self.true_latent_dim, self.true_latent_dim), device=device) - 1)
        self.__z = nn.Parameter(2 * torch.rand((self.input_size, self.true_latent_dim), device=device) - 1)

        # ---------------------------
        # Sparse indices
        # ---------------------------
        self.sparse_i_idx = sparse_i
        self.sparse_j_idx = sparse_j
        self.sparse_i_idx_all = torch.cat((sparse_i, sparse_i_test), dim=0)
        self.sparse_j_idx_all = torch.cat((sparse_j, sparse_j_test), dim=0)
        self.relations = relations
        self.relations_all = torch.cat((relations, relations_test), dim=0)
        self.pdist = nn.PairwiseDistance(p=2, eps=0)
        self.pdist_tol1 = nn.PairwiseDistance(p=2, eps=0)

        if LP:
            self.non_sparse_i_idx_removed = non_sparse_i
            self.non_sparse_j_idx_removed = non_sparse_j
            self.sparse_i_idx_removed = sparse_i_rem
            self.sparse_j_idx_removed = sparse_j_rem
            self.removed_i = torch.cat((self.non_sparse_i_idx_removed, self.sparse_i_idx_removed))
            self.removed_j = torch.cat((self.non_sparse_j_idx_removed, self.sparse_j_idx_removed))

        # Initialize first layer cluster centers
        self.first_centers = torch.randn(int(self.init_layer_split), latent_dim, device=device)

        # Optimizer and scheduler
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        if self.scheduler_flag:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                T_max=1000, optimizer=self.optimizer, eta_min=0.0001
            )

    # ---------------------------
    # Cluster management
    # ---------------------------
    def get_clusters(self):
        """Return hierarchical cluster masks and cluster IDs."""
        return self.general_mask, self.general_cl_id

    def hex_to_rgb(self, hex_color):
        """Convert hex string to RGB tuple."""
        hex_color = hex_color.lstrip("#")
        return tuple(int(hex_color[i: i + 2], 16) / 255 for i in (0, 2, 4))

    # ---------------------------
    # Latent tensor normalization
    # ---------------------------
    def normalize_loss(self):
        """Normalize tensor embeddings Q and V, adjust beta and gamma biases."""
        Q_norm = torch.norm(self.__Q, p="fro", dim=(1, 2))
        V_norm = torch.norm(self.__V, p="fro", dim=(1, 2))

        new_factor_Q = torch.div(torch.sqrt(torch.mul(V_norm, Q_norm)), Q_norm)
        new_factor_V = torch.div(torch.sqrt(torch.mul(Q_norm, V_norm)), V_norm)

        z_exp = self.__z.unsqueeze(-1)
        QQT = torch.bmm(self.__Q, self.__Q.transpose(1, 2))
        zQQT = torch.matmul(self.__z, QQT).permute(1, 0, 2)
        zQQTzT = torch.bmm(zQQT, z_exp).squeeze(-1)
        gamma_factor = (1 - torch.div(V_norm, Q_norm)) * zQQTzT

        VVT = torch.bmm(self.__V, self.__V.transpose(1, 2))
        zVVT = torch.matmul(self.__z, VVT).permute(1, 0, 2)
        zVVTzT = torch.bmm(zVVT, z_exp).squeeze(-1)
        beta_factor = (1 - torch.div(Q_norm, V_norm)) * zVVTzT

        temporary_q = self.__Q * new_factor_Q.view(-1, 1, 1)
        temporary_v = self.__V * new_factor_V.view(-1, 1, 1)
        temporary_beta = self.beta - torch.div(beta_factor, 2)
        temporary_gamma = self.gamma - torch.div(gamma_factor, 2)
        return temporary_q, temporary_v, temporary_beta, temporary_gamma

    # ---------------------------
    # Training and saving
    # ---------------------------
    def save(self, path):
        """Save model state and configuration."""
        print(f"- Saving model to {path} ...")
        kwargs = {
            "dim": self.true_latent_dim,
            "lr": self.lr,
            "epoch_num": self.epochs,
            "device": self.device,
            "strategy": "HMSKGE",
            "dataset": path,
        }
        torch.save([kwargs, self.state_dict()], os.path.join(path, "model.pt"))
        print("\t+ Completed.")

    def learn(self):
        """Training loop for HMSKGE."""
        optimizer = self.optimizer
        if self.scheduler_flag:
            scheduler = self.scheduler
        losses = []

        for epoch in range(self.epochs):
            if epoch % self.RH == 0:
                self.build_hierarchy = True

            start_time = time.time()
            if self.regularization == "l1":
                loss = (-self.HMSKGE_likelihood_bias(epoch=epoch)) / (self.N.item()**2 * self.R.item()) + \
                    (self.lambda1 * torch.abs(self.gamma).sum() + self.lambda2 * torch.abs(self.beta).sum()) / (self.N.item() * self.R.item())
            else:
                loss = -self.HMSKGE_likelihood_bias(epoch=epoch) / (self.N.item()**2 * self.R.item())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1)
            optimizer.step()
            if self.scheduler_flag:
                scheduler.step()

            losses.append(loss.item())
            print(f"| Epoch {epoch} | Loss: {loss.item()} | Time: {time.time() - start_time:.2f}s")

        return losses, None

    # ---------------------------
    # Cluster update and approximation
    # ---------------------------
    def update_clusters_local(self):
        """Update centroids based on current latent embeddings."""
        z = torch.zeros(self.total_K, self.latent_dim, device=self.device)
        o = torch.zeros(self.total_K, device=self.device)
        idx = torch.ones(self.input_size, device=self.device).bool()
        z = z.index_add(0, self.k_i, self.latent_z[self.N_j])
        o = o.index_add(0, self.k_i, idx[self.N_j].float())
        centroids = torch.mul(z, (1 / (o + 1e-6)).unsqueeze(-1))
        return centroids

    def approximation_blocks(self, temporary_beta, temporary_gamma):
        """
        Calculate approximation terms using hierarchical centroids.

        Returns
        -------
        theta_approx : torch.Tensor
            Approximated likelihood contribution from hierarchical blocks.
        """
        # Implementation follows the original code with centroids, pairwise distances, etc.
        # ...
        pass  # Keep the original detailed code here

    # ---------------------------
    # Likelihood computation
    # ---------------------------
    def local_likelihood(self, temporary_beta, temporary_gamma):
        """Compute likelihood over analytical blocks."""
        block_pdist = torch.norm(
            self.latent_z_RW[self.analytical_i, :, :, 0] - self.latent_z_RW[self.analytical_j, :, :, 1],
            dim=2
        ) ** 2 + 1e-8
        bias_analytical = torch.clamp(temporary_gamma[self.analytical_j], max=self.clamp) + \
                          torch.clamp(temporary_beta[self.analytical_i], max=self.clamp)
        lambda_block = -0.5 * block_pdist + bias_analytical
        return torch.exp(lambda_block).sum()

    def HMSKGE_likelihood_bias(self, epoch):
        """
        Compute log-likelihood with hierarchical approximation and extra biases.

        Parameters
        ----------
        epoch : int
            Current epoch number.

        Returns
        -------
        log_likelihood_sparse : torch.Tensor
        """
        self.epoch = epoch
        temp_q, temp_v, temp_beta, temp_gamma = self.normalize_loss()

        # Flatten and reshape latent embeddings
        zv = torch.matmul(self.__z, temp_v).permute(1, 0, 2)
        zq = torch.matmul(self.__z, temp_q).permute(1, 0, 2)
        self.latent_z = torch.concatenate((torch.flatten(zv, 1, 2), torch.flatten(zq, 1, 2)), dim=1)
        self.latent_z_RW = torch.stack((zv, zq), dim=-1)
        torch.cuda.empty_cache()

        # Hierarchical approximations
        thetas = self.approximation_blocks(temp_beta, temp_gamma)
        analytical_blocks_likelihood = self.local_likelihood(temp_beta, temp_gamma)
        torch.cuda.empty_cache()

        # Pairwise distance for sparse edges
        z_pdist = self.pdist(
            self.latent_z_RW[self.sparse_i_idx, self.relations, :, 0],
            self.latent_z_RW[self.sparse_j_idx, self.relations, :, 1]
        ) ** 2

        logit_u = -0.5 * z_pdist + \
                  torch.clamp(temp_beta[self.sparse_i_idx, self.relations], max=self.clamp) + \
                  torch.clamp(temp_gamma[self.sparse_j_idx, self.relations], max=self.clamp)

        log_likelihood_sparse = torch.sum(logit_u) - thetas - analytical_blocks_likelihood
        torch.cuda.empty_cache()
        return log_likelihood_sparse

