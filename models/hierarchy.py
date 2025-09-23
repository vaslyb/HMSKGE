import torch
from models.kmeans import Kmeans
from torch_sparse import spspmm
from copy import deepcopy


class Hierarchy:
    """
    Hierarchy class to construct a hierarchical clustering tree using K-means.

    Attributes:
        minimum_points (int): Minimum number of points required to split a cluster.
        init_layer_split (int): Initial number of clusters at the first layer.
        max_layers (int): Maximum depth of the hierarchy (3 * init_layer_split).
        cond_control (float): Condition control parameter for K-means.
        general_mask (list): Stores node masks for each level of the tree.
        general_cl_id (list): Stores cluster IDs for each level of the tree.
        leaf_centroids (list): Centroids of leaf clusters.
        general_centroids_sub (list): Centroids of clusters at each level.
        K_leafs (int): Total number of leaf clusters.
    """

    def __init__(self, minimum_points, init_layer_split):
        self.minimum_points = minimum_points
        self.init_layer_split = init_layer_split
        self.max_layers = 3 * init_layer_split
        self.cond_control = 0.001

        # Tracking cluster assignments and masks
        self.general_mask = []
        self.general_cl_id = []

        # Other initialization
        self.leaf_centroids = []
        self.general_centroids_sub = []
        self.missing_center_i = []
        self.missing_center_j = []
        self.removed_bias_i = []
        self.removed_bias_j = []
        self.split_history = []
        self.total_K = int(self.init_layer_split)

    # -----------------------
    # Main Recursive Clustering
    # -----------------------
    def kmeans_tree_recursively(self, depth, initial_cntrs):
        """
        Recursively constructs a hierarchical K-means tree.

        Args:
            depth (int): Maximum depth of the hierarchy to grow.
            initial_cntrs (torch.Tensor): Initial cluster centroids for the first K-means.
        
        Returns:
            torch.Tensor: Centroids of the first layer.
        """
        # Reset general storage
        self.general_mask = []
        self.general_cl_id = []
        self.leaf_centroids = []
        self.general_centroids_sub = []

        flag_uneven_split = False
        global_cl = torch.zeros(self.latent_z.shape[0]).long()
        initial_mask = torch.arange(self.latent_z.shape[0])
        init_id = 0
        sum_leafs = 0

        # Initialize K-means for the first layer
        model = Kmeans(
            cond_control=self.cond_control,
            k_centers=int(self.init_layer_split),
            dimensions=self.latent_z.shape,
            init_cent=initial_cntrs,
            device=self.device,
        )
        sparse_mask, cl_idx, local_idx, sq_distance = model.Kmeans_run(
            deepcopy(self.latent_z.detach()), self.latent_z
        )

        self.general_mask.append(torch.arange(self.input_size))
        self.general_cl_id.append(cl_idx)
        self.centroids_layer1 = model.centroids
        full_prev_cl = cl_idx
        first_centers = model.centroids.detach()
        split_flag = 1

        # Handle missing data if present
        if self.missing_data:
            self.missing_data_positions(cl_idx, sparse_mask, first_layer=True)

        # -----------------------
        # Hierarchical Recursion
        # -----------------------
        for i in range(depth):
            if i == self.max_layers:
                self.cond_control *= 10
                print(self.cond_control)
            if i > 29:
                print(i)

            # Compute points in each cluster
            assigned_points = torch.zeros(sparse_mask.shape[0])
            assigned_points[torch.sparse.sum(sparse_mask, 1)._indices()[0]] = (
                torch.sparse.sum(sparse_mask, 1)._values()
            )

            # Determine which clusters can be split
            self.splitting_criterion = assigned_points > self.minimum_points

            # Mask indicating points available for splitting
            self.mask_split = torch.sparse.mm(
                sparse_mask.transpose(0, 1),
                self.splitting_criterion.unsqueeze(-1).float(),
            ).squeeze(-1).bool()

            # Check if all clusters in this layer are eligible for splitting
            split_flag = self.splitting_criterion.sum() == int(sparse_mask.shape[0])

            # Process leaf nodes (clusters not eligible for splitting)
            if not split_flag:
                leaf_mask = (assigned_points <= self.minimum_points) & (assigned_points > 0)
                if leaf_mask.sum() > 0:
                    with torch.no_grad():
                        self.leaf_centroids.append(model.centroids[leaf_mask])

                    sum_leafs += leaf_mask.sum()
                    clu_ids = torch.arange(init_id, sum_leafs)
                    cl_vec = torch.zeros(sparse_mask.shape[0]).long()
                    cl_vec[leaf_mask] = clu_ids
                    init_id = sum_leafs

                    mask_leaf = torch.sparse.mm(
                        sparse_mask.transpose(0, 1), cl_vec.unsqueeze(-1).float()
                    )

                    gl_idx = torch.sparse.mm(
                        sparse_mask.transpose(0, 1), leaf_mask.unsqueeze(-1).float()
                    ).squeeze(-1).bool()

                    gl_idx2 = gl_idx
                    if gl_idx.shape[0] != global_cl.shape[0]:
                        gl_idx = initial_mask[gl_idx].long()

                    global_cl[gl_idx] = mask_leaf.long().squeeze(-1)[gl_idx2]
                    self.K_leafs = sum_leafs

            # Stop recursion if no cluster is splittable
            if self.splitting_criterion.sum() == 0:
                break

            # Get indices of clusters to split
            splited_cl_ids_i = torch.where(self.splitting_criterion.float() == 1)[0]

            if not split_flag:
                flag_uneven_split = True
                splited_cl_ids_j = torch.arange(splited_cl_ids_i.shape[0])
                index_split = torch.cat(
                    (splited_cl_ids_i.unsqueeze(0), splited_cl_ids_j.unsqueeze(0)), 0
                )
                self.ind, self.val = spspmm(
                    sparse_mask._indices()[[1, 0]],
                    torch.ones(sparse_mask._indices().shape[1]),
                    index_split,
                    torch.ones(splited_cl_ids_j.shape[0]),
                    sparse_mask.shape[1],
                    self.splitting_criterion.shape[0],
                    splited_cl_ids_i.shape[0],
                    coalesced=True,
                )
                initial_mask = initial_mask[self.ind[0, :].long()]
                self.mask_split = initial_mask
                cl_idx = self.ind[1, :].long()

            if flag_uneven_split:
                self.mask_split = initial_mask

            # Run K-means for the next layer
            model = Kmeans(
                cond_control=self.cond_control,
                k_centers=2 * int(splited_cl_ids_i.shape[0]),
                dimensions=self.latent_z[self.mask_split].shape,
                split_mask=self.mask_split,
                previous_cl_idx=cl_idx,
                full_prev_cl=full_prev_cl,
                prev_centers=model.centroids.detach()[self.splitting_criterion],
                full_prev_centers=model.centroids.detach(),
                centroids_split=self.splitting_criterion,
                assigned_points=assigned_points,
                sq_distance=sq_distance,
                local_idx=local_idx,
                initialization=0,
                retain_structure=False,
                device=self.device,
            )

            sparse_mask, cl_idx, local_idx, sq_distance = model.Kmeans_run(
                deepcopy(self.latent_z.detach()[self.mask_split]),
                self.latent_z[self.mask_split],
            )

            full_prev_cl = cl_idx
            self.general_mask.append(torch.arange(self.input_size) if cl_idx.shape[0] == self.input_size else self.mask_split)
            starting_center_id = self.total_K
            self.total_K += 2 * int(self.splitting_criterion.sum())
            self.general_cl_id.append(cl_idx + starting_center_id)
            self.general_centroids_sub.append(model.centroids)

            if self.missing_data:
                self.missing_data_positions(
                    cl_idx,
                    sparse_mask,
                    starting_center_id=starting_center_id,
                    first_layer=False,
                )

        self.global_cl_likelihood_mask(global_cl)
        return first_centers

    # -----------------------
    # Utility Methods
    # -----------------------
    def global_cl_likelihood_mask(self, global_cl):
        """
        Compute mask required for analytical evaluation of the last layer.

        Args:
            global_cl (torch.Tensor): Global cluster assignments for all nodes.
        """
        N_values = torch.arange(global_cl.shape[0])
        indices_N_K = torch.cat([N_values.unsqueeze(0), global_cl.unsqueeze(0)], 0)
        values = torch.ones(global_cl.shape[0])
        self.global_cl = global_cl

        indexC, valueC = spspmm(
            indices_N_K,
            values,
            indices_N_K[[1, 0]],
            values,
            global_cl.shape[0],
            self.K_leafs,
            global_cl.shape[0],
            coalesced=True,
        )
        self.analytical_i = indexC[0]
        self.analytical_j = indexC[1]
