import torch
import torch.nn as nn
from torch_sparse import spspmm


# ---------------------------
# KMeans Clustering Class
# ---------------------------
class KMeans:
    """
    KMeans clustering implementation in PyTorch with optional CUDA support.

    This class supports initialization from previous centroids, 
    collapsing small clusters, and sparse cluster assignments.

    Parameters
    ----------
    cond_control : float
        Collapse threshold factor for clusters.
    k_centers : int
        Number of clusters (centroids).
    dimensions : tuple
        Shape of the data (N, D) where N is number of points, D is dimensionality.
    init_cent : torch.Tensor, optional
        Initial centroids (if available).
    split_mask : torch.Tensor, optional
        Mask used for splitting centroids.
    previous_cl_idx : torch.Tensor, optional
        Cluster indices from previous iteration.
    full_prev_cl : torch.Tensor, optional
        Full cluster indices from previous step (for collapse logic).
    prev_centers : torch.Tensor, optional
        Previous centroids to retain structure.
    full_prev_centers : torch.Tensor, optional
        All previous centroids (used for collapse calculation).
    centroids_split : torch.Tensor, optional
        Split indicator for centroids.
    assigned_points : torch.Tensor, optional
        Number of points assigned to previous centroids.
    sq_distance : torch.Tensor, optional
        Squared distance matrix.
    local_idx : torch.Tensor, optional
        Local indices for distance calculation.
    initialization : int, default=1
        If 1, use provided initial centroids; else initialize based on previous centroids.
    retain_structure : bool, default=False
        Whether to retain previous centroid structure when initializing.
    device : torch.device, optional
        Device to store tensors (CPU or CUDA).
    n_iter : int, default=300
        Maximum number of iterations.
    """

    def __init__(
        self,
        cond_control,
        k_centers,
        dimensions,
        init_cent=None,
        split_mask=None,
        previous_cl_idx=None,
        full_prev_cl=None,
        prev_centers=None,
        full_prev_centers=None,
        centroids_split=None,
        assigned_points=None,
        sq_distance=None,
        local_idx=None,
        initialization=1,
        retain_structure=False,
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        n_iter=300,
    ):
        self.k_centers = k_centers
        self.N, self.Dim = dimensions
        self.device = device
        self.cond_control = cond_control
        self.initialization = initialization
        self.previous_cl_idx = previous_cl_idx
        self.sq_distance = sq_distance
        self.cluster_idx = previous_cl_idx
        self.pdist_tol = nn.PairwiseDistance(p=2, eps=0)
        self.collapse_flag = False
        self.local_cl_idx = torch.zeros(self.N, device=self.device)

        # ---------------------------
        # Centroid Initialization
        # ---------------------------
        if self.initialization:
            # Use provided initial centroids
            self.centroids = init_cent
            self.cluster_idx = torch.zeros(self.N, device=device)
        else:
            if retain_structure:
                # Retain previous centroids
                self.centroids = prev_centers
            else:
                # Slightly perturb previous centroids
                self.centroids = torch.zeros(self.k_centers, self.Dim, device=device)
                even_idx = torch.arange(0, self.k_centers, 2, device=device)
                odd_idx = torch.arange(1, self.k_centers, 2, device=device)
                self.centroids[odd_idx, :] = prev_centers + 0.01
                self.centroids[even_idx, :] = prev_centers - 0.01

            # ---------------------------
            # Collapse control
            # ---------------------------
            collapse_avg_radius = torch.zeros(full_prev_centers.shape[0], device=device)
            collapse_avg_radius = collapse_avg_radius.index_add(
                0,
                full_prev_cl,
                0.5 * self.sq_distance[
                    torch.arange(self.sq_distance.shape[0], device=self.device), local_idx
                ],
            )
            collapse_avg_radius = (collapse_avg_radius / assigned_points)[centroids_split]

            self.condensed_centers = (
                collapse_avg_radius < 10 * (self.Dim**0.5) * self.cond_control
            ).float()

            if self.condensed_centers.sum() > 0:
                self.collapse_flag = True
                # Sparse matrix mapping for collapsed nodes
                indicator = torch.cat([
                    torch.arange(centroids_split.sum().long(), device=device).unsqueeze(0),
                    torch.zeros(centroids_split.sum().long(), device=device).long().unsqueeze(0)
                ], dim=0)

                centers_indicator = torch.cat([
                    torch.arange(self.previous_cl_idx.shape[0]).unsqueeze(0),
                    self.previous_cl_idx.unsqueeze(0)
                ], dim=0)

                indexC, valueC = spspmm(
                    centers_indicator,
                    torch.ones(centers_indicator.shape[1], device=device),
                    indicator,
                    self.condensed_centers,
                    self.previous_cl_idx.shape[0],
                    centroids_split.shape[0],
                    1,
                    coalesced=True
                )

                self.collapsed_nodes = indexC[0][valueC.bool()]
                self.collapsed_cnts = self.previous_cl_idx[valueC.bool()]

        self.n_iter = n_iter

    # ---------------------------
    # Main KMeans Runner
    # ---------------------------
    def run(self, Data, Data_grad=None):
        """
        Run KMeans iterations until convergence or maximum iteration reached.

        Parameters
        ----------
        Data : torch.Tensor
            Input data of shape (N, Dim).
        Data_grad : torch.Tensor, optional
            Alternative data for gradient update.

        Returns
        -------
        sparse_mask : torch.sparse_coo_tensor
            Sparse assignment matrix (k_centers x N).
        cluster_idx : torch.Tensor
            Cluster assignment for each point.
        local_cl_idx : torch.Tensor
            Local cluster assignment (used internally).
        sq_distance : torch.Tensor
            Squared distance between points and centroids.
        """
        for t in range(self.n_iter):
            self.KMeans_step(Data)
            if t > 0 and self.pdist_tol(self.previous_centers, self.centroids).sum() < 1e-4:
                break
            self.previous_centers = self.centroids.clone()

        # Handle collapsed nodes
        if self.collapse_flag:
            self.cluster_idx[self.collapsed_nodes] = (
                2 * self.collapsed_cnts +
                torch.randint(0, 2, (self.collapsed_cnts.shape[0],), device=self.device)
            )

        # Update clusters
        data_for_update = Data_grad if Data_grad is not None else Data
        self.update_clusters(self.cluster_idx, self.sq_distance, data_for_update)

        # Construct sparse assignment mask
        sparse_mask = torch.sparse_coo_tensor(
            torch.cat((
                self.cluster_idx.unsqueeze(-1),
                torch.arange(self.N, device=self.device).unsqueeze(-1)
            ), dim=1).t(),
            torch.ones(self.N, device=self.device),
            torch.Size([self.k_centers, self.N])
        )

        return sparse_mask, self.cluster_idx, self.local_cl_idx, self.sq_distance

    # ---------------------------
    # Single KMeans Step
    # ---------------------------
    def KMeans_step(self, Data):
        cluster_idx, sq_distance = self.calc_idx(Data)
        self.update_clusters(cluster_idx, sq_distance, Data)

    # ---------------------------
    # Calculate Cluster Indices
    # ---------------------------
    def calc_idx(self, Data):
        """
        Compute cluster indices for each data point based on distance to centroids.

        Returns
        -------
        cluster_idx : torch.Tensor
            Cluster assignments for each point.
        sq_distance : torch.Tensor
            Squared distances of each point to all centroids.
        """
        sq_distance = self.calc_dis(Data)
        _, cluster_idx = torch.min(sq_distance, dim=-1)

        # Assign local or global cluster indices
        if self.initialization:
            self.local_cl_idx = cluster_idx
            self.cluster_idx = cluster_idx
        else:
            self.local_cl_idx = cluster_idx
            self.cluster_idx = self.local_cl_idx + 2 * self.previous_cl_idx

        return self.cluster_idx, sq_distance

    # ---------------------------
    # Calculate Distances
    # ---------------------------
    def calc_dis(self, Data):
        """
        Compute squared Euclidean distance between data points and centroids.

        Returns
        -------
        sq_distance : torch.Tensor
            Squared distances.
        """
        with torch.no_grad():
            if self.initialization:
                sq_distance = ((Data.unsqueeze(1) - self.centroids.unsqueeze(0)) ** 2).sum(-1) + 1e-6
            else:
                sq_distance = ((Data.unsqueeze(1) - self.centroids.view(-1, 2, self.Dim)[self.previous_cl_idx, :, :]) ** 2).sum(-1) + 1e-6

        self.sq_distance = sq_distance
        return sq_distance

    # ---------------------------
    # Update Cluster Centroids
    # ---------------------------
    def update_clusters(self, cluster_idx, sq_distance, Data):
        """
        Update centroid positions based on current cluster assignments.

        Parameters
        ----------
        cluster_idx : torch.Tensor
            Current cluster assignment of each point.
        sq_distance : torch.Tensor
            Squared distances (optional, stored internally).
        Data : torch.Tensor
            Data points to update centroids.
        """
        z = torch.zeros(self.k_centers, self.Dim, device=self.device)
        o = torch.zeros(self.k_centers, device=self.device)
        idx_mask = torch.ones(self.N, device=self.device).bool()
        z = z.index_add(0, cluster_idx[idx_mask], Data[idx_mask])
        o = o.index_add(0, cluster_idx[idx_mask], idx_mask.float())
        self.centroids = z / (o.unsqueeze(-1) + 1e-6)
