import torch
import torch.nn as nn
from torch_sparse import spspmm


class Kmeans:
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
        """
        Kmeans Distance minimization: Pytorch CUDA version
        k_centers: number of the starting centroids
        Data:Data array (if already in CUDA no need for futher transform)
        N: Dataset size
        Dim: Dataset dimensionality
        n_iter: max epoch iterations, if the centeroids not shifting any more, the calculation will cease before this max number
        full_cuda_load: send the whole matrix into CUDA for faster implementations (memory requirements)
        AVOID the use of dataloader module of Pytorch---every batch will be loaded from the CPU to GPU giving high order loading overhead
        """

        self.k_centers = k_centers
        self.N = dimensions[0]
        self.Dim = dimensions[-1]
        self.device = device
        self.flag1 = 0
        self.previous_cl_idx = previous_cl_idx
        self.initialization = initialization
        self.cluster_idx = previous_cl_idx
        self.sq_distance = sq_distance
        self.pdist_tol = nn.PairwiseDistance(p=2, eps=0)
        self.collapse_flag = False
        self.cond_control = cond_control
        self.local_cl_idx = torch.zeros(self.N, device=self.device)

        if self.initialization:
            self.centroids = init_cent
            self.cluster_idx = torch.zeros(self.N, device=device)
        else:
            if retain_structure:
                self.centroids = prev_centers

            else:
                self.centroids = torch.zeros(self.k_centers, self.Dim, device=device)
                even_idx = torch.arange(0, self.k_centers, 2, device=device)
                odd_idx = torch.arange(1, self.k_centers, 2, device=device)

                self.centroids[odd_idx, :] = prev_centers + 0.01
                self.centroids[even_idx, :] = prev_centers - 0.01
            collapse_control_avg_radius = torch.zeros(
                full_prev_centers.shape[0], device=device
            )

            collapse_control_avg_radius = collapse_control_avg_radius.index_add(
                0,
                full_prev_cl,
                0.5
                * self.sq_distance[
                    torch.arange(self.sq_distance.shape[0], device=self.device),
                    local_idx,
                ],
            )
            collapse_control_avg_radius = (
                collapse_control_avg_radius / assigned_points
            )[centroids_split]

            self.condensed_centers = (
                collapse_control_avg_radius < 10 * (self.Dim**0.5) * self.cond_control
            ).float()

            if self.condensed_centers.sum() > 0:
                self.collapse_flag = True
                # =============================================================================
                indicator = torch.cat(
                    [
                        torch.arange(
                            centroids_split.sum().long(), device=device
                        ).unsqueeze(0),
                        torch.zeros(centroids_split.sum().long(), device=device)
                        .long()
                        .unsqueeze(0),
                    ],
                    0,
                )

                centers_indicator = torch.cat(
                    [
                        torch.arange(self.previous_cl_idx.shape[0]).unsqueeze(0),
                        self.previous_cl_idx.unsqueeze(0),
                    ],
                    0,
                )

                indexC, valueC = spspmm(
                    centers_indicator,
                    torch.ones(centers_indicator.shape[1]),
                    indicator,
                    self.condensed_centers,
                    self.previous_cl_idx.shape[0],
                    centroids_split.shape[0],
                    1,
                    coalesced=True,
                )

                self.collapsed_nodes = indexC[0][valueC.bool()]
                self.collapsed_cnts = self.previous_cl_idx[valueC.bool()]
        # =============================================================================

        self.n_iter = n_iter

    def Kmeans_run(self, Data, Data_grad=None):
        for t in range(300):
            if t == 0:
                self.Kmeans_step(Data)
                self.previous_centers = self.centroids
            else:
                self.Kmeans_step(Data)
                if self.pdist_tol(self.previous_centers, self.centroids).sum() < 1e-4:
                    break
                self.previous_centers = self.centroids
        if self.collapse_flag:
            self.cluster_idx[self.collapsed_nodes] = (
                2 * self.collapsed_cnts
                + torch.randint(0, 2, (self.collapsed_cnts.shape[0],))
            )
        if Data_grad is None:
            self.update_clusters(self.cluster_idx, self.sq_distance, Data)
        else:
            self.update_clusters(self.cluster_idx, self.sq_distance, Data_grad)

        if self.initialization:
            sparse_mask = torch.sparse.FloatTensor(
                torch.cat(
                    (
                        self.cluster_idx.unsqueeze(-1),
                        torch.arange(self.N, device=self.device).unsqueeze(-1),
                    ),
                    1,
                ).t(),
                torch.ones(self.N, device=self.device),
                torch.Size([self.k_centers, self.N]),
            )
        else:
            sparse_mask = torch.sparse.FloatTensor(
                torch.cat(
                    (
                        self.cluster_idx.unsqueeze(-1),
                        torch.arange(self.N, device=self.device).unsqueeze(-1),
                    ),
                    1,
                ).t(),
                torch.ones(self.N, device=self.device),
                torch.Size([self.k_centers, self.N]),
            )

        return sparse_mask, self.cluster_idx, self.local_cl_idx, self.sq_distance

    def Kmeans_step(self, Data):
        cluster_idx, sq_distance = self.calc_idx(Data)
        self.update_clusters(cluster_idx, sq_distance, Data)

    def calc_idx(self, Data):
        sq_distance = self.calc_dis(Data)
        _, cluster_idx = torch.min(sq_distance, dim=-1)
        self.local_cl_idx = torch.zeros(self.N)
        if self.initialization:
            self.local_cl_idx = cluster_idx
            self.cluster_idx = cluster_idx
        else:
            self.local_cl_idx = cluster_idx
            self.cluster_idx = self.local_cl_idx + 2 * self.previous_cl_idx

        return self.cluster_idx, sq_distance

    def calc_dis(self, Data):
        with torch.no_grad():
            if self.initialization:
                sq_distance = (
                    (
                        (Data.unsqueeze(dim=1) - self.centroids.unsqueeze(dim=0)) ** 2
                    ).sum(-1)
                ) + 1e-06
            else:
                sq_distance = (
                    (
                        Data.unsqueeze(dim=1)
                        - self.centroids.view(-1, 2, self.Dim)[
                            self.previous_cl_idx, :, :
                        ]
                    )
                    ** 2
                ).sum(-1) + 1e-06
        self.sq_distance = sq_distance
        return sq_distance

    def update_clusters(self, cluster_idx, sq_distance, Data):
        z = torch.zeros(self.k_centers, self.Dim, device=self.device)
        o = torch.zeros(self.k_centers, device=self.device)
        idx = torch.ones(self.N, device=self.device).bool()
        z = z.index_add(0, cluster_idx[idx], Data[idx])
        o = o.index_add(0, cluster_idx[idx], idx.float())

        self.centroids = torch.mul(z, (1 / (o + 1e-06)).unsqueeze(-1))
