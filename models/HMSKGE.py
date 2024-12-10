import torch
import torch.nn as nn
import numpy as np
import torch_sparse
from models.hierarchy import Hierarchy
import os
import time
import matplotlib.pyplot as plt


class HMSKGE(nn.Module, Hierarchy):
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
        super(HMSKGE, self).__init__()
        Hierarchy.__init__(
            self,
            minimum_points=tree_factor
            * int(data.shape[0] / (data.shape[0] / np.log(data.shape[0]))),
            init_layer_split=3
            * torch.floor(torch.log(torch.tensor(data.shape[0]).float())),
        )
        torch.cuda.manual_seed_all(seed)
        torch.manual_seed(seed)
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
        self.cluster_evolution = []
        self.mask_evolution = []
        self.init_layer_split = torch.floor(
            torch.log(torch.tensor(data.shape[0]).float())
        )
        self.init_layer_idx = torch.triu_indices(
            int(self.init_layer_split), int(self.init_layer_split), 1
        )
        self.bias = nn.Parameter(torch.randn(1, device=device))
        self.scaling_factor = nn.Parameter(torch.randn(1, device=device))
        self.latent_dim = latent_dim
        self.initialization = 1
        self.beta = nn.Parameter(
            2 * torch.rand(size=(self.input_size, self.num_rel), device=device) - 1,
            requires_grad=True,
        )
        self.gamma = nn.Parameter(
            2 * torch.rand(size=(self.input_size, self.num_rel), device=device) - 1,
            requires_grad=True,
        )
        self.lr = lr
        self.build_hierarchy = False
        self.graph_type = graph_type
        self.scaling = 0
        # create indices to index properly the receiver and senders variable
        self.sparse_i_idx = sparse_i
        self.sparse_i_idx_all = torch.cat((sparse_i, sparse_i_test), dim=0)
        self.flag1 = 0
        self.sparse_j_idx = sparse_j
        self.sparse_j_idx_all = torch.cat((sparse_j, sparse_j_test), dim=0)
        self.relations = relations
        self.relations_all = torch.cat((relations, relations_test), dim=0)
        self.pdist = nn.PairwiseDistance(p=2, eps=0)
        self.missing_data = missing_data
        self.CUDA = True
        self.pdist_tol1 = nn.PairwiseDistance(p=2, eps=0)

        self.device = device

        if LP:
            self.non_sparse_i_idx_removed = non_sparse_i
            self.non_sparse_j_idx_removed = non_sparse_j
            self.sparse_i_idx_removed = sparse_i_rem
            self.sparse_j_idx_removed = sparse_j_rem
            self.removed_i = torch.cat(
                (self.non_sparse_i_idx_removed, self.sparse_i_idx_removed)
            )
            self.removed_j = torch.cat(
                (self.non_sparse_j_idx_removed, self.sparse_j_idx_removed)
            )

        self.first_centers = torch.randn(
            int(torch.round(torch.log(torch.tensor(data.shape[0]).float()))),
            latent_dim,
            device=device,
        )

        self.__V = torch.nn.Parameter(
            2
            * torch.rand(
                size=(self.num_rel, self.true_latent_dim, self.true_latent_dim),
                device=device,
            )
            - 1,
            requires_grad=True,
        )
        self.__Q = torch.nn.Parameter(
            2
            * torch.rand(
                size=(self.num_rel, self.true_latent_dim, self.true_latent_dim),
                device=device,
            )
            - 1,
            requires_grad=True,
        )
        self.__z = torch.nn.Parameter(
            2 * torch.rand(size=(self.input_size, self.true_latent_dim), device=device)
            - 1,
            requires_grad=True,
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.scheduler_flag = scheduler
        if self.scheduler_flag:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                T_max=1000, optimizer=self.optimizer, eta_min=0.0001
            )

    def get_clusters(self):
        return self.general_mask, self.general_cl_id

    def hex_to_rgb(self, hex_color):
        hex_color = hex_color.lstrip("#")
        return tuple(int(hex_color[i : i + 2], 16) / 255 for i in (0, 2, 4))

    def plot(self, loss_values, plot_path):
        # Plot loss
        epochs = list(range(1, len(loss_values) + 1))
        plt.plot(epochs, loss_values)
        plt.title("Loss Over Epochs")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.grid(True)
        new_directory = plot_path.split("loss.png")[0]
        if not os.path.exists(new_directory):
            os.makedirs(new_directory)
        plt.savefig(new_directory + "loss.png")
        plt.close()
        
        # Plot matrices per relation
        
        # sort the nodes based on the hierarchy
        sortded_idx = dict()
        count = 0  
        while count < len(self.general_cl_id):
            mask = self.general_mask[count] # which nodes are clustered?
            idx = self.general_cl_id[count] # the nodes based on the cluster id
            if len(mask)== self.input_size: # if all nodes are included do not do anything
                sortded_idx = dict(zip(idx.argsort().tolist(), range(len(idx.tolist())))) 
            else: # if not all nodes are included, then sort the nodes within the previous cluster
                if count != 0:
                    size_clusters, clusters = torch.unique(self.general_cl_id[count-1], return_counts=True) # how many nodes are in each cluster?
                    prev_mask = self.general_mask[count-1] # which nodes are clustered in the previous cluster?
                    prev_idx = self.general_cl_id[count-1].argsort() # sort the nodes based on the cluster id in the previous cluster
                    init_size_of_clusters = 0
                for num_clust in range(len(size_clusters)):
                    init_size_of_clusters += size_clusters[num_clust] 
                    if init_size_of_clusters == size_clusters[0]:  
                        temp_idx = prev_idx[:init_size_of_clusters] # 
                        temp_mask = prev_mask[temp_idx]
                    else:
                        temp_idx = prev_idx[init_size_of_clusters:init_size_of_clusters+size_clusters[num_clust]]
                        temp_mask = prev_mask[temp_idx]
                    final_mask = list()
                    final_idx = list()
                    # find which nodes are further clustered in this level
                    for node_to_check in temp_mask:
                        indices = (mask == node_to_check).nonzero(as_tuple=True)[0]  # Indices where it matches
                        if indices.numel() > 0:  # Check if any match is found
                            final_mask.append(node_to_check)
                            final_idx.append(idx[indices].item())
                        else:
                            continue
                    final_mask = torch.tensor(final_mask)
                    final_idx = torch.tensor(final_idx) 
                    # sort the nodes that exists in the same cluster in the previous level
                    alter_ids = {list(sortded_idx.keys())[i]: list(sortded_idx.values())[i] for i in range(len(list(sortded_idx.keys()))) if i in final_mask}
                    if len(list(alter_ids.values())) == 0:
                        continue
                    min_value = min(list(alter_ids.values()))
                    # assign them new ids
                    for num_id in range(len(temp_mask)):
                        sortded_idx[temp_mask[num_id]] = min_value + num_id
            count += 1
        # sort the nodes based on the first clustering
        # idx_2 = self.general_cl_id[0].argsort()
        # sortded_idx_2 = dict(zip(idx_2.tolist(), range(len(idx_2.tolist()))))
        # if not os.path.exists(new_directory + "./clustered_2/"):
        #     os.makedirs(new_directory + "./clustered_2/")   
                 
        clust_node = dict(
            zip(range(len(idx.tolist())), self.general_cl_id[0][idx].tolist())
        )
        clus, _ = torch.unique(self.general_cl_id[0], return_counts=True)

        if not os.path.exists(new_directory + "./clustered/"):
            os.makedirs(new_directory + "./clustered/")

        if not os.path.exists(new_directory + "./raw/"):
            os.makedirs(new_directory + "./raw/")
            
        for relation in range(self.num_rel):
            mask = self.relations_all == relation
            sp_i = self.sparse_i_idx_all[mask]
            sp_j = self.sparse_j_idx_all[mask]

            plt.scatter(
                sp_i.tolist(), sp_j.tolist(), s=5, c="black", marker="s", alpha=0.8
            )
            plt.axis("off")  # Turn off axes
            plt.savefig(
                new_directory + f"./raw/adjacency_matrix_{relation}.png",
                bbox_inches="tight",
                pad_inches=0,
            )
            plt.clf()
        
            # uncolored
            sp_i_1 = torch.tensor([sortded_idx[node] for node in sp_i.tolist()]).tolist()
            sp_j_1 = torch.tensor([sortded_idx[node] for node in sp_j.tolist()]).tolist()
            plt.scatter(sp_i_1, sp_j_1, s=5, c="black", marker="s", alpha=0.8)
            plt.axis("off")  # Turn off axes
            plt.savefig(
                plot_path + f"/clustered/adjacency_matrix_{relation}.png",
                bbox_inches="tight",
                pad_inches=0,
            )
            plt.clf()
            
            # sp_i_2 = torch.tensor([sortded_idx_2[node] for node in sp_i.tolist()]).tolist()
            # sp_j_2 = torch.tensor([sortded_idx_2[node] for node in sp_j.tolist()]).tolist()
            # plt.scatter(sp_i_2, sp_j_2, s=5, c="black", marker="s", alpha=0.8)
            # plt.axis("off")  # Turn off axes
            # plt.savefig(
            #     plot_path + f"/clustered_2/adjacency_matrix_{relation}.png",
            #     bbox_inches="tight",
            #     pad_inches=0,
            # )
            # plt.clf()
            
            # colored
            # nodes_i = {}
            # nodes_j = {}
            # sp_i = [sortded_idx[node] for node in sp_i.tolist()]
            # sp_j = [sortded_idx[node] for node in sp_j.tolist()]
            # for iter in range(-1, len(clus)):
            #     nodes_i[iter] = []
            #     nodes_j[iter] = []
            # for iter in range(len(sp_i)):
            #     if clust_node[sp_i[iter]] == clust_node[sp_j[iter]]:
            #         cluster_id = clust_node[sp_i[iter]]
            #         nodes_i[cluster_id].append(sp_i[iter])
            #         nodes_j[cluster_id].append(sp_j[iter])
            #     else:
            #         nodes_i[-1].append(sp_i[iter])
            #         nodes_j[-1].append(sp_j[iter])
            # if self.num_rel == 26:
            #     color_palette = ["#124076", "#7F9F80", "#F9E897", "#FFC374", "#000000"]
            # else:
            #     color_palette = [
            #         "#09254C",
            #         "#0B3766",
            #         "#0E497F",
            #         "#0F5B99",
            #         "#3C79A2",
            #         "#518BB2",
            #         "#669DC2",
            #         "#7BAFD2",
            #         "#90C1E2",
            #         "#A5D3F2",
            #         "#123966",
            #         "#123580",
            #         "#1253A0",
            #         "#000000",
            #     ]
            # rgb_colors = [self.hex_to_rgb(color) for color in color_palette]
            # all_nodes_i = []
            # all_nodes_j = []
            # all_colors = []
            # for cluster in clus:
            #     all_nodes_i.extend(nodes_i[cluster.item()])
            #     all_nodes_j.extend(nodes_j[cluster.item()])
            #     all_colors.extend(
            #         [rgb_colors[cluster.item()]] * len(nodes_i[cluster.item()])
            #     )
            # all_nodes_i.extend(nodes_i[-1])
            # all_nodes_j.extend(nodes_j[-1])
            # all_colors.extend([rgb_colors[-1]] * len(nodes_i[-1]))

            # plt.scatter(
            #     all_nodes_i, all_nodes_j, s=5, c=all_colors, marker="s", alpha=0.8
            # )
            # plt.axis("off")
            # plt.savefig(
            #     new_directory + f"./clustered/adjacency_matrix_{relation}.png",
            #     bbox_inches="tight",
            #     pad_inches=0,
            # )
            # plt.clf()

    def save(self, path):
        print("- Model file is saving.")
        print(f"\t+ Target path: {path}")

        kwargs = {
            "dim": self.true_latent_dim,
            "lr": self.lr,
            "epoch_num": self.epochs,
            "device": self.device,
            "strategy": "HMSKGE",
            "dataset": path,
        }

        torch.save([kwargs, self.state_dict()], path + "/model.pt")
        print("\t+ Completed.")

    def learn(self):
        optimizer = self.optimizer
        if self.scheduler_flag:
            scheduler = self.scheduler
        losses = []
        for epoch in range(self.epochs):
            if epoch % self.RH == 0:
                self.build_hierarchy = True
            init_time = time.time()
            if self.regularization == "l1":
                loss = (-self.HMSKGE_likelihood_bias(epoch=epoch)) / (
                    self.N.item() * self.N.item() * self.R.item()
                ) + (
                    self.lambda1 * torch.abs(self.gamma).sum()
                    + self.lambda2 * torch.abs(self.beta).sum()
                ) / (self.N.item() * self.R.item())
            else:
                loss = (-self.HMSKGE_likelihood_bias(epoch=epoch)) / (
                    self.N.item() * self.N.item() * self.R.item()
                ) + (
                    self.lambda1 * torch.abs(self.gamma).sum()
                    + self.lambda2 * torch.abs(self.beta).sum()
                ) / (self.N.item() * self.R.item())
            loss = -self.HMSKGE_likelihood_bias(epoch=epoch) / (
                self.N.item() * self.N.item() * self.R.item()
            )
            losses.append(loss.item())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1)
            optimizer.step()

            if self.scheduler_flag:
                scheduler.step()
            print(
                f"| Epoch = {epoch} | Loss/train: {loss} | Epoch Elapsed time: {time.time() - init_time}"
            )

        return losses, None

    def get_params(self):
        return (
            self.__z,
            torch.zeros(1),
            self.latent_z_RW[:, :, :, 0],
            self.latent_z_RW[:, :, :, 1],
            self.beta,
            self.gamma,
        )

    def approximation_blocks(self):
        # UPDATE the fractal structure some epochs
        if self.build_hierarchy:
            self.center_history = []

            self.build_hierarchy = False
            # centroids of the kmean procedure
            self.first_centers = torch.randn(
                int(self.init_layer_split), self.latent_dim, device=self.device
            )
            init_centroids = self.kmeans_tree_recursively(
                depth=80, initial_cntrs=self.first_centers
            )
            self.first_centers = init_centroids
            # total number of centroids of the hierarchy
            self.center_history = []

            # cluster assignemnts based on the whole fractal structure
            self.k_i = torch.cat(self.general_cl_id)
            self.N_j = torch.cat(self.general_mask)
            # calculate total NxK spase mask of cluster allocation
            self.general_matrix = torch.sparse_coo_tensor(
                torch.cat((self.k_i.unsqueeze(0), self.N_j.unsqueeze(0)), 0),
                torch.ones(self.N_j.shape[0]),
                torch.Size([self.total_K, self.input_size]),
            )
            # pairwise distances of the first layer
            k_distance_first_layer = torch.exp(
                -0.5 * torch.pdist(self.centroids_layer1) ** 2
            )
            # pairwise distances of the subsequent centroids
            total_centroids = torch.cat(self.general_centroids_sub)
            for h_i in range(len(self.general_centroids_sub)):
                self.center_history.append(self.general_centroids_sub[h_i].shape[0])
            self.all_centroids = torch.cat((self.centroids_layer1, total_centroids))

            # create the KxK  distance matrix
            k_distance_sub = torch.exp(
                -0.5
                * self.pdist(
                    total_centroids.view(-1, 2, total_centroids.shape[-1])[:, 0, :],
                    total_centroids.view(-1, 2, total_centroids.shape[-1])[:, 1, :],
                )
                ** 2
            )
            sparse_k_idx = (
                torch.arange(
                    self.init_layer_split,
                    self.init_layer_split + total_centroids.shape[0],
                )
                .long()
                .view(-1, 2)
                .transpose(0, 1)
            )
            self.final_idx = torch.cat((self.init_layer_idx, sparse_k_idx), 1)
            self.k_exp_dist = torch.sparse_coo_tensor(
                self.final_idx,
                torch.cat((k_distance_first_layer, k_distance_sub)),
                torch.Size([self.total_K, self.total_K]),
            )

            centroids_temp = self.centroids_layer1.reshape(
                -1, self.num_rel, self.true_latent_dim, 2
            ).permute(1, 0, 2, 3)
            centroids_temp_1 = centroids_temp[:, :, :, 0]

            centroids_temp_2 = centroids_temp[:, :, :, 1]

            l1_dist = torch.cdist(centroids_temp_1, centroids_temp_2) ** 2

            i_u, j_u = torch.triu_indices(
                self.centroids_layer1.shape[0], self.centroids_layer1.shape[0], 1
            )

            self.l1_dist_up = torch.exp(-0.5 * l1_dist[:, i_u, j_u])
            self.l1_dist_lo = torch.exp(-0.5 * l1_dist[:, j_u, i_u])

            centroids_temp_sub = total_centroids.reshape(
                -1, self.num_rel, self.true_latent_dim, 2
            ).permute(1, 0, 2, 3)
            centroids_temp_sub_1 = centroids_temp_sub[:, :, :, 0]
            centroids_temp_sub_2 = centroids_temp_sub[:, :, :, 1]
            self.k_distance_sub11 = torch.exp(
                -0.5
                * self.pdist(
                    centroids_temp_sub_1.view(
                        self.num_rel, -1, 2, centroids_temp_sub_1.shape[-1]
                    )[:, :, 0, :],
                    centroids_temp_sub_2.view(
                        self.num_rel, -1, 2, centroids_temp_sub_1.shape[-1]
                    )[:, :, 1, :],
                )
                ** 2
            )
            self.k_distance_sub12 = torch.exp(
                -0.5
                * self.pdist(
                    centroids_temp_sub_1.view(
                        self.num_rel, -1, 2, centroids_temp_sub_1.shape[-1]
                    )[:, :, 1, :],
                    centroids_temp_sub_2.view(
                        self.num_rel, -1, 2, centroids_temp_sub_1.shape[-1]
                    )[:, :, 0, :],
                )
                ** 2
            )

            ij_centroids = torch.cat((self.l1_dist_up, self.k_distance_sub11), 1).view(
                -1
            )
            ji_centroids = torch.cat((self.l1_dist_lo, self.k_distance_sub12), 1).view(
                -1
            )

            self.sum_cl_idx_1 = (
                torch.sparse.mm(
                    self.general_matrix,
                    torch.exp(torch.clamp(self.beta, max=self.clamp)),
                )
                .transpose(1, 0)
                .contiguous()
            )
            self.sum_cl_idx_2 = (
                torch.sparse.mm(
                    self.general_matrix,
                    torch.exp(torch.clamp(self.gamma, max=self.clamp)),
                )
                .transpose(1, 0)
                .contiguous()
            )
            self.trail_mask = torch.arange(
                self.k_distance_sub11.shape[0]
            ).repeat_interleave(self.final_idx[0].shape[0]) * (self.final_idx.max() + 1)
            self.final_final_idx = (
                self.final_idx.repeat(1, self.k_distance_sub11.shape[0])
                + self.trail_mask
            )

            theta_approx_up = torch.mm(
                self.sum_cl_idx_1.view(1, -1),
                (
                    torch_sparse.spmm(
                        self.final_final_idx,
                        ij_centroids,
                        self.k_distance_sub11.shape[0] * self.total_K,
                        self.k_distance_sub11.shape[0] * self.total_K,
                        self.sum_cl_idx_2.view(-1, 1),
                    )
                ),
            ).sum()
            theta_approx_low = torch.mm(
                self.sum_cl_idx_2.view(1, -1),
                (
                    torch_sparse.spmm(
                        self.final_final_idx[[1, 0]],
                        ji_centroids,
                        self.k_distance_sub11.shape[0] * self.total_K,
                        self.k_distance_sub11.shape[0] * self.total_K,
                        self.sum_cl_idx_1.view(-1, 1),
                    )
                ),
            ).sum()

        # KEEPS the fractal structure as it is
        else:
            for i in range(100):
                if i == 0:
                    with torch.no_grad():
                        self.all_centroids = self.update_clusters_local()
                        previous_centers = self.all_centroids
                else:
                    with torch.no_grad():
                        self.all_centroids = self.update_clusters_local()
                    if i % 5 == 0:
                        if (
                            self.pdist_tol1(previous_centers, self.all_centroids).sum()
                            < 1e-3
                        ):
                            break
                    previous_centers = self.all_centroids.detach()
            self.all_centroids = self.update_clusters_local()
            self.general_matrix = torch.sparse_coo_tensor(
                torch.cat((self.k_i.unsqueeze(0), self.N_j.unsqueeze(0)), 0),
                torch.ones(self.N_j.shape[0]),
                torch.Size([self.total_K, self.input_size]),
            )

            self.centroids_layer1 = self.all_centroids[0 : int(self.init_layer_split)]
            self.first_centers = self.centroids_layer1.detach()

            k_distance_first_layer = torch.exp(
                -0.5 * torch.pdist(self.centroids_layer1) ** 2
            )

            total_centroids = self.all_centroids[int(self.init_layer_split) :]

            centroids_temp = self.centroids_layer1.reshape(
                -1, self.num_rel, self.true_latent_dim, 2
            ).permute(1, 0, 2, 3)
            centroids_temp_1 = centroids_temp[:, :, :, 0]

            centroids_temp_2 = centroids_temp[:, :, :, 1]

            l1_dist = torch.cdist(centroids_temp_1, centroids_temp_2) ** 2

            i_u, j_u = torch.triu_indices(
                self.centroids_layer1.shape[0], self.centroids_layer1.shape[0], 1
            )

            self.l1_dist_up = torch.exp(-0.5 * l1_dist[:, i_u, j_u])
            self.l1_dist_lo = torch.exp(-0.5 * l1_dist[:, j_u, i_u])
            centroids_temp_sub = total_centroids.reshape(
                -1, self.num_rel, self.true_latent_dim, 2
            ).permute(1, 0, 2, 3)
            centroids_temp_sub_1 = centroids_temp_sub[:, :, :, 0]
            centroids_temp_sub_2 = centroids_temp_sub[:, :, :, 1]
            self.k_distance_sub11 = torch.exp(
                -0.5
                * self.pdist(
                    centroids_temp_sub_1.view(
                        self.num_rel, -1, 2, centroids_temp_sub_1.shape[-1]
                    )[:, :, 0, :],
                    centroids_temp_sub_2.view(
                        self.num_rel, -1, 2, centroids_temp_sub_1.shape[-1]
                    )[:, :, 1, :],
                )
                ** 2
            )
            self.k_distance_sub12 = torch.exp(
                -0.5
                * self.pdist(
                    centroids_temp_sub_1.view(
                        self.num_rel, -1, 2, centroids_temp_sub_1.shape[-1]
                    )[:, :, 1, :],
                    centroids_temp_sub_2.view(
                        self.num_rel, -1, 2, centroids_temp_sub_1.shape[-1]
                    )[:, :, 0, :],
                )
                ** 2
            )

            ij_centroids = torch.cat((self.l1_dist_up, self.k_distance_sub11), 1).view(
                -1
            )
            ji_centroids = torch.cat((self.l1_dist_lo, self.k_distance_sub12), 1).view(
                -1
            )

            self.sum_cl_idx_1 = (
                torch.sparse.mm(
                    self.general_matrix,
                    torch.exp(torch.clamp(self.beta, max=self.clamp)),
                )
                .transpose(1, 0)
                .contiguous()
            )
            self.sum_cl_idx_2 = (
                torch.sparse.mm(
                    self.general_matrix,
                    torch.exp(torch.clamp(self.gamma, max=self.clamp)),
                )
                .transpose(1, 0)
                .contiguous()
            )
            self.trail_mask = torch.arange(
                self.k_distance_sub11.shape[0]
            ).repeat_interleave(self.final_idx[0].shape[0]) * (self.final_idx.max() + 1)
            self.final_final_idx = (
                self.final_idx.repeat(1, self.k_distance_sub11.shape[0])
                + self.trail_mask
            )

            theta_approx_up = torch.mm(
                self.sum_cl_idx_1.view(1, -1),
                (
                    torch_sparse.spmm(
                        self.final_final_idx,
                        ij_centroids,
                        self.k_distance_sub11.shape[0] * self.total_K,
                        self.k_distance_sub11.shape[0] * self.total_K,
                        self.sum_cl_idx_2.view(-1, 1),
                    )
                ),
            ).sum()
            theta_approx_low = torch.mm(
                self.sum_cl_idx_2.view(1, -1),
                (
                    torch_sparse.spmm(
                        self.final_final_idx[[1, 0]],
                        ji_centroids,
                        self.k_distance_sub11.shape[0] * self.total_K,
                        self.k_distance_sub11.shape[0] * self.total_K,
                        self.sum_cl_idx_1.view(-1, 1),
                    )
                ),
            ).sum()

        # calculate approximation
        theta_approx = theta_approx_up + theta_approx_low

        return theta_approx

    def update_clusters_local(self):
        z = torch.zeros(self.total_K, self.latent_dim, device=self.device)
        o = torch.zeros(self.total_K, device=self.device)

        idx = torch.ones(self.input_size, device=self.device).bool()
        z = z.index_add(0, self.k_i, self.latent_z[self.N_j])
        o = o.index_add(0, self.k_i, idx[self.N_j].float())

        centroids = torch.mul(z, (1 / (o + 1e-06)).unsqueeze(-1))

        return centroids

    def local_likelihood(self):
        """

        Parameters
        ----------
        k_mask : data points belonging to the specific centroid

        Returns
        -------
        Explicit calculation over the box of a specific centroid

        """

        block_pdist = (
            torch.cdist(
                self.latent_z_RW[self.analytical_i, :, :, 0],
                self.latent_z_RW[self.analytical_j, :, :, 1],
            )
            ** 2
            + 1e-08
        )

        ## Block kmeans analytically#########################################################################################################
        bias_analytical = (
            torch.clamp(
                self.gamma[self.analytical_j].permute(1, 0).unsqueeze(1), max=self.clamp
            )
            + torch.clamp(self.beta[self.analytical_i].permute(1, 0), max=self.clamp)
        ).permute(2, 1, 0)

        lambda_block = -0.5 * block_pdist + bias_analytical
        an_lik = torch.exp(lambda_block).sum()

        return an_lik

    # introduce the likelihood function containing the two extra biases delta_i and alpha_j
    def HMSKGE_likelihood_bias(self, epoch):
        """

        Parameters
        ----------
        cent_dist : real
            distnces of the updated centroid and the k-1 other centers.
        count_prod : TYPE
            DESCRIPTION.
        mask : Boolean
            DESCRIBES the slice of the mask for the specific kmeans centroid.

        Returns
        -------
        None.

        """
        self.epoch = epoch

        zv = torch.matmul(self.__z, self.__V).permute(1, 0, 2)
        zq = torch.matmul(self.__z, self.__Q).permute(1, 0, 2)
        self.latent_z = torch.concatenate(
            (torch.flatten(zv, 1, 2), torch.flatten(zq, 1, 2)), dim=1
        )
        self.latent_z_RW = torch.stack((zv, zq), dim=-1)
        thetas = self.approximation_blocks()

        analytical_blocks_likelihood = self.local_likelihood()

        z_pdist = (
            (
                self.latent_z_RW[self.sparse_i_idx, self.relations, :, 0]
                - self.latent_z_RW[self.sparse_j_idx, self.relations, :, 1]
                + 1e-06
            )
            ** 2
        ).sum(-1)

        ####################################################################################################################################

        # take the sampled matrix indices in order to index delta_i and alpha_j correctly and in agreement with the previous
        # remember the indexing of the z_pdist vector

        logit_u = (
            -0.5 * z_pdist
            + torch.clamp(self.beta[self.sparse_i_idx, self.relations], max=self.clamp)
            + torch.clamp(self.gamma[self.sparse_j_idx, self.relations], max=self.clamp)
        )

        log_likelihood_sparse = (
            torch.sum(logit_u) - thetas - analytical_blocks_likelihood
        )

        return log_likelihood_sparse
