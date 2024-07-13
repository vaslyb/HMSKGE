import torch
import math
import time
import os
import matplotlib.pyplot as plt


class Baselines(torch.nn.Module):
    def __init__(
        self,
        edges,
        dim=2,
        lr=0.1,
        epoch_num=100,
        batch_size=0,
        spe=1,
        likelihood="bernoulli",
        device=torch.device("cpu"),
        max_node=None,
        max_rel=None,
        init="random",
        random_effects=False,
        init_path=None,
        strategy="case_control",
        seed=44,
        weights=-1,
        scheduler= False
    ):
        super(Baselines, self).__init__()
        torch.cuda.manual_seed_all(seed)
        torch.manual_seed(seed)
        self.__seed = seed
        self.__strategy = strategy
        self.__random_effect = random_effects
        self.__edges = edges.to(device)
        self.__weights = (
            weights
            if len(torch.tensor(weights).shape) != 1
            else torch.ones((self.__edges.shape[1],), dtype=torch.float, device=device)
        )
        self.__nodes_num = max_node
        self.__relations_num = max_rel
        self.__dim = dim
        self.__sampling_weights = torch.ones(
            self.__nodes_num, dtype=torch.float, device=device
        )
        self.__device = device
        self.__likelihood_type = likelihood
        if self.__likelihood_type == "bernoulli" or self.__likelihood_type == "poisson":
            self.__e = self.__initialize_embeddings(init)
            self.__R = torch.nn.Parameter(
                2
                * torch.rand(
                    dtype=torch.float64,
                    size=(self.__dim, self.__relations_num, self.__dim),
                    device=self.__device,
                )
                - 1,
                requires_grad=True,
            )
        else:
            self.__z = self.__initialize_embeddings(init)
            self.__V = torch.nn.Parameter(
                2
                * torch.rand(
                    dtype=torch.float64,
                    size=(self.__relations_num, self.__dim, self.__dim),
                    device=self.__device,
                )
                - 1,
                requires_grad=True,
            )
            self.__Q = torch.nn.Parameter(
                2
                * torch.rand(
                    dtype=torch.float64,
                    size=(self.__relations_num, self.__dim, self.__dim),
                    device=self.__device,
                )
                - 1,
                requires_grad=True,
            )
        self.__beta = (
            None
            if self.__random_effect is False
            else torch.nn.Parameter(
                2
                * torch.rand(
                    dtype=torch.float64,
                    size=(self.__nodes_num, self.__relations_num),
                    device=self.__device,
                )
                - 1,
                requires_grad=True,
            )
        )
        self.__gamma = (
            None
            if self.__random_effect is False
            else torch.nn.Parameter(
                2
                * torch.rand(
                    dtype=torch.float64,
                    size=(self.__nodes_num, self.__relations_num),
                    device=self.__device,
                )
                - 1,
                requires_grad=True,
            )
        )
        self.__epoch_num = epoch_num
        self.__steps_per_epoch = spe
        self.__batch_size = batch_size if batch_size else self.__nodes_num
        self.__learning_rate = lr
        self.__optimizer = torch.optim.Adam(self.parameters(), lr=self.__learning_rate)
        self.scheduler_flag = scheduler
        if self.scheduler_flag:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(T_max=100, optimizer = self.__optimizer, eta_min=0.0001)
        self.__loss = []

    def __initialize_embeddings(self, init):
        # Initialization of the embeddings
        if init == "random":
            U_norm = (
                2
                * torch.rand(
                    dtype=torch.float64,
                    size=(self.__nodes_num, self.__dim),
                    device=self.__device,
                )
                - 1
            )
        else:
            # Sum over the relations, cannot run with GPUs
            E = torch.sparse_coo_tensor(
                self.__edges,
                self.__weights,
                [self.__nodes_num, self.__relations_num, self.__nodes_num],
                dtype=torch.float64,
            )
            E_weigthed = torch.sparse.sum(E, dim=1).to_dense()

            # Add larger eigenvecros as initialization
            if init == "eigenvectors":
                eig_values, eig_vects = torch.linalg.eig(E_weigthed)
                eig_values_real = eig_values.real
                _, indices = torch.topk(eig_values_real, self.__dim + 1, largest=True)
                U_norm = torch.index_select(eig_vects.real, dim=1, index=indices[1:])

            # Spectral clustering algorithm for directed graphs ((D^-(1/2) L D^-(1/2)) + (D^-(1/2) L^T D^-(1/2)))\2
            elif init == "chung_normalized":
                # Sum along rows to get the diagonal elements
                diags = torch.sum(E_weigthed, dim=1)
                # Create a diagonal matrix D
                D = torch.diag(diags)
                # Compute Laplacian matrix L
                L = D - E_weigthed
                # Avoid division by zero and handle infinity
                diags_inv = 1.0 / diags
                diags_inv[torch.isinf(diags_inv)] = 0
                # Create a diagonal matrix DH
                DH = torch.diag(diags_inv)
                tem = ((DH @ (L @ DH)) + (DH @ (L.t() @ DH))) / 2
                eig_values, eig_vects = torch.linalg.eig(tem)
                eig_values_real = eig_values.real
                _, indices = torch.topk(eig_values_real, self.__dim + 1, largest=False)
                U_norm = torch.index_select(eig_vects.real, dim=1, index=indices[1:])
            else:
                # Symmetrize the matrix
                E_weigthed = (E_weigthed + E_weigthed.T) / 2
                diags = torch.sum(E_weigthed, dim=1)
                D = torch.diag(diags)
                # Compute Laplacian matrix L
                L = D - E_weigthed
                # Avoid division by zero and handle infinity
                diags_inv = 1.0 / diags
                diags_inv[torch.isinf(diags_inv)] = 0
                # Create a diagonal matrix DH
                DH = torch.diag(diags_inv)

                # Spectral clustering for symmetric normalized laplacian
                if init == "normalized":
                    # D^-(1/2) L D^-(1/2)
                    tem = DH @ (L @ DH)
                    eig_values, eig_vects = torch.linalg.eig(tem)
                    eig_values_real = eig_values.real
                    _, indices = torch.topk(
                        eig_values_real, self.__dim + 1, largest=False
                    )
                    U_norm = torch.index_select(
                        eig_vects.real, dim=1, index=indices[1:]
                    )

                # Spectral clustering for symmetric left normalized laplacian
                elif init == "left_normalized":
                    # D^-1 L
                    tem = DH @ L
                    eig_values, eig_vects = torch.linalg.eig(tem)
                    eig_values_real = eig_values.real
                    _, indices = torch.topk(
                        eig_values_real, self.__dim + 1, largest=False
                    )
                    U_norm = torch.index_select(
                        eig_vects.real, dim=1, index=indices[1:]
                    )
                else:
                    print(init, "is not a valid initialization method.")
        e = torch.nn.Parameter(U_norm, requires_grad=True)
        return e

    # Bernoulli implementation
    def get_neg_likelihood_bernoulli(self, edges, weights, nodes=None):
        if self.__strategy == "batching":
            # Parameters e and R
            r = self.__R
            e = (
                self.__e
                if nodes is None
                else torch.index_select(self.__e, index=nodes, dim=0)
            )

            # eRe^T
            eta = torch.matmul(torch.matmul(r, e.t()).permute(2, 1, 0), e.t()).permute(
                2, 1, 0
            )

            # Random effects
            if self.__random_effect:
                beta = (
                    self.__beta
                    if nodes is None
                    else torch.index_select(self.__beta, index=nodes, dim=0)
                )
                gamma = (
                    self.__gamma
                    if nodes is None
                    else torch.index_select(self.__gamma, index=nodes, dim=0)
                )
                beta_gamma = (
                    torch.clamp(beta.unsqueeze(1), max=1)
                    + torch.clamp(gamma.unsqueeze(0), max=1)
                ).permute(0, 2, 1)
                eta = eta + beta_gamma

            # log(1+exp(eRe^T))) with constraint 20
            log_eta = torch.nn.Softplus()(eta)

            # A * eRe^T
            a = torch.sparse_coo_tensor(
                edges,
                weights,
                [self.__batch_size, self.__relations_num, self.__batch_size],
            ).to_dense()
            first_term = (a * eta).sum()

            # log(1+exp(eRe^T)))
            second_term = log_eta.sum()

            # Loss = - (A*h - log(1 + exp(h)))
            loss = (-first_term + second_term) / (
                (self.__batch_size**2) * self.__relations_num
            )

        else:
            # Calculate the first term for links
            e = torch.index_select(self.__e, 0, edges[0])
            e_t = torch.index_select(self.__e, 0, edges[2])
            r = torch.index_select(self.__R, 1, edges[1])

            if self.__random_effect:
                beta = torch.clamp(self.__beta[edges[0], edges[1]], max=1)
                gamma = torch.clamp(self.__gamma[edges[2], edges[1]], max=1)
                eta = (
                    torch.matmul(
                        torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                        e_t.unsqueeze(2),
                    ).squeeze()
                    + gamma
                    + beta
                )
            else:
                eta = torch.matmul(
                    torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)), e_t.unsqueeze(2)
                ).squeeze()
            # log(1+exp(eRe^T))) with constraint 20
            log_eta = torch.nn.Softplus()(eta)
            first_term = eta.sum() - log_eta.sum()
            # Calculate the second term for non-links
            samples = self.__sampling()
            e = torch.index_select(self.__e, 0, samples[0])
            e_t = torch.index_select(self.__e, 0, samples[2])
            r = torch.index_select(self.__R, 1, samples[1])
            if self.__random_effect:
                beta = torch.clamp(self.__beta[samples[0], samples[1]], max=1)
                gamma = torch.clamp(self.__gamma[samples[2], samples[1]], max=1)
                if (
                    self.__strategy == "case_control"
                    or self.__strategy == "batched_case_control"
                ):
                    eta = (
                        torch.nn.Softplus()(
                            torch.matmul(
                                torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                                e_t.unsqueeze(2),
                            ).squeeze()
                            + gamma
                            + beta
                        )
                        * self.__weights_per_sample
                    )
                    second_term = eta.sum()
                else:
                    second_term = (
                        torch.nn.Softplus()(
                            torch.matmul(
                                torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                                e_t.unsqueeze(2),
                            ).squeeze()
                            + gamma
                            + beta
                        )
                    ).sum()

            else:
                if (
                    self.__strategy == "case_control"
                    or self.__strategy == "batched_case_control"
                ):
                    eta = (
                        torch.nn.Softplus()(
                            torch.matmul(
                                torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                                e_t.unsqueeze(2),
                            ).squeeze()
                        )
                        * self.__weights_per_sample
                    )
                    second_term = eta.sum()
                else:
                    second_term = torch.nn.Softplus()(
                        torch.matmul(
                            torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                            e_t.unsqueeze(2),
                        ).squeeze()
                    ).sum()
            if self.__strategy == "batched_case_control":
                loss = (-first_term + second_term) / (
                    (self.__batch_size**2) * self.__relations_num
                )
            else:
                loss = (-first_term + second_term) / (
                    (self.__nodes_num**2) * self.__relations_num
                )

        return loss

    # Poisson Implementation
    def get_neg_likelihood_poisson(self, edges, weights, nodes=None):
        if self.__strategy == "batching":
            # Parameters e and R
            r = self.__R
            e = (
                self.__e
                if nodes is None
                else torch.index_select(self.__e, index=nodes, dim=0)
            )

            # eRe^T
            a = torch.sparse_coo_tensor(
                edges,
                weights,
                [self.__batch_size, self.__relations_num, self.__batch_size],
            ).to_dense()
            eta = torch.matmul(torch.matmul(r, e.t()).permute(2, 1, 0), e.t()).permute(
                2, 1, 0
            )

            # Random effects
            if self.__random_effect:
                beta = (
                    self.__beta
                    if nodes is None
                    else torch.index_select(self.__beta, index=nodes, dim=0)
                )
                gamma = (
                    self.__gamma
                    if nodes is None
                    else torch.index_select(self.__gamma, index=nodes, dim=0)
                )
                beta_gamma = (
                    torch.clamp(beta.unsqueeze(1), max=1)
                    + torch.clamp(gamma.unsqueeze(0), max=1)
                ).permute(0, 2, 1)
                eta = eta + beta_gamma

            # A * eRe^T
            first_term = (a * eta).sum()

            # exp(eRe^T)
            second_term = torch.exp(eta).sum()

            loss = (-first_term + second_term) / (
                (self.__batch_size**2) * self.__relations_num
            )

        else:
            # Calculate the first term for links
            e = torch.index_select(self.__e, 0, edges[0])
            e_t = torch.index_select(self.__e, 0, edges[2])
            r = torch.index_select(self.__R, 1, edges[1])
            if self.__random_effect:
                beta = torch.clamp(self.__beta[edges[0], edges[1]], max=1)
                gamma = torch.clamp(self.__gamma[edges[2], edges[1]], max=1)
                eta = (
                    torch.matmul(
                        torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                        e_t.unsqueeze(2),
                    ).squeeze()
                    + gamma
                    + beta
                )
            else:
                eta = torch.matmul(
                    torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)), e_t.unsqueeze(2)
                ).squeeze()

            # exp(eRe^T)
            exp_eta = torch.exp(eta)

            first_term = eta.sum() - exp_eta.sum()

            # Calculate the second term for non-links
            samples = self.__sampling()  # randomly sample
            e = torch.index_select(self.__e, 0, samples[0])
            e_t = torch.index_select(self.__e, 0, samples[2])
            r = torch.index_select(self.__R, 1, samples[1])
            if self.__random_effect:
                beta = torch.clamp(self.__beta[samples[0], samples[1]], max=1)
                gamma = torch.clamp(self.__gamma[samples[2], samples[1]], max=1)
                second_term = (
                    torch.exp(
                        torch.matmul(
                            torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                            e_t.unsqueeze(2),
                        ).squeeze()
                        + gamma
                        + beta
                    )
                    * self.__weights_per_sample
                ).sum()

                if self.__strategy == "case_control":
                    second_term = (
                        torch.exp(
                            torch.matmul(
                                torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                                e_t.unsqueeze(2),
                            ).squeeze()
                            + gamma
                            + beta
                        )
                        * self.__weights_per_sample
                    ).sum()
                else:
                    second_term = torch.exp(
                        torch.matmul(
                            torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                            e_t.unsqueeze(2),
                        ).squeeze()
                    ).sum()
            else:
                second_term = (
                    torch.exp(
                        torch.matmul(
                            torch.matmul(e.unsqueeze(1), r.permute(1, 0, 2)),
                            e_t.unsqueeze(2),
                        ).squeeze()
                    )
                    * self.__weights_per_sample
                ).sum()

            # Loss = - A*eRe^T + exp(eRe^T)
            if self.__strategy == "batched_case_control":
                loss = (-first_term + second_term) / (
                    (self.__batch_size**2) * self.__relations_num
                )
            else:
                loss = (-first_term + second_term) / (
                    (self.__nodes_num**2) * self.__relations_num
                )

        return loss

    # Implementation of latent distance model with poisson assumption
    def get_neg_likelihood_ldm(self, edges, weights, nodes=None):
        if self.__strategy == "batching":
            z = (
                self.__z
                if nodes is None
                else torch.index_select(self.__z, index=nodes, dim=0)
            )
            zv = torch.matmul(z, self.__V)
            zq = torch.matmul(z, self.__Q)
            eta = (
                -(1 / 2)
                * (
                    torch.square(
                        torch.norm(zv[:, :, None, :] - zq[:, None, :, :], p=2, dim=3)
                    )
                )
            ).permute(1, 0, 2)

            if self.__random_effect:
                beta = (
                    self.__beta
                    if nodes is None
                    else torch.index_select(self.__beta, index=nodes, dim=0)
                )
                gamma = (
                    self.__gamma
                    if nodes is None
                    else torch.index_select(self.__gamma, index=nodes, dim=0)
                )
                beta_gamma = (
                    torch.clamp(beta.unsqueeze(1), max=1)
                    + torch.clamp(gamma.unsqueeze(0), max=1)
                ).permute(0, 2, 1)
                eta = eta + beta_gamma
            # A * eRe^T
            a = torch.sparse_coo_tensor(
                edges,
                weights,
                [self.__batch_size, self.__relations_num, self.__batch_size],
            ).to_dense()
            first_term = (a * eta).sum()

            # exp(eRe^T)
            second_term = torch.exp(eta).sum()

            loss = (-first_term + second_term) / (
                (self.__batch_size**2) * self.__relations_num
            )

        else:
            # Calculate the full term for links
            z = torch.index_select(self.__z, 0, edges[0])
            z_t = torch.index_select(self.__z, 0, edges[2])
            q = torch.index_select(self.__Q, 0, edges[1])
            v = torch.index_select(self.__V, 0, edges[1])
            if self.__random_effect:
                beta = torch.clamp(self.__beta[edges[0], edges[1]], max=1)
                gamma = torch.clamp(self.__gamma[edges[2], edges[1]], max=1)
                eta = (
                    -(1 / 2)
                    * (
                        torch.square(
                            torch.norm(
                                torch.matmul(z.unsqueeze(1), v).squeeze(1)
                                - torch.matmul(z_t.unsqueeze(1), q).squeeze(1),
                                p=2,
                                dim=1,
                            )
                        )
                    )
                    + gamma
                    + beta
                )
            else:
                eta = -(1 / 2) * (
                    torch.square(
                        torch.norm(
                            torch.matmul(z.unsqueeze(1), v).squeeze(1)
                            - torch.matmul(z_t.unsqueeze(1), q).squeeze(1),
                            p=2,
                            dim=1,
                        )
                    )
                )
            exp_eta = torch.exp(eta)
            first_term = eta.sum() - exp_eta.sum()

            # Calculate the second term for non-links
            samples = self.__sampling()
            z = torch.index_select(self.__z, 0, samples[0])
            z_t = torch.index_select(self.__z, 0, samples[2])
            q = torch.index_select(self.__Q, 0, samples[1])
            v = torch.index_select(self.__V, 0, samples[1])
            if self.__random_effect:
                beta = torch.clamp(self.__beta[samples[0], samples[1]], max=1)
                gamma = torch.clamp(self.__gamma[samples[2], samples[1]], max=1)
                eta = (
                    -(1 / 2)
                    * (
                        torch.square(
                            torch.norm(
                                torch.matmul(z.unsqueeze(1), v).squeeze(1)
                                - torch.matmul(z_t.unsqueeze(1), q).squeeze(1),
                                p=2,
                                dim=1,
                            )
                        )
                    )
                    + gamma
                    + beta
                )
            else:
                eta = -(1 / 2) * (
                    torch.square(
                        torch.norm(
                            torch.matmul(z.unsqueeze(1), v).squeeze(1)
                            - torch.matmul(z_t.unsqueeze(1), q).squeeze(1),
                            p=2,
                            dim=1,
                        )
                    )
                )

            if (
                self.__strategy == "case_control"
                or self.__strategy == "batched_case_control"
            ):
                second_term = (torch.exp(eta) * self.__weights_per_sample).sum()
            else:
                second_term = torch.exp(eta).sum()
            # Visualisation
            # plt.figure()
            # plt.scatter(self.__z.detach().numpy()[:, 0], self.__z.detach().numpy()[:, 1], c=f'C2', s=10)
            # plt.show()
            if self.__strategy == "batched_case_control":
                loss = (-first_term + second_term) / (
                    (self.__batch_size**2) * self.__relations_num
                )
            else:
                loss = (-first_term + second_term) / (
                    (self.__nodes_num**2) * self.__relations_num
                )

        return loss

    def learn(self):
        loss = list()

        if (
            self.__strategy == "case_control"
            or self.__strategy == "batched_case_control"
        ):
            (
                self.__weights_per_sample,
                self.__nodeid_per_sample,
                self.__edgeid_per_sample,
            ) = self.__count_weigths()

        for epoch in range(self.__epoch_num):
            epoch_loss = float(self.__train_one_epoch(current_epoch=epoch))
            loss.append(epoch_loss)

            if not math.isfinite(epoch_loss):
                loss, self.__loss = -1, -1
                break

        return loss, self.__loss

    def __train_one_epoch(self, current_epoch):
        init_time = time.time()
        self.__loss.append([])
        if self.__strategy == "batching" or self.__strategy == "batched_case_control":
            total_batch_loss = 0
            for _ in range(self.__steps_per_epoch):
                batch_loss = self.__train_one_batch()
                self.__loss[-1].append(batch_loss.item())

                total_batch_loss += batch_loss.item()

                # Set the gradients to 0
                self.__optimizer.zero_grad()

                # Backward pass
                batch_loss.backward()

                # Perform a step
                self.__optimizer.step()
                if(self.scheduler_flag):
                    self.scheduler.step()

            # Get the average epoch loss
            epoch_loss = total_batch_loss / float(self.__steps_per_epoch)

        else:
            self.__loss.append([])
            epoch_loss = self.__train_case_control()

            # Set the gradients to 0
            self.__optimizer.zero_grad()

            # Backward pass
            epoch_loss.backward(retain_graph=True)

            # Perform a step
            self.__optimizer.step()
            if(self.scheduler_flag):
                self.scheduler.step()   

        if not math.isfinite(epoch_loss):
            print(f"Epoch loss is {epoch_loss}, stopping training")

        if current_epoch % 10 == 0 or current_epoch == self.__epoch_num - 1:
            print(
                f"| Epoch = {current_epoch} | Loss/train: {epoch_loss} | Epoch Elapsed time: {time.time() - init_time}"
            )

        return epoch_loss

    def forward(self, edges, weights, nodes=None):
        # Compute the negative log-likelihood
        if self.__likelihood_type == "bernoulli":
            nll = self.get_neg_likelihood_bernoulli(
                edges=edges, weights=weights, nodes=nodes
            )
        elif self.__likelihood_type == "poisson":
            nll = self.get_neg_likelihood_poisson(
                edges=edges, weights=weights, nodes=nodes
            )
        elif self.__likelihood_type == "ldm":
            nll = self.get_neg_likelihood_ldm(edges=edges, weights=weights, nodes=nodes)
        return nll

    def get_params(self):
        if self.__likelihood_type != "ldm":
            if self.__random_effect:
                return self.__e, self.__R, None, None, self.__beta, self.__gamma
            else:
                return self.__e, self.__R, None, None, None, None
        else:
            if self.__random_effect:
                return self.__z, None, self.__V, self.__Q, self.__beta, self.__gamma
            else:
                return self.__z, None, self.__V, self.__Q, None, None

    def save(self, path):
        print("- Model file is saving.")
        print(f"\t+ Target path: {path}")

        kwargs = {
            "edges": self.__edges,
            "dim": self.__dim,
            "lr": self.__learning_rate,
            "epoch_num": self.__epoch_num,
            "batch_size": self.__batch_size,
            "spe": self.__steps_per_epoch,
            "device": self.__device,
            "dataset": path,
            "likelihood": self.__likelihood_type,
            "effect": self.__random_effect,
        }

        torch.save([kwargs, self.state_dict()], path + "/model.pt")
        print("\t+ Completed.")

    def plot(self, loss_values, plot_path):
        epochs = list(range(1, len(loss_values) + 1))

        plt.plot(epochs, loss_values)
        plt.title("Loss Over Epochs")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")

        # Create a new directory if it doesn't exist
        new_directory = plot_path.split("loss.png")[0]
        if not os.path.exists(new_directory):
            os.makedirs(new_directory)

        # Save the figure as a PNG file
        plt.savefig(new_directory + "loss.png")
        plt.show()

    # Batch training
    def __train_one_batch(self):
        # Sample nodes
        sampled_nodes = torch.multinomial(
            self.__sampling_weights, self.__batch_size, replacement=False
        )
        sampled_nodes, _ = torch.sort(sampled_nodes, dim=0)

        # Get the batch adjacency matrix
        M = torch.sparse_coo_tensor(
            self.__edges,
            self.__weights,
            size=[self.__nodes_num, self.__relations_num, self.__nodes_num],
        )
        batch_M = torch.index_select(M, 0, sampled_nodes)
        batch_M = torch.index_select(batch_M, 2, sampled_nodes)
        row_indices, relation_indices, col_indices = batch_M.coalesce().indices()
        batch_weights = batch_M.coalesce().values()
        batch_edges = torch.stack([row_indices, relation_indices, col_indices], dim=0)

        # Forward pass
        average_batch_loss = self.forward(
            edges=batch_edges, weights=batch_weights, nodes=sampled_nodes
        )

        return average_batch_loss

    # Case Control
    def __train_case_control(self):
        loss = self.forward(edges=self.__edges, weights=self.__weights)

        return loss

    # Calculate the weight, node and edge  of each sample for case control
    def __count_weigths(self, rank=5):
        edgeid_per_sample = list()
        nodeid_per_sample = list()
        weights_per_sample = list()
        triplets_by_relation = dict()

        for subject, relation, obj in self.__edges.T:
            relation = int(relation)
            triplets_by_relation.setdefault(relation, []).append((subject, obj))

        for i in range(self.__relations_num):
            triplets_by_relation.setdefault(i, [(-1, -1)])

        for key, value in triplets_by_relation.items():
            if value[0][0] != -1:
                degrees = torch.bincount(torch.tensor(value).flatten())
                for count, degree in enumerate(degrees):
                    if degree == 0:
                        sample_size = 5
                    else:
                        sample_size = int(degree * rank)

                    sample_size = min(self.__nodes_num, sample_size)

                    weights_per_sample.extend(
                        [(self.__nodes_num - degree) / sample_size] * sample_size
                    )
                    nodeid_per_sample.extend([count] * sample_size)
                    edgeid_per_sample.extend([key] * sample_size)
            else:
                weights_per_sample.extend(
                    [(self.__nodes_num) / 5] * (5 * self.__nodes_num)
                )
                nodeid_per_sample.extend([count] * (5 * self.__nodes_num))
                edgeid_per_sample.extend([key] * (5 * self.__nodes_num))

        weights_per_sample = torch.tensor(weights_per_sample, dtype=torch.float32)
        nodeid_per_sample = torch.tensor(nodeid_per_sample, dtype=torch.int64)
        edgeid_per_sample = torch.tensor(edgeid_per_sample, dtype=torch.int64)

        return weights_per_sample, nodeid_per_sample, edgeid_per_sample

    def __sampling(self):
        if (
            self.__strategy == "case_control"
            or self.__strategy == "batched_case_control"
        ):
            sample_size = len(self.__weights_per_sample)
            sampled_nodes = torch.randint(
                self.__nodes_num,
                (sample_size,),
                device=self.__device,
                dtype=torch.int64,
            )
            sampled_edges = torch.stack(
                (self.__nodeid_per_sample, self.__edgeid_per_sample, sampled_nodes)
            )
        elif self.__strategy == "uniform":  # TransE paper
            sample_size = self.__edges.size(1)
            mask = torch.randint(
                2, (sample_size,), device=self.__device, dtype=torch.int64
            )
            object_rand = torch.randint(
                self.__nodes_num,
                (sample_size,),
                device=self.__device,
                dtype=torch.int64,
            )
            new_object = object_rand * mask + self.__edges[2] * (1 - mask)
            subject_rand = torch.randint(
                self.__nodes_num,
                (sample_size,),
                device=self.__device,
                dtype=torch.int64,
            )
            new_subject = subject_rand * (1 - mask) + self.__edges[0] * mask
            sampled_edges = torch.stack((new_subject, self.__edges[1], new_object))
        elif self.__strategy == "bernoulli":  # wang2014
            sample_size = self.__edges.size(1)
            relations = torch.unique(self.__edges[1]).tolist()
            props = list()
            edges = self.__edges
            first_two_rows = list()
            last_two_rows = list()
            for idx in range(edges[1].shape[0]):
                first_two_rows.append((edges[0][idx], edges[1][idx]))
                last_two_rows.append((edges[1][idx], edges[2][idx]))
            first_two_rows = torch.tensor(first_two_rows)
            last_two_rows = torch.tensor(last_two_rows)
            unique_pairs_first_two, counts_first_two = torch.unique(
                first_two_rows, dim=0, return_counts=True
            )
            unique_values_last_two, counts_last_two = torch.unique(
                last_two_rows, dim=0, return_counts=True
            )
            for i in relations:
                indexes_tph = torch.tensor(
                    [
                        index
                        for index, (first_value, second_value) in enumerate(
                            unique_pairs_first_two
                        )
                        if second_value == i
                    ]
                )
                tph = torch.mean(counts_first_two[indexes_tph].float())
                indexes_hpt = torch.tensor(
                    [
                        index
                        for index, (first_value, second_value) in enumerate(
                            unique_values_last_two
                        )
                        if second_value == i
                    ]
                )
                hpt = torch.mean(counts_last_two[indexes_hpt].float())
                props.append(hpt / (hpt + tph))
            props = torch.tensor(props)
            mask = torch.bernoulli(props[edges[1]])
            object_rand = torch.randint(
                self.__nodes_num,
                (sample_size,),
                device=self.__device,
                dtype=torch.int64,
            )
            new_object = object_rand * mask + edges[2] * (1 - mask)
            subject_rand = torch.randint(
                self.__nodes_num,
                (sample_size,),
                device=self.__device,
                dtype=torch.int64,
            )
            new_subject = subject_rand * (1 - mask) + self.__edges[0] * mask
            sampled_edges = torch.stack(
                (
                    new_subject.to(torch.int64),
                    self.__edges[1],
                    new_object.to(torch.int64),
                )
            )

        return sampled_edges
