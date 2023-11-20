import torch
import math
import time
import sys
import os
import plotly.graph_objects as go
import numpy as np
import scipy as sp

class RESCAL_SMKGE(torch.nn.Module):
    def __init__(self,  edges, dim=2, lr=0.1, epoch_num=100, batch_size = 0, spe=1, likelihood = "bernoulli",
                 device=torch.device("cpu"), max_node=None, max_rel=None, init="random",random_effects=False,
                 init_path = None, strategy = "batching"):
        
        super(RESCAL_SMKGE, self).__init__()
        self.__strategy = strategy
        self.__random_effect = random_effects
        self.__edges = edges.to(device)
        self.__weights = torch.ones((self.__edges.shape[1],), dtype=torch.float, device=device) 
        self.__nodes_num = max_node
        self.__relations_num = max_rel
        self.__dim = dim
        self.__sampling_weights = torch.ones(self.__nodes_num, dtype=torch.float, device=device) 
        self.__device = device
        self.__likelihood_type = likelihood
        if(self.__likelihood_type=="bernoulli" or self.__likelihood_type=="poisson"):
            self.__e = self.__initialize_embeddings(init, init_path)
            self.__R = torch.nn.Parameter(
                2 * torch.rand(dtype=torch.float,size=(self.__dim, self.__relations_num, self.__dim), device=self.__device) - 1, requires_grad=True
            )
        else:
            self.__z = self.__initialize_embeddings(init, init_path)
            self.__V = torch.nn.Parameter(
                2 * torch.rand(size=(self.__dim, self.__dim, self.__relations_num), device=self.__device) - 1, requires_grad=True
            )
            self.__Q = torch.nn.Parameter(
                2 * torch.rand(size=(self.__dim, self.__dim, self.__relations_num), device=self.__device) - 1, requires_grad=True
            )
        self.__beta = None if self.__random_effect is False else torch.nn.Parameter(
                2 * torch.rand(size=(self.__nodes_num, self.__relations_num), device=self.__device) - 1, requires_grad=True
            )
        self.__gamma = None if self.__random_effect is False else torch.nn.Parameter(
                2 * torch.rand(size=(self.__nodes_num,self.__relations_num), device=self.__device) - 1, requires_grad=True
            )
        self.__epoch_num = epoch_num
        self.__steps_per_epoch = spe
        self.__batch_size = batch_size if batch_size else self.__nodes_num
        self.__learning_rate = lr
        self.__optimizer = torch.optim.Adam(self.parameters(), lr=self.__learning_rate)
        self.__loss = []

    def __initialize_embeddings(self, init, init_path):

        # Initialization of the embeddings 
        if(init=="random"):
            e = torch.nn.Parameter(
                2 * torch.rand(size=(self.__nodes_num, self.__dim), device=self.__device) - 1, requires_grad=True
            )   
        elif(self.__device == torch.device("cuda:0")):
            e = torch.load(init_path+"/initialization.pt",map_location=self.__device)
            e = torch.nn.Parameter(self.__e, requires_grad=True)
        else:
            # Sum over the relations, cannot run with GPUs
            E = torch.sparse_coo_tensor(self.__edges, self.__weights, [self.__nodes_num, self.__relations_num,self.__nodes_num])
            E_weigthed = torch.sparse.sum(E, dim=1)
            E_weigthed = sp.sparse.coo_matrix((E_weigthed.values(), (E_weigthed.indices()[0], E_weigthed.indices()[1])), shape=E_weigthed.shape)

            if(init=="eigenvectors"):
                # X/|X|, X eigenvectors of E
                _, eig_vect = sp.sparse.linalg.eigs(E_weigthed, self.__dim, which='LM') # LM stands for largest magnitude
                X = eig_vect.real
                rows_norm = np.linalg.norm(X, axis=1, ord=2) 
                U_norm = torch.tensor((X.T / rows_norm).T)            
            else:
                #  L for the laplacian, D for diagonal matrix
                n, m = E_weigthed.shape
                diags = E_weigthed.sum(axis=1).flatten()
                D = sp.sparse.spdiags(diags, [0], m, n, format="csr")
                L = D - E_weigthed
                with sp.errstate(divide="ignore"):
                    diags_inv = 1.0 /diags
                diags_inv[np.isinf(diags_inv)] = 0
                DH = sp.sparse.spdiags(diags_inv, [0], m, n, format="csr")
                
                # Spectral clustering algorithms for directed graphs
                if(init=="chung_normalized"): 
                    # ((D^-(1/2) L D^-(1/2)) + (D^-(1/2) L^T D^-(1/2)))\2
                    tem=((DH @ (L @ DH)) + (DH @ (np.transpose(L) @ DH)))/2
                    _, eig_vect = sp.sparse.linalg.eigsh(tem,self.__dim, which='SA') # h for the symmetry, SA stands for Smallest (algebraic) eigenvalues
                    X = eig_vect.real
                    rows_norm = np.linalg.norm(X, axis=1, ord=2)
                    U_norm =torch.tensor((X.T / rows_norm).T, dtype=torch.float)    
                
                # Spectral clustering for symmetric normalized laplacian
                if(init=="normalized"):
                    # D^-(1/2) L D^-(1/2)
                    E_weigthed = (E_weigthed + E_weigthed.T)/2 #symmetrize the matrix
                    diags = E_weigthed.sum(axis=1).flatten()
                    D = sp.sparse.spdiags(diags, [0], m, n, format="csr")
                    tem=DH @ (L @ DH)
                    _, eig_vect = sp.sparse.linalg.eigsh(tem, self.__dim, which='SA') # h for the symmetry,SA for Smallest (algebraic) eigenvalues
                    X = eig_vect.real
                    rows_norm = np.linalg.norm(X, axis=1, ord=2)
                    U_norm =torch.tensor((X.T / rows_norm).T, dtype=torch.float)
                
                # Spectral clustering for left normalized laplacian
                elif(init=="left_normalized"): 
                    # D^-1 L 
                    E_weigthed = (E_weigthed + E_weigthed.T)/2
                    diags = E_weigthed.sum(axis=1).flatten()
                    D = sp.sparse.spdiags(diags, [0], m, n, format="csr")
                    n, m = E_weigthed.shape
                    diags = E_weigthed.sum(axis=1).flatten()
                    D = sp.sparse.spdiags(diags, [0], m, n, format="csr")
                    L = D - E_weigthed
                    with sp.errstate(divide="ignore"):
                        diags_inv = 1.0 /diags
                    diags_inv[np.isinf(diags_inv)] = 0
                    DH = sp.sparse.spdiags(diags_inv, [0], m, n, format="csr")
                    tem = DH @ L
                    _, eig_vect = sp.sparse.linalg.eigs(tem,self.__dim,which='SR') # SR for smallest real part
                    U_norm = torch.tensor(eig_vect.real,dtype=torch.float)
            e = torch.nn.Parameter(U_norm, requires_grad=True)
        return e
        
    # Bernoulli implementation
    def get_neg_likelihood_bernoulli(self, edges, weights, nodes=None):          

        if(self.__strategy=="batching"):
            # Parameters e and R
            r = self.__R 
            e = self.__e if nodes is None else torch.index_select(self.__e, index=nodes, dim=0)   
            
            # eRe^T
            eta = torch.matmul(torch.matmul(e.unsqueeze(1).unsqueeze(1),r.reshape(self.__relations_num,self.__dim,self.__dim)),e.t().unsqueeze(0)).squeeze()
            
            # Random effects
            if(self.__random_effect):
                beta = self.__beta if nodes is None else torch.index_select(self.__beta, index=nodes, dim=0)
                gamma = self.__gamma if nodes is None else torch.index_select(self.__gamma, index=nodes, dim=0)
                beta = beta.view(beta.shape[0], beta.shape[1], 1)
                gamma = gamma.view(1,gamma.shape[1],gamma.shape[0])
                eta = eta + beta + gamma
                
            # log(1+exp(eRe^T))) with constraint 20
            log_eta = torch.nn.Softplus()(eta)             

            # A * eRe^T
            a = torch.sparse_coo_tensor(edges, weights, [self.__batch_size,self.__relations_num,self.__batch_size]).to_dense()
            first_term = (a*eta).sum() 
            
            # log(1+exp(eRe^T)))
            second_term = log_eta.sum()
            
            # Loss = - (A*h - log(1 + exp(h)))
            loss = (-first_term + second_term) / ((self.__batch_size**2)*self.__relations_num)
            
        elif(self.__strategy=="case_control"):
            
            # Calculate the first term for links
            e = torch.index_select(self.__e, 0, edges[0])
            e_t = torch.index_select(self.__e, 0, edges[2])
            r = torch.index_select(self.__R, 1, edges[1])

            if(self.__random_effect):
                beta1 = torch.index_select(self.__beta, 0, edges[0])
                beta1 = beta1.gather(1, edges[1].type(torch.int64).view(len(edges[0]), 1)).squeeze()
                gamma1 = torch.index_select(self.__gamma, 0, edges[0])
                gamma1 = gamma1.gather(1, edges[1].type(torch.int64).view(len(edges[0]), 1)).squeeze()
                eta = torch.bmm(torch.bmm(e.unsqueeze(1),r.permute(1,0,2)),e_t.unsqueeze(2)).squeeze() + gamma1 + beta1
            else:
                eta = torch.bmm(torch.bmm(e.unsqueeze(1),r.permute(1,0,2)),e_t.unsqueeze(2)).squeeze() 
            log_eta = torch.nn.Softplus()(eta)
            first_term = eta.sum() - log_eta.sum()    
            
            # Calculate the second term for non-links
            samples = self.sample_case_control() 
            e = torch.index_select(self.__e, 0, samples[0])
            e_t = torch.index_select(self.__e, 0, samples[2])
            r = torch.index_select(self.__R, 1, samples[1]) 

            if(self.__random_effect):
                beta2 = torch.index_select(self.__beta, 0, samples[0])
                beta2 = beta2.gather(1, samples[1].type(torch.int64).view(len(samples[0]), 1)).squeeze()
                gamma2 = torch.index_select(self.__gamma, 0, samples[0])
                gamma2 = gamma2.gather(1, samples[1].type(torch.int64).view(len(samples[0]), 1)).squeeze()
                second_term = (torch.nn.Softplus()(torch.bmm(torch.bmm(e.unsqueeze(1),r.permute(1,0,2)),e_t.unsqueeze(2)).squeeze()+ gamma2 + beta2) * self.__weights_per_sample).sum()   
            else:
                second_term = (torch.nn.Softplus()(torch.bmm(torch.bmm(e.unsqueeze(1),r.permute(1,0,2)),e_t.unsqueeze(2)).squeeze()) * self.__weights_per_sample).sum()           

            loss = (-first_term + second_term) / (len(self.__weights_per_sample))
            
        return loss

    # Poisson Implementation   
    def get_neg_likelihood_poisson(self, edges, weights, nodes=None):
        if(self.__strategy=="batching"):

            # Parameters e and R
            r = self.__R 
            e = self.__e if nodes is None else torch.index_select(self.__e, index=nodes, dim=0)   

            # eRe^T
            a = torch.sparse_coo_tensor(edges, weights, [self.__batch_size,self.__relations_num,self.__batch_size]).to_dense()
            eta = torch.matmul(torch.matmul(e.unsqueeze(1).unsqueeze(1),r.reshape(self.__relations_num, self.__dim, self.__dim)), e.t().unsqueeze(0)).squeeze()
        
            # Random effects
            if(self.__random_effect):
                beta = self.__beta if nodes is None else torch.index_select(self.__beta, index=nodes, dim=0)
                gamma = self.__gamma if nodes is None else torch.index_select(self.__gamma, index=nodes, dim=0)
                beta = beta.view(beta.shape[0], beta.shape[1], 1)
                gamma = gamma.view(1, gamma.shape[1], gamma.shape[0])
                eta = eta + beta + gamma

            # A * eRe^T
            first_term = (a*eta).sum()
            
            # exp(eRe^T)
            second_term = torch.exp(eta).sum()

            loss = (-first_term + second_term) / ((self.__batch_size**2)*self.__relations_num)

        elif(self.__strategy=="case_control"):
            
            # Calculate the first term for links
            e = torch.index_select(self.__e, 0, edges[0])
            e_t = torch.index_select(self.__e, 0, edges[2])
            r = torch.index_select(self.__R, 1, edges[1])
            if(self.__random_effect):
                beta1 = torch.index_select(self.__beta, 0, edges[0])
                beta1 = beta1.gather(1, edges[1].type(torch.int64).view(len(edges[0]), 1)).squeeze()
                gamma1 = torch.index_select(self.__gamma, 0, edges[0])
                gamma1 = gamma1.gather(1, edges[1].type(torch.int64).view(len(edges[0]), 1)).squeeze()
                eta = torch.bmm(torch.bmm(e.unsqueeze(1),r.permute(1,0,2)),e_t.unsqueeze(2)).squeeze() + gamma1 + beta1
            else:
                eta = torch.bmm(torch.bmm(e.unsqueeze(1),r.permute(1,0,2)),e_t.unsqueeze(2)).squeeze()

            exp_eta = torch.exp(eta)
            first_term = eta.sum() - exp_eta.sum()
            
            # Calculate the second term for non-links
            samples = self.sample_case_control() # randomly sample 
            e = torch.index_select(self.__e, 0, samples[0])
            e_t = torch.index_select(self.__e, 0, samples[2])
            r = torch.index_select(self.__R, 1, samples[1])   
            if(self.__random_effect):
                beta2 = torch.index_select(self.__beta, 0, samples[0])
                beta2 = beta2.gather(1, samples[1].type(torch.int64).view(len(samples[0]), 1)).squeeze()
                gamma2 = torch.index_select(self.__gamma, 0, samples[0])
                gamma2 = gamma2.gather(1, samples[1].type(torch.int64).view(len(samples[0]), 1)).squeeze()
                second_term = (torch.exp(torch.bmm(torch.bmm(e.unsqueeze(1),r.permute(1,0,2)),e_t.unsqueeze(2)).squeeze()+ gamma2 + beta2) * self.__weights_per_sample ).sum()   
            else:
                second_term = (torch.exp(torch.bmm(torch.bmm(e.unsqueeze(1),r.permute(1,0,2)),e_t.unsqueeze(2)).squeeze()) * self.__weights_per_sample).sum()          

            # Loss = - A*eRe^T + exp(eRe^T) 
            loss = (-first_term + second_term) / len(weights)
        
        return loss

    # Implementation of latent distance model with poisson assumption 

    def get_neg_likelihood_ldm(self, edges, weights, nodes=None):
        if(self.__random_effect):
            beta = self.__beta if nodes is None else torch.index_select(self.__beta, index=nodes, dim=0)
            gamma = self.__gamma if nodes is None else torch.index_select(self.__gamma, index=nodes, dim=0)
        
        if(self.__strategy=="batching"):
            z = self.__z if nodes is None else torch.index_select(self.__z, index=nodes, dim=0)   
            zv = torch.matmul(z, self.__V)
            zq = torch.matmul(z, self.__Q)
            eta = - (1/2) * (torch.norm((zv[:, :, None, :] - zq[:,None,:,:]), p=2, dim=0)).permute(1,2,0)
            if(self.__random_effect):
                beta = self.__beta if nodes is None else torch.index_select(self.__beta, index=nodes, dim=0)
                gamma = self.__gamma if nodes is None else torch.index_select(self.__gamma, index=nodes, dim=0)
                gamma = gamma.view(1, gamma.shape[1],gamma.shape[0])
                beta = beta.view(beta.shape[0], beta.shape[1], 1)    
                eta = eta + gamma + beta 
             
            # A * eRe^T
            a = torch.sparse_coo_tensor(edges, weights, [self.__batch_size,self.__relations_num,self.__batch_size]).to_dense()
            first_term = (a*eta).sum() 
            
            # exp(eRe^T)
            exp_eta = torch.exp(eta)             
            second_term = exp_eta.sum()  
            
            loss = (-first_term + second_term) / ((self.__batch_size**2)*self.__relations_num)

        elif(self.__strategy=="case_control"):
            # Calculate the first term for links 
            z = torch.index_select(self.__z, 0, edges[0])
            z_t = torch.index_select(self.__z, 0, edges[2])
            q = torch.index_select(self.__Q, 2, edges[1])
            v = torch.index_select(self.__V, 2, edges[1])

            if(self.__random_effect):
                beta1 = torch.index_select(beta, 0, edges[0])
                beta1 = beta1.gather(1, edges[1].type(torch.int64).view(len(edges[0]), 1)).squeeze()
                gamma1 = torch.index_select(gamma, 0, edges[0])
                gamma1 = gamma1.gather(1, edges[1].type(torch.int64).view(len(edges[0]), 1)).squeeze()
                eta = - (1/2)*(torch.norm(torch.matmul(z,v) -torch.matmul(z_t,q), p=2, dim=1)) + gamma1 + beta1 
            else:
                eta = - (1/2)*(torch.norm(torch.matmul(z,v) -torch.matmul(z_t,q), p=2, dim=1))
                
            exp_eta = torch.exp(eta)
            first_term = eta.sum() - exp_eta.sum()
            
            # Calculate the second term for non-links
            samples = self.sample_case_control() 
            z = torch.index_select(self.__z, 0, samples[0])
            z_t = torch.index_select(self.__z, 0, samples[2])
            q = torch.index_select(self.__Q, 2, samples[1])
            v = torch.index_select(self.__V, 2, samples[1])
            if(self.__random_effect):
                beta2 = torch.index_select(beta, 0, samples[0])
                beta2 = beta2.gather(1, samples[1].type(torch.int64).view(len(samples[0]), 1)).squeeze()
                gamma2 = torch.index_select(gamma, 0, samples[0])
                gamma2 = gamma2.gather(1, samples[1].type(torch.int64).view(len(samples[0]), 1)).squeeze()
                print(torch.matmul(z,v).shape)
                eta = - (1/2)*(torch.norm(torch.matmul(z,v) -torch.matmul(z_t,q), p=2, dim=1)) + gamma2 + beta2
            else:
                eta = - (1/2)*(torch.norm(torch.matmul(z,v) -torch.matmul(z_t,q), p=2, dim=1))
            second_term = (torch.exp(eta) * self.__weights_per_sample).sum()   

            loss = (-first_term + second_term) / len(self.__weights_per_sample)
            
        return loss
        
    def learn(self):

        loss = list()
        if(self.__strategy=="case_control"):
            self.__weights_per_sample, self.__nodeid_per_sample, self.__edgeid_per_sample, = self.count_weigths()

        for epoch in range(self.__epoch_num):
            loss.append(float(self.__train_one_epoch(current_epoch=epoch)))

        return loss, self.__loss

    def __train_one_epoch(self, current_epoch):

        init_time = time.time()
        self.__loss.append([])
        if(self.__strategy=="batching"):
            total_batch_loss = 0
            for _ in range(self.__steps_per_epoch):
                batch_loss = self.__train_one_batch()

                self.__loss[-1].append(batch_loss)

                total_batch_loss += batch_loss

                # Set the gradients to 0
                self.__optimizer.zero_grad()

                # Backward pass
                batch_loss.backward()

                # Perform a step
                self.__optimizer.step()

            # Get the average epoch loss
            epoch_loss = total_batch_loss / float(self.__steps_per_epoch)
            
        elif(self.__strategy=="case_control"):
            self.__loss.append([])
            epoch_loss =  self.__train_case_control()
            
            # Set the gradients to 0
            self.__optimizer.zero_grad()

            # Backward pass
            epoch_loss.backward()

            # Perform a step
            self.__optimizer.step()
                     
        if not math.isfinite(epoch_loss):
            print(f"Epoch loss is {epoch_loss}, stopping training")
            sys.exit(1)

        if (current_epoch % 10 == 0 or current_epoch == self.__epoch_num - 1):
            print(f"| Epoch = {current_epoch} | Loss/train: {epoch_loss} | Epoch Elapsed time: {time.time() - init_time}")
        
        return epoch_loss
              
    def forward(self, edges, weights, nodes = None):

        # Compute the negative log-likelihood
        if(self.__likelihood_type=="bernoulli"):
            nll = self.get_neg_likelihood_bernoulli(edges=edges, weights=weights, nodes=nodes)
        elif(self.__likelihood_type=="poisson"):
            nll = self.get_neg_likelihood_poisson(edges=edges, weights=weights, nodes=nodes)
        elif(self.__likelihood_type=="ldm"):
            nll = self.get_neg_likelihood_ldm(edges=edges, weights=weights, nodes=nodes)

        return nll

    def get_params(self):
        if(self.__likelihood_type!="ldm"):
            if(self.__random_effect):
                return  self.__e, self.__R, None, None, self.__beta, self.__gamma
            else:
                return self.__e, self.__R, None, None, None, None
        else:
            if(self.__random_effect):
                return self.__z, None, self.__V, self.__Q, self.__beta, self.__gamma
            else:
                return  self.__z, None, self.__V, self.__Q, None, None
            
    def save(self, path):

        print(f"- Model file is saving.")
        print(f"\t+ Target path: {path}")

        kwargs = {
            'edges': self.__edges,
            'dim': self.__dim,
            'lr': self.__learning_rate,
            'epoch_num': self.__epoch_num,
            'batch_size': self.__batch_size,
            'spe': self.__steps_per_epoch,
            'device': self.__device
        }

        torch.save([kwargs, self.state_dict()], path+"/model.pt")
        print(f"\t+ Completed.")

    def save_embs(self, path_ent, path_rel, path_beta=None, path_gamma=None):

        with open(path_ent, 'w') as f:
            torch.save(self.__e.detach(), path_ent)
        with open(path_rel, 'w') as f:
            torch.save(self.__R.detach(), path_rel)
        if(path_beta!=None):
            with open(path_beta, 'w') as f:
                torch.save(self.__beta.detach(), path_beta)
            with open(path_gamma, 'w') as f:
                torch.save(self.__gamma.detach(), path_gamma)
   
    def plot(self,loss_values, plot_path):
        
        epochs = list(range(1, len(loss_values) + 1))

        fig = go.Figure(data=go.Scatter(x=epochs, y=loss_values, mode='lines'))
        fig.update_layout(title='Loss Over Epochs', xaxis_title='Epochs', yaxis_title='Loss'
        )

        new_directory = plot_path.split('loss.png')[0]
        if not os.path.exists(new_directory):
            os.makedirs(new_directory)       
            
        # Save the figure as a PNG file
        fig.write_image(new_directory+"loss_plot.png")
        
    # Batch training

    def __train_one_batch(self):

        # Sample nodes
        sampled_nodes = torch.multinomial(self.__sampling_weights, self.__batch_size, replacement=False)
        sampled_nodes, _ = torch.sort(sampled_nodes, dim=0)
        
        # Get the batch adjacency matrix
        M = torch.sparse_coo_tensor(self.__edges, self.__weights,size=[self.__nodes_num, self.__relations_num, self.__nodes_num]) 
        batch_M = torch.index_select(M, 0, sampled_nodes)
        batch_M = torch.index_select(batch_M, 2, sampled_nodes)
        row_indices, relation_indices, col_indices = batch_M.coalesce().indices()
        batch_weights = batch_M.coalesce().values()
        batch_edges = torch.stack([row_indices, relation_indices, col_indices], dim=0)

        # Forward pass
        average_batch_loss = self.forward(edges=batch_edges, weights=batch_weights, nodes=sampled_nodes)

        return average_batch_loss
    
    # Case Control                
    def __train_case_control(self):     
        loss = self.forward(edges=self.__edges, weights=self.__weights)
        
        return loss   
     
    # Calculate the weight, node and edge  of each sample for case control
    def count_weigths(self, rank=5): 
        edgeid_per_sample = list()
        nodeid_per_sample = list()
        weights_per_sample = list()
        triplets_by_relation = dict()
    
        for subject, relation, object in self.__edges.T:
            if int(relation) not in triplets_by_relation:
                triplets_by_relation[int(relation)] = list()
            triplets_by_relation[int(relation)].append((subject, object))
            
        if len(triplets_by_relation) != self.__relations_num:
            for i in range(self.__relations_num):
                if i not in triplets_by_relation:
                    triplets_by_relation[i] = [-1,-1]
                    
        for key,value in triplets_by_relation.items():
            if value[0]!=-1:
                degrees = torch.bincount(torch.tensor(value).flatten())
                for count, degree in enumerate(degrees):
                    if degree == 0:
                        sample_size = 5
                    else:
                        sample_size = int(degree * rank)

                    sample_size = min(self.__nodes_num, sample_size)

                    weights_per_sample.extend([(self.__nodes_num - degree) / sample_size] * sample_size)
                    nodeid_per_sample.extend([count] * sample_size)
                    edgeid_per_sample.extend([key] * sample_size)
            else:
                weights_per_sample.extend([(self.__nodes_num) / 5] * (5 * self.__nodes_num))
                nodeid_per_sample.extend([count] * (5 * self.__nodes_num))
                edgeid_per_sample.extend([key] * (5 * self.__nodes_num))
                
        weights_per_sample = torch.tensor(weights_per_sample, dtype=torch.float32)
        nodeid_per_sample = torch.tensor(nodeid_per_sample, dtype=torch.int64)
        edgeid_per_sample = torch.tensor(edgeid_per_sample, dtype=torch.int64) 
        
        return weights_per_sample, nodeid_per_sample, edgeid_per_sample
    
    def sample_case_control(self):
        sample_size = len(self.__weights_per_sample)
        sampled_nodes = torch.randint(self.__nodes_num, (sample_size,), device=self.__device, dtype=torch.int64)
        sampled_edges = torch.stack((self.__nodeid_per_sample, self.__edgeid_per_sample, sampled_nodes))

        return sampled_edges
  