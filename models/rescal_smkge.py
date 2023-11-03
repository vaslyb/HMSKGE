import torch
import math
import time
import sys
import os
import plotly.graph_objects as go
import numpy as np
import scipy as sp
from link_prediction.link_prediction import LinkPrediction as lp

class RESCAL_SMKGE(torch.nn.Module):
    def __init__(self,  edges, dim=2, lr=0.1, epoch_num=100, batch_size = 0, spe=1, approximation = "bernoulli",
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
        self.__approximation_type = approximation
        # Parameters
        self.__e = self.__initialize_embeddings(init, init_path)
        self.__R = torch.nn.Parameter(
            2 * torch.rand(dtype=torch.float,size=(self.__dim, self.__relations_num, self.__dim), device=self.__device) - 1, requires_grad=True
        )
        self.__beta = None if self.__random_effect is False else torch.nn.Parameter(
                2 * torch.rand(size=(self.__nodes_num,), device=self.__device) - 1, requires_grad=True
            )
        self.__gamma = None if self.__random_effect is False else torch.nn.Parameter(
                2 * torch.rand(size=(self.__nodes_num,), device=self.__device) - 1, requires_grad=True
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
        elif (self.__device == torch.device("cuda:0")):
            e = torch.load(init_path+"/initialization.pt",map_location=self.__device)
            e = torch.nn.Parameter(self.__e, requires_grad=True)
        else:
            # Sum over the relations, cannot run with GPUs
            E = torch.sparse_coo_tensor(self.__edges,self.__weights,[self.__nodes_num,self.__relations_num,self.__nodes_num])
            E_weigthed = torch.sparse.sum(E, dim=1)
            E_weigthed = sp.sparse.coo_matrix((E_weigthed.values(), (E_weigthed.indices()[0], E_weigthed.indices()[1])), shape=E_weigthed.shape)

            if(init=="eigenvectors"):
                # X/|X|, X eigenvectors of E
                _, eig_vect = sp.sparse.linalg.eigs(E_weigthed,self.__dim,which='LM')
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

                if(init=="chung_normalized"): # Spectral clustering algorithms for directed graphs
                    # ((D^-(1/2) L D^-(1/2)) + (D^-(1/2) L^T D^-(1/2)))\2
                    tem=((DH @ (L @ DH)) + (DH @ (np.transpose(L) @ DH)))/2
                    _, eig_vect = sp.sparse.linalg.eigsh(tem,self.__dim,which='SA') # h for the symmetry
                    X = eig_vect.real
                    rows_norm = np.linalg.norm(X, axis=1,ord=2)
                    U_norm =torch.tensor((X.T / rows_norm).T,dtype=torch.float)    

                if(init=="normalized"): # Spectral clustering for symmetric normalized laplacian
                    # D^-(1/2) L D^-(1/2)
                    E_weigthed = (E_weigthed + E_weigthed.T)/2
                    diags = E_weigthed.sum(axis=1).flatten()
                    D = sp.sparse.spdiags(diags, [0], m, n, format="csr")
                    tem=DH @ (L @ DH)
                    _, eig_vect = sp.sparse.linalg.eigsh(tem,self.__dim,which='SA') # h for the symmetry
                    X = eig_vect.real
                    rows_norm = np.linalg.norm(X, axis=1,ord=2)
                    U_norm =torch.tensor((X.T / rows_norm).T,dtype=torch.float)

                elif(init=="left_normalized"): # Spectral clustering for left normalized laplacian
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
                    _, eig_vect = sp.sparse.linalg.eigs(tem,self.__dim,which='SR')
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
                beta = beta.view(-1, 1, 1)
                gamma = gamma.view(1,1,-1)
                eta = eta + beta + gamma
                
            # log(1+exp(eRe^T))) with constraint 20
            log_eta = torch.nn.Softplus()(eta)             

            # A * eRe^T
            a = torch.sparse_coo_tensor(edges,weights,[self.__batch_size,self.__relations_num,self.__batch_size]).to_dense()
            first_term = (a*eta).sum() 
            
            # log(1+exp(eRe^T)))
            second_term = log_eta.sum()
            
            # Loss = - (A*h - log(1 + exp(h)))

        elif(self.__strategy=="case_control"):
            e = torch.index_select(self.__e, 0, edges[0])
            e_t = torch.index_select(self.__e, 0, edges[2]).t()
            r = torch.index_select(self.__R, 1, edges[1])
            print(e.shape,e_t.shape,r.shape)
            #eRe^T links
            eta = torch.matmul(torch.matmul(e.unsqueeze(1).unsqueeze(1),r.reshape(len(edges[0]),self.__dim,self.__dim)),e_t.unsqueeze(0)).squeeze()
            print(eta.shape)
            
            # take only the links for the A * eRe^T - log(1+exp(eRe^T)))
            edges_indices = self.__edges.T.tolist()
            x,y,z = zip(*edges_indices)
            first_term = torch.sum(eta[x,y,z]) - torch.sum(log_eta[x,y,z])
            samples = self.sample_case_control() # randomly sample
            
            # take only the non-links for the (N/n)(-log(1+exp(eRe^T))))
            second_term = 0 
            for value in samples:
                for sampled_edges in value:
                    number_edges = len(sampled_edges)
                    x,y,z = zip(*sampled_edges)
                    second_term +=  ((self.__nodes_num-number_edges)/number_edges)*torch.sum(eta[x,y,z])  # precompute N / n
            second_term = second_term.sum()
            
        loss = (-first_term + second_term) / ((self.__batch_size**2)*self.__relations_num)
            
        return loss

    # Poisson Implementation
    
    def get_neg_likelihood_poisson(self, edges, weights, nodes=None):

        # Parameters e and R
        r = self.__R 
        e = self.__e if nodes is None else torch.index_select(self.__e, index=nodes, dim=0)   

        # eRe^T
        a = torch.sparse_coo_tensor(edges,weights,[self.__batch_size,self.__relations_num,self.__batch_size]).to_dense()
        eta = torch.matmul(torch.matmul(e.unsqueeze(1).unsqueeze(1),r.reshape(self.__relations_num,self.__dim,self.__dim)),e.t().unsqueeze(0)).squeeze()
       
        # Random effects
        if(self.__random_effect):
            beta = self.__beta if nodes is None else torch.index_select(self.__beta, index=nodes, dim=0)
            gamma = self.__gamma if nodes is None else torch.index_select(self.__gamma, index=nodes, dim=0)
            beta = beta.view(-1, 1, 1)
            gamma = gamma.view(1,1,-1)
            eta = eta + beta + gamma

        # exp(eRe^T)
        second_term = torch.exp(eta).sum()

        # A * eRe^T
        first_term = (a*eta).sum()

        # Loss = - A*eRe^T + exp(eRe^T) 
        loss = (-first_term + second_term) / ((self.__batch_size**2)*self.__relations_num)
        
        return loss

    def learn(self):

        loss = list()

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
            self.__degree_per_node = self.count_degree()
            self.__loss.append([])
            for _ in range(self.__steps_per_epoch): 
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
    
    # Calculate the degree of each node
    def count_degree(self):
        triplets_by_relation = {}
        degrees = {}
        for subject, relation, object in self.__edges.T:
            if int(relation) not in triplets_by_relation:
                triplets_by_relation[int(relation)] = []
            triplets_by_relation[int(relation)].append((subject, object))
        if len(triplets_by_relation) != self.__relations_num:
            for i in range(self.__relations_num):
                if i not in triplets_by_relation:
                    triplets_by_relation[i] = [-1,-1]
        for key,value in triplets_by_relation.items():
            if value[0]!=-1:
                degrees[key] = torch.bincount(torch.tensor(value).flatten(),minlength=self.__nodes_num)
            else:
                degrees[key] = torch.zeros(self.__nodes_num)
        return degrees  
    
    # Sampling for each node and each relation
    def sample_case_control(self, rank=5):
        sampled_edges_per_relation = list()
        for key, value in self.__degree_per_node.items():
            sampled_edges_per_node = list()
            for count, degree in enumerate(value):
                if(degree==0):
                    sample_size = 5
                else:
                    sample_size = int(degree*rank)
                sampled_nodes = lp.create_negative_samples(self, triplestore=self.__edges.T, test_set_size = sample_size, 
                                                           node_id = count, edge_id = key, 
                                                           nodes = self.__nodes_num, edges = self.__relations_num)
                sampled_edges_per_node.append(sampled_nodes)
            sampled_edges_per_relation.append(sampled_edges_per_node)
        return sampled_edges_per_relation                   
                    
    def __train_case_control(self):
        
        loss = self.forward(edges=self.__edges, weights=self.__weights)
        
        return loss

    def forward(self, edges, weights, nodes = None):

        # Compute the negative log-likelihood
        if(self.__approximation_type=="bernoulli"):
            nll = self.get_neg_likelihood_bernoulli(edges=edges, weights=weights, nodes=nodes)
        elif(self.__approximation_type=="poisson"):
            nll = self.get_neg_likelihood_poisson(edges=edges, weights=weights, nodes=nodes)

        return nll

    def get_params(self):

        if(self.__random_effect):
            return self.__R, self.__e, self.__beta, self.__gamma
        else:
            return self.__R, self.__e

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

    def save_embs(self, path_ent, path_rel,path_beta=None,path_gamma=None):

        with open(path_ent, 'w') as f:
            f.write(f"{self.__nodes_num} {self.__dim}\n")
            for i in range(self.__nodes_num):
                f.write("{} {}\n".format(i, ' '.join(str(float(value)) for value in self.__e[i, :])))
        with open(path_rel, 'w') as f:
            torch.save(self.__R.detach(), path_rel)
        if(path_beta!=None and path_gamma!=None):
            with open(path_beta, 'w') as f:
                f.write(f"{self.__nodes_num} {self.__dim}\n")
                for i in range(self.__nodes_num):
                    f.write("{} {}\n".format(i, ' '.join(str(float(value)) for value in self.__beta[i, :])))
            with open(path_gamma, 'w') as f:
                f.write(f"{self.__nodes_num} {self.__dim}\n")
                for i in range(self.__nodes_num):
                    f.write("{} {}\n".format(i, ' '.join(str(float(value)) for value in self.__gamma[i, :])))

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