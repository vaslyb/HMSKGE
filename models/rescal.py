import torch
import math
import time
import sys
import matplotlib.pyplot as plt
import os
import numpy as np

class Rescal(torch.nn.Module):
    def __init__(self,  edges, dim=2, lr=0.1, epoch_num=100, batch_size = 0, spe=1, approximation = "bernoulli",
                 device=torch.device("cpu"),max_node=None,max_rel=None):

        super(Rescal, self).__init__()
        
        self.__edges = edges.to(device)
        self.__weights = torch.ones((self.__edges.shape[1],), dtype=torch.float, device=device) 
        if(max_node is not None):
            self.__nodes_num = max_node
            self.__relations_num = max_rel
        else:
            self.__nodes_num = torch.max(self.__edges) + 1
            self.__relations_num = torch.max(self.__edges[1]) + 1
        self.__dim = dim
        self.__sampling_weights = torch.ones(self.__nodes_num, dtype=torch.float, device=device) 
        self.__device = device
        self.__approximation_type = approximation
        self.__e = torch.nn.Parameter(
            2 * torch.rand(size=(self.__nodes_num, self.__dim), device=self.__device) - 1, requires_grad=True
        )
        self.__R = torch.nn.Parameter(
            2 * torch.rand(size=(self.__dim, self.__relations_num, self.__dim), device=self.__device) - 1, requires_grad=True
        )
        self.__epoch_num = epoch_num
        self.__steps_per_epoch = spe
        self.__batch_size = batch_size if batch_size else self.__nodes_num
        self.__learning_rate = lr
        self.__optimizer = torch.optim.Adam(self.parameters(), lr=self.__learning_rate)
        self.__loss = []

    # Bernoulli implementation

    def get_first_term_bernoulli(self, edges, weights, nodes=None): 

        # Parameters e and R
        r = self.__R 
        e = self.__e if nodes is None else torch.index_select(self.__e, index=nodes, dim=0)   

        # eRe^T
        # j = torch.einsum('jkl,li->jki',torch.einsum('ij,jkl->ikl', e, r),e.t())
        j = torch.matmul(torch.matmul(e.unsqueeze(1).unsqueeze(1),r.reshape(self.__relations_num,self.__dim,self.__dim)),e.t().unsqueeze(0)).squeeze(1)

        # A * eRe^T
        a = torch.sparse_coo_tensor(edges,weights,[self.__batch_size,self.__relations_num,self.__batch_size]).to_dense()
        first_term = a*j

        return first_term.sum()

    def get_second_term_bernoulli(self, nodes=None): 

        # Parameters e and R
        r = self.__R 
        e = self.__e if nodes is None else torch.index_select(self.__e, index=nodes, dim=0)   

        # eRe^T
        # j = torch.einsum('jkl,li->jki',torch.einsum('ij,jkl->ikl', e, r),e.t())
        j = torch.matmul(torch.matmul(e.unsqueeze(1).unsqueeze(1),r.reshape(self.__relations_num,self.__dim,self.__dim)),e.t().unsqueeze(0)).squeeze(1)

        # log(1+exp(eRe^T))) 
        second_term = torch.log(1 + torch.exp(j))

        return second_term.sum()

    def get_neg_likelihood_bernoulli(self, edges, weights, nodes=None):

        # Loss = - (A*h - log(1 + exp(h)))

        # Compute the first term
        first_term = self.get_first_term_bernoulli(edges=edges,weights=weights, nodes=nodes)

        # Compute the second term
        second_term = self.get_second_term_bernoulli(nodes=nodes)

        return -first_term + second_term

    # Poisson Implementation

    def get_first_term_poisson(self, edges, weights, nodes=None): 

        # Parameters e and R
        r = self.__R 
        e = self.__e if nodes is None else torch.index_select(self.__e, index=nodes, dim=0)   

        # eRe^T
        # j = torch.einsum('jkl,li->jki',torch.einsum('ij,jkl->ikl', e, r),e.t())
        j = torch.matmul(torch.matmul(e.unsqueeze(1).unsqueeze(1),r.reshape(self.__relations_num,self.__dim,self.__dim)),e.t().unsqueeze(0)).squeeze(1)

        # A * eRe^T
        a = torch.sparse_coo_tensor(edges,weights,[self.__batch_size,self.__relations_num,self.__batch_size]).to_dense()
        first_term = a*j

        return first_term.sum()

    def get_second_term_poisson(self, nodes=None): 

        # Parameters e and R
        r = self.__R 
        e = self.__e if nodes is None else torch.index_select(self.__e, index=nodes, dim=0)   

        # exp(eRe^T)
        # second_term = torch.exp(torch.einsum('jkl,li->jki',torch.einsum('ij,jkl->ikl', e, r),e.t()))
        second_term = torch.exp(torch.matmul(torch.matmul(e.unsqueeze(1).unsqueeze(1),r.reshape(self.__relations_num,self.__dim,self.__dim)),e.t().unsqueeze(0)).squeeze(1))

        return second_term.sum()

    def get_neg_likelihood_poisson(self, edges, weights, nodes=None):

        # Loss = - A*eRe^T + exp(eRe^T) 

        # Compute the first term
        first_term = self.get_first_term_poisson(edges=edges, weights=weights, nodes=nodes)

        # Compute the second term
        second_term = self.get_second_term_poisson(nodes=nodes)

        return -first_term + second_term

    def learn(self):

        loss = list()

        for epoch in range(self.__epoch_num):

            loss.append(float(self.__train_one_epoch(current_epoch=epoch)))

        return loss,self.__loss

    def __train_one_epoch(self, current_epoch):

        init_time = time.time()

        total_batch_loss = 0
        self.__loss.append([])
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

        if not math.isfinite(epoch_loss):
            print(f"Epoch loss is {epoch_loss}, stopping training")
            sys.exit(1)

        if (current_epoch % 10 == 0 or current_epoch == self.__epoch_num - 1):
            print(f"| Epoch = {current_epoch} | Loss/train: {epoch_loss} | Epoch Elapsed time: {time.time() - init_time}")
        return epoch_loss

    def __train_one_batch(self):

        self.train()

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

    def forward(self, edges, weights, nodes):

        # Compute the negative log-likelihood
        if(self.__approximation_type=="bernoulli"):
            nll = self.get_neg_likelihood_bernoulli(edges=edges, weights=weights, nodes=nodes)
        elif(self.__approximation_type=="poisson"):
            nll = self.get_neg_likelihood_poisson(edges=edges, weights=weights, nodes=nodes)

        return nll

    def get_params(self):

        return self.__R.detach().numpy(), self.__e.detach().numpy()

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

    def save_embs(self, path_ent, path_rel):

        with open(path_ent, 'w') as f:
            f.write(f"{self.__nodes_num} {self.__dim}\n")
            for i in range(self.__nodes_num):
                f.write("{} {}\n".format(i, ' '.join(str(float(value)) for value in self.__e[i, :])))
        with open(path_rel, 'w') as f:
            torch.save(self.__R.detach(), path_rel)

    def plot(self,loss_values, plot_path):
        
        new_directory = plot_path.split('loss.png')[0]
        if not os.path.exists(new_directory):
            os.makedirs(new_directory)       
        plt.plot(loss_values, label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig(plot_path + '/loss.png')