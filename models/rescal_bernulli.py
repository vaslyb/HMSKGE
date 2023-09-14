import torch
import math
import time
import sys
import random

class RESCAL_BE(torch.nn.Module):
    def __init__(self,  edges, weights=None, dim=2, lr=0.1, epoch_num=100, batch_size = 0, spe=1,
                 device=torch.device("cpu"), verbose=False, seed=0):

        super(RESCAL_BE, self).__init__()

        self.__edges = edges.to(device)
        self.__weights = torch.ones((self.__edges.shape[1],), dtype=torch.float, device=device) if weights is None else weights.to(device)
        self.__nodes_num = torch.max(self.__edges) + 1
        self.__relations_num = torch.max(self.__edges[1]) + 1
        self.__dim = dim
        self.__sampling_weights = torch.ones(self.__nodes_num, dtype=torch.float, device=device) 
        self.__device = device
        self.__seed = seed
        self.__verbose = verbose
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

        self.__pdist = torch.nn.PairwiseDistance(p=2)

    def __set_seed(self, seed=None): # random seed

        if seed is not None:
            self._seed = seed

        random.seed(self._seed)
        torch.manual_seed(self._seed)

    def get_first_term(self, edges, weights, nodes=None): 

        # Parameters e and R
        r = self.__R 
        e = self.__e if nodes is None else torch.index_select(self.__e, index=nodes, dim=0)   

        # eRe^T
        temp = torch.matmul(r,e.t()).permute(2,1,0)
        j = torch.matmul(temp,e.t())

        # A*log(s/(1-s))
        s = torch.sigmoid(j)
        ones = torch.ones((self.__batch_size,self.__relations_num,self.__batch_size), dtype=torch.float, device=self.__device)
        total_s = torch.log((ones-s)/s)
        a = torch.sparse_coo_tensor(edges,weights,[self.__batch_size,self.__relations_num,self.__batch_size]).to_dense()
        first_term = a*total_s

        return first_term.sum()

    def get_second_term(self, edges, weights, nodes=None): 

        # Parameters e and R
        r = self.__R 
        e = self.__e if nodes is None else torch.index_select(self.__e, index=nodes, dim=0)  

        # eRe^T      
        temp = torch.matmul(r,e.t()).permute(2,1,0)
        j = torch.matmul(temp,e.t())

        # log(1-s)
        s = torch.sigmoid(j)
        ones = torch.ones((self.__batch_size,self.__relations_num,self.__batch_size), dtype=torch.float, device=self.__device)
        s = torch.sigmoid(j)
        second_term = torch.log(ones-s)

        return second_term.sum()

    def get_neg_likelihood(self, edges, weights, nodes=None):

        # loss = - (A*log(s/(1-s)) + log(1-s))

        # Compute the first term
        first_term = self.get_first_term(edges=edges, weights=weights, nodes=nodes)

        # Compute the second term
        second_term = self.get_second_term(edges=edges, weights=weights, nodes=nodes)

        return -(first_term + second_term)   
         
    def learn(self):

        for epoch in range(self.__epoch_num):

            self.__train_one_epoch(current_epoch=epoch)

        return self.__loss


    def __multiply_sparse_matrices(self, indexA, valueA, indexB, valueB, n): 
        indices = [0,2]
        a = torch.sparse_coo_tensor(indexA[indices], valueA,(n,n))   
        b = torch.sparse_coo_tensor(indexB, valueB,(n,n))  
        c = torch.sparse.mm(a, b)
        c_coos = c.coalesce()
        return c_coos._indices(), c_coos._values()

    def __train_one_epoch(self, current_epoch):

        init_time = time.time()

        total_batch_loss = 0
        self.__loss.append([])
        for batch_num in range(self.__steps_per_epoch):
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

        if self.__verbose and (current_epoch % 10 == 0 or current_epoch == self.__epoch_num - 1):
            print(f"| Epoch = {current_epoch} | Loss/train: {epoch_loss} | Epoch Elapsed time: {time.time() - init_time}")

    def __train_one_batch(self):

        self.train()
        # Gather the batch
        sampled_nodes = torch.multinomial(self.__sampling_weights, self.__batch_size, replacement=False)
        sampled_nodes, _ = torch.sort(sampled_nodes, dim=0)
        mapping_nodes = {}
        for i in sampled_nodes:
            mapping_nodes[int(i)] = len(mapping_nodes)

        # Keep only the batch
        edges_pair = torch.vstack((self.__edges[0],self.__edges[2])).t()
        mask = torch.tensor([(value[0] in sampled_nodes) and (value[1] in sampled_nodes) for value in edges_pair], dtype=torch.bool)
        batch_edges = self.__edges[:, mask]  
        row_batched = [mapping_nodes[int(i)] for i in batch_edges[0]]
        col_batched = [mapping_nodes[int(i)] for i in batch_edges[2]]
        batch_edges = torch.vstack((torch.tensor(row_batched),batch_edges[1],torch.tensor(col_batched)))
        batch_weights = self.__weights[mask]

        # Forward pass for the batch
        average_batch_loss = self.forward(edges=batch_edges, weights=batch_weights, nodes=sampled_nodes)

        return average_batch_loss

    def forward(self, edges, weights, nodes):

        nll = self.get_neg_likelihood(edges=edges, weights=weights, nodes=nodes)

        return nll

    def get_params(self):

        return self.__beta.detach().numpy(), self.__z.detach().numpy()

    def save(self, path):

        if self.__verbose:
            print(f"- Model file is saving.")
            print(f"\t+ Target path: {path}")

        kwargs = {
            'edges': self.__edges,
            'dim': self.__dim,
            'lr': self.__learning_rate,
            'epoch_num': self.__epoch_num,
            'batch_size': self.__batch_size,
            'spe': self.__steps_per_epoch,
            'device': self.__device,
            'verbose': self.__verbose,
            'seed': self.__seed
        }

        torch.save([kwargs, self.state_dict()], path)

        if self.__verbose:
            print(f"\t+ Completed.")

    def save_embs(self, path, format="word2vec"):

        assert format == "word2vec", "Only acceptable format is word2vec."

        with open(path, 'w') as f:
            f.write(f"{self.__nodes_num} {self.__dim}\n")
            for i in range(self.__nodes_num):
                f.write("{} {}\n".format(i, ' '.join(str(value) for value in self.__z[i, :])))
