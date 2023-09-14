import torch


N = 50
K = 3
p = 0.8
batch_size = 10

# Definition of the sparse matrix, adjacency matrix
M = (torch.rand(N, K, N) > p).to(torch.int)
M = M.to_sparse()
print(M)
# Batching over nodes
batch_nodes = torch.multinomial(torch.ones(N, ), num_samples=batch_size, replacement=False).sort()[0]


print(M.shape)
batch_M = torch.index_select(M, 0, batch_nodes)
batch_M = torch.index_select(batch_M, 2, batch_nodes)

# Remapping the correct indices
row_indices, relation_indices, col_indices = batch_M.coalesce().indices()
row_indices = batch_nodes[row_indices]
col_indices = batch_nodes[col_indices]

batch_edges = torch.stack([row_indices, relation_indices, col_indices], dim=0)


print(row_indices, col_indices)


# print(M)
# print(batch_nodes)
# print(batch_M)
print()