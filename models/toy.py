import torch

A = torch.tensor([[1,2,3],[4,5,6],[7,8,9]])
values = torch.ones(3)
A = torch.sparse_coo_tensor(A,values)
print(A)
resulting_2d_matrix = torch.sparse.sum(A, dim=1)  # Sum along the depth dimension (dim=0)

print(resulting_2d_matrix)