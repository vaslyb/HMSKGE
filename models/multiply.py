import torch

# Create a 3D tensor with shape (batch_size, sequence_length, feature_dim)
# For example, let's say batch_size = 2, sequence_length = 3, and feature_dim = 4
# three_dim_tensor = torch.randn(2, 3, 4)

# # Create a 2D tensor with shape (feature_dim, output_dim)
# # For example, let's say feature_dim = 4 and output_dim = 5
# two_dim_tensor = torch.randn(4, 5)

# # Perform matrix multiplication
# # The 3D tensor should be reshaped to (batch_size * sequence_length, feature_dim)
# # Then, you can multiply it by the 2D tensor
# result = torch.matmul(three_dim_tensor.view(-1, 4), two_dim_tensor)

# print(two_dim_tensor[:,None].shape, three_dim_tensor.shape)
# result = torch.mul(three_dim_tensor,two_dim_tensor[:,None])

# # Reshape the result back to its original shape (batch_size, sequence_length, output_dim)
# result = result.view(2, 3, 5)

# print(result.shape,three_dim_tensor.shape,two_dim_tensor.shape)

import torch

# Create a 2x237x2 3D tensor
A = torch.rand(2, 237, 2)

# Create a 2x100 2D tensor
B = torch.rand(2, 100)

# Transpose B to make it 100x2
B = B

# Perform matrix multiplication between A and B
# The result will be a 2x237x100 tensor
result = torch.matmul(A, B)

print(result.shape)
