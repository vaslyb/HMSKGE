import torch

# Sample data
tensor_1d = torch.randint(0, 5, (5,))  # Your 1D tensor with 100 values
tensor_2d = torch.randint(0, 5, (3, 10))  # Your 2D tensor with shape (3, 17000)
print(tensor_1d,'\n',tensor_2d)
# Step 1: Create a boolean mask
mask = torch.tensor([value in tensor_1d for value in tensor_2d.flatten()], dtype=torch.bool)

# Reshape the mask to match the shape of tensor_2d
mask = mask.view(3, -1)

tensor_2d_dim = torch.vstack((tensor_2d[0],tensor_2d[2])).t()

mask = torch.tensor([(value[0] in tensor_1d) and (value[1] in tensor_1d) for value in tensor_2d_dim], dtype=torch.bool)
print(mask)
# Step 2: Select the columns you want to keep
result = tensor_2d[:, mask]

print(result.shape,tensor_2d.shape)
# result will contain only the columns in tensor_2d that have values from tensor_1d
