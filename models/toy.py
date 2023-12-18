import torch

class ExampleModel:
    def __init__(self, nodes_num, relations_num, dim):
        self.__nodes_num = nodes_num
        self.__relations_num = relations_num
        self.__dim = dim

        # Create random tensors for demonstration purposes
        self.__z = torch.rand((nodes_num, dim))
        self.__V = torch.rand((dim, dim, relations_num))
        self.__Q = torch.rand((dim, dim,    relations_num))

    def process_data(self):
        # Original code snippet

        zv = torch.matmul(self.__z, self.__V)
        zq = torch.matmul(self.__z, self.__Q)
        print(zv,zq)
        zv =  torch.cat(tuple(zv[i, :, :] for i in range(zv.size(0))), dim=1)
        zq =  torch.cat(tuple(zq[i, :, :] for i in range(zq.size(0))), dim=1)
        print(zv,zq)
        z = torch.cat((zv, zq), dim=1)
        #  0,3,6,9 for node 1 relation 1, 1,4,7,10 for node 1 relation 2, 2,5,8,11 for node 1 relation 3, 3,6,9,12
        # step number of relations
        print(z)

        return z

# Instantiate the model
toy_model = ExampleModel(nodes_num=4, relations_num=3, dim=2)

# Process data using the model
result_tensor = toy_model.process_data()

# Print the result tensor
print("Result Tensor:")
