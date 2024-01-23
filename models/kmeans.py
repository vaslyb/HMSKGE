import torch

_EPS = 1e-12

class KMeans:

    def __init__(
            self, z: torch.Tensor, clusters_num: int, r: torch.Tensor = None, centroids: torch.Tensor = None,
            tol: float = 1e-4, iter_num: int = 300,
            seed: int = 0, device: torch.device = torch.device('cpu')
    ):

        # Set the data/node embeddings and their cluster assignments
        self.__z = z
        self.__clusters_num = clusters_num
        # Get the number of elements and the dimension of the embedding
        self.__nodes_num = torch.tensor(z.shape[0])
        self.__dim = z.shape[1]

        # Set the tolerance and the maximum number of iterations
        self.__tol = tol
        self.__iter_num = iter_num

        # Set the device
        self.__device = device

        # Set the seed value for reproducibility
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # Set the cluster assignments and centroids
        self.__r = r if r is not None else torch.zeros(z.shape[0], dtype=torch.long, device=device)
        self.__centroids = centroids
        # Initialize the centroids by randomly selecting k elements from the data
        if self.__centroids is None:
            self.__initiate_centroids()
       # Run the model
        self.__run()
    
    def __initiate_centroids(self):
        with torch.no_grad():
            z_min, z_max = torch.min(self.__z, dim=0, keepdim=False)[0], torch.max(self.__z, dim=0, keepdim=False)[0]
            self.__centroids = z_min + (z_max - z_min) * torch.rand((self.__clusters_num, self.__dim), device=self.__device)
            new_r = torch.cdist(self.__z, self.__centroids).argmin(dim=1)
            clusters = torch.unique(new_r, sorted=True, return_counts=True)
            if(clusters[1][0].item() < torch.log(self.__nodes_num).item()):
                self.__initiate_centroids()
            
    def __run(self):

        for iter_id in range(self.__iter_num):



            new_r = self.__update_assignments()
            new_centroids = self.__update_centroids(r=new_r)

            # Check if the algorithm has converged or a cluster has small number of nodes
            with torch.no_grad():
                clusters = torch.unique(new_r, sorted=True, return_counts=True)
                if (torch.dist(self.__centroids, new_centroids, p=2)**2 < self.__tol) or (clusters[1][0].item() < torch.log(self.__nodes_num).item()):
                    break

            # Update the centroids and the cluster assignments
            self.__centroids = new_centroids
            self.__r = new_r

    def __update_centroids(self, r):

        new_centroids = torch.zeros_like(self.__centroids)
        new_centroids.index_add_(0, index=r, source=self.__z)
        clusters = torch.unique(r, sorted=True, return_counts=True)
        cluster0 = torch.zeros(self.__clusters_num)
        cluster1 = torch.zeros(self.__clusters_num)
        count = 0
        for i in range(self.__clusters_num):
            if i not in clusters[0]:
                cluster0[i] = i
                cluster1[i] = 0
            else:
                cluster0[i] = clusters[0][count]
                cluster1[i] = clusters[1][count]
                count += 1
        with torch.no_grad():
            new_centroids /= (cluster1+ _EPS).unsqueeze(-1)
        return new_centroids

    def __update_assignments(self):
        with torch.no_grad():
            new_r = torch.cdist(self.__z, self.__centroids).argmin(dim=1)
        return new_r

    def get_assignments(self):

        return self.__r

    def get_centroids(self):

        return self.__centroids

class EuclideanKMeans:

    def __init__(
            self, z: torch.Tensor, clusters_num: int,
            r: torch.Tensor = None, centroids: torch.Tensor = None, auxiliary_vars: torch.Tensor = None,
            tol: float = 1e-4, iter_num: int = 300,
            seed: int = 0, device: torch.device = torch.device('cpu')
    ):

        # Set the data/node embeddings and their cluster assignments
        self.__z = z
        self.__clusters_num = clusters_num

        # Get the number of elements and the dimension of the embedding
        self.__nodes_num = z.shape[0]
        self.__dim = z.shape[1]

        # Set the tolerance and the maximum number of iterations
        self.__tol = tol
        self.__iter_num = iter_num

        # Set the device
        self.__device = device

        # Set the seed value for reproducibility
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # Set the cluster assignments and centroids
        self.__r = r if r is not None else torch.zeros(z.shape[0], dtype=torch.long, device=device)
        self.__centroids = centroids
        if self.__centroids is None:
            z_min, z_max = torch.min(self.__z, dim=0, keepdim=False)[0], torch.max(self.__z, dim=0, keepdim=False)[0]
            self.__centroids = z_min + (z_max - z_min) * torch.rand((clusters_num, self.__dim), device=device)
        self.__auxiliary_vars = auxiliary_vars
        if self.__r is not None:
            self.__auxiliary_vars = torch.ones(self.__nodes_num, self.__clusters_num, device=device)
        # Run the model
        self.__run()

    def __run(self):

        for iter_id in range(self.__iter_num):

            auxiliary_vars = self.__update_auxiliary_vars()
            new_r = self.__update_assignments(centroids=self.__centroids, auxiliary_vars=auxiliary_vars)
            new_centroids = self.__update_centroids(r=new_r, auxiliary_vars=auxiliary_vars)
            # Check if the algorithm has converged
            if torch.dist(self.__centroids, new_centroids, p=2)**2 < self.__tol:
                break

            # Update the centroids and the cluster assignments
            self.__r = new_r
            self.__centroids = new_centroids
            self.__auxiliary_vars = auxiliary_vars

    def __update_centroids(self, r, auxiliary_vars):
        new_centroids = torch.zeros_like(self.__centroids)
        # auxiliary variable are the distance of embedding from the centroids
        new_centroids.index_add_(
            0, index=r, source=self.__z / auxiliary_vars.gather(dim=1, index=r.unsqueeze(-1))
        )
        # this operation produces nans sometimes (when num_clusters is 10)
        new_centroids /= torch.zeros_like(new_centroids).index_add_(
            0, index=r, source=1. / auxiliary_vars.gather(dim=1, index=r.unsqueeze(-1)).expand(self.__nodes_num, self.__dim),
        )

        return new_centroids

    def __update_assignments(self, centroids, auxiliary_vars):
        new_r = ((torch.cdist(self.__z, centroids)**2 / auxiliary_vars) + auxiliary_vars).argmin(dim=1)
        return new_r

    def __update_auxiliary_vars(self):
        new_auxiliary_vars = torch.cdist(self.__z, self.__centroids)
        return new_auxiliary_vars

    def get_assignments(self):
        return self.__r

    def get_centroids(self):
        return self.__centroids

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    x = torch.vstack((
        torch.randn(100, 2), 1.2*torch.randn(100, 2) + torch.tensor([-2, 5]), torch.randn(100, 2) + torch.tensor([-2, -5]),
    ))
    km = KMeans(z=x, clusters_num=3, seed=10112)
    assignments = km.get_assignments()
    centroids = km.get_centroids()

    plt.figure()
    for k in range(3):
        plt.scatter(x[assignments == k, 0], x[assignments == k, 1], c=f'C{k}', s=10)
    plt.plot(centroids[:, 0], centroids[:, 1], 'kx', markersize=10)
    plt.show()