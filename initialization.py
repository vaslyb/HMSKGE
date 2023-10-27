import torch
import scipy.sparse as sp
import scipy, scipy.sparse.linalg
import numpy as np
from argparse import ArgumentParser, RawTextHelpFormatter

parser = ArgumentParser(
                        formatter_class=RawTextHelpFormatter
                        )

parser.add_argument('--save_path', type=str, required=True)

parser.add_argument('--dataset', type=str, required=True)

parser.add_argument('--dim', type=int, required=False, default=2)

parser.add_argument('--init', type=str, required=False, default="eigenvectors")
args = parser.parse_args()

def graph_to_list(args, dataset_path):

    # Read the graph to a list

    edges, weights = [],[]
    with open(dataset_path, 'r') as f:    
        for line in f.readlines():
            tokens = line.strip().split()

            u, r, v = int(tokens[0]), int(tokens[1]), int(tokens[2])

            # Add the edge
            edges.append([u, r, v])

    edges = torch.as_tensor(edges, dtype=torch.int, device=torch.device("cpu")).T
    weights = torch.as_tensor(weights, dtype=torch.float, device=torch.device("cpu"))
    return edges, weights

# Load the data
edges_train, _ = graph_to_list(args, args.dataset+"/train.edgelist")
edges_test, _ = graph_to_list(args, args.dataset+"/test.edgelist")
edges = torch.cat((edges_train,edges_test),1)
nodes_num = torch.max(torch.max(edges[0]),torch.max(edges[2])) + 1
relations_num = torch.max(edges[1]) + 1
weights = torch.ones((edges.shape[1],), dtype=torch.float) 

# Create the sparse tensor
E = torch.sparse_coo_tensor(edges,weights,[nodes_num,relations_num,nodes_num])
E_weigthed = torch.sparse.sum(E, dim=1)
E_weigthed = sp.coo_matrix((E_weigthed.values(), (E_weigthed.indices()[0], E_weigthed.indices()[1])), shape=E_weigthed.shape)

if(args.init=="eigenvectors"):
    # X/|X|, X eigenvectors of E
    _, eig_vect = sp.linalg.eigs(E_weigthed,args.dim,which='LM')
    X = eig_vect.real
    rows_norm = np.linalg.norm(X, axis=1, ord=2)
    U_norm = torch.tensor((X.T / rows_norm).T)            
else:
    #  L for the laplacian, D for diagonal matrix
    n, m = E_weigthed.shape
    diags = E_weigthed.sum(axis=1).flatten()
    D = sp.spdiags(diags, [0], m, n, format="csr")
    L = D - E_weigthed
    with scipy.errstate(divide="ignore"):
        diags_inv = 1.0 /diags
    diags_inv[np.isinf(diags_inv)] = 0
    DH = sp.spdiags(diags_inv, [0], m, n, format="csr")

    if(args.init=="chung_normalized"): # Spectral clustering algorithms for directed graphs
        # ((D^-(1/2) L D^-(1/2)) + (D^-(1/2) L^T D^-(1/2)))\2
        tem=((DH @ (L @ DH)) + (DH @ (np.transpose(L) @ DH)))/2
        _, eig_vect = scipy.sparse.linalg.eigsh(tem, args.dim,which='SA') # h for the symmetry
        X = eig_vect.real
        rows_norm = np.linalg.norm(X, axis=1,ord=2)
        U_norm =torch.tensor((X.T / rows_norm).T,dtype=torch.float)    

    if(args.init=="normalized"): # Spectral clustering for symmetric normalized laplacian
        # D^-(1/2) L D^-(1/2)
        E_weigthed = (E_weigthed + E_weigthed.T)/2
        diags = E_weigthed.sum(axis=1).flatten()
        D = sp.spdiags(diags, [0], m, n, format="csr")
        tem = DH @ (L @ DH)
        _, eig_vect = sp.linalg.eigsh(tem,args.dim,which='SA') # h for the symmetry
        X = eig_vect.real
        rows_norm = np.linalg.norm(X, axis=1,ord=2)
        U_norm =torch.tensor((X.T / rows_norm).T,dtype=torch.float)

    elif(args.init=="left_normalized"): # Spectral clustering for left normalized laplacian
        # D^-1 L 
        E_weigthed = (E_weigthed + E_weigthed.T)/2
        diags = E_weigthed.sum(axis=1).flatten()
        D = sp.spdiags(diags, [0], m, n, format="csr")
        n, m = E_weigthed.shape
        diags = E_weigthed.sum(axis=1).flatten()
        D = sp.spdiags(diags, [0], m, n, format="csr")
        L = D - E_weigthed
        with sp.errstate(divide="ignore"):
            diags_inv = 1.0 /diags
        diags_inv[np.isinf(diags_inv)] = 0
        DH = sp.spdiags(diags_inv, [0], m, n, format="csr")
        tem = DH @ L
        _, eig_vect = sp.linalg.eigs(tem,args.dim,which='SR')
        U_norm = torch.tensor(eig_vect.real,dtype=torch.float)

torch.save(U_norm, args.save_path + "/initialization.pt")