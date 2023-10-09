import logging
import time
import numpy as np
from numpy import dot, zeros, array, eye, kron, prod
import torch
from torch.linalg import svd

__version__ = "0.4"
__all__ = ['als']

_DEF_MAXITER = 500
_DEF_INIT = 'nvecs'
_DEF_CONV = 1e-4
_DEF_LMBDA = 0
_DEF_ATTR = []
_DEF_NO_FIT = 1e9
_DEF_FIT_METHOD = None

_log = logging.getLogger('RESCAL')


def als(X, rank, **kwargs):

    # ------------ init options ----------------------------------------------
    ainit = kwargs.pop('init', _DEF_INIT)
    maxIter = kwargs.pop('maxIter', _DEF_MAXITER)
    conv = kwargs.pop('conv', _DEF_CONV)
    lmbdaA = kwargs.pop('lambda_A', _DEF_LMBDA)
    lmbdaR = kwargs.pop('lambda_R', _DEF_LMBDA)
    lmbdaV = kwargs.pop('lambda_V', _DEF_LMBDA)
    compute_fit = kwargs.pop('compute_fit', _DEF_FIT_METHOD)
    P = kwargs.pop('attr', _DEF_ATTR)
    dtype = kwargs.pop('dtype', np.float)

    # ------------- check input ----------------------------------------------
    if not len(kwargs) == 0:
        raise ValueError('Unknown keywords (%s)' % (kwargs.keys()))
    # num_relations = X_initial.coalesce().indices()[1].max() + 1
    # X = list()
    # for i in range(num_relations):
    #     condition_relation = X_initial.coalesce().indices()[1] == i
    #     one_relation = torch.nonzero(condition_relation).view(-1)
    #     filter_head = torch.index_select(X_initial,0,one_relation)
    #     relation = torch.index_select(filter_head,2,one_relation)
    #     X.append(relation)

    if compute_fit is None:
        if prod(X[0].shape) * len(X) > _DEF_NO_FIT:
            _log.warn('For large tensors automatic computation of fit is disabled by default\nTo compute the fit, call rescal_als with "compute_fit=True" ')
            compute_fit = False
        else:
            compute_fit = True

  
    sz = X[0].shape
    n = sz[0]
    k = len(X)
    _log.debug(
        '[Config] rank: %d | maxIter: %d | conv: %7.1e | lmbda: %7.1e' %
        (rank, maxIter, conv, lmbdaA)
    )
    _log.debug('[Config] dtype: %s / %s' % (dtype, X[0].dtype))



    # Initialize A
    print('Initializing A')

    if ainit == 'random':
        A = torch.rand((n, rank)).to(dtype=dtype)
    elif ainit == 'nvecs':
        S    = torch.zeros((n, n), dtype=dtype)
        for i in range(k):
            S = S + X[i]
            S = S + X[i].t()      
        _, A_np = torch.linalg.eigh(S)
        A = A_np[:,:rank]
    else:
        raise ValueError('Unknown init option ("%s")' % ainit)
    # ------- initialize R and Z ---------------------------------------------
    R = _updateR(X, A, lmbdaR)
    Z = _updateZ(A, P, lmbdaV)
    #  ------ compute factorization ------------------------------------------
    fit = fitchange = fitold = f = 0
    exectimes = []
    for itr in range(maxIter):
        tic = time.time()
        fitold = fit

        A = _updateA(X, A, R, P, Z, lmbdaA)
        R = _updateR(X, A, lmbdaR)
        Z = _updateZ(A, P, lmbdaV)


        # compute fit value
        if compute_fit:
            fit = _compute_fit(X, A, R, P, Z, lmbdaA, lmbdaR, lmbdaV)
        else:
            fit = itr

        fitchange = abs(fitold - fit)
        toc = time.time()
        exectimes.append(toc - tic)

        _log.info('[%3d] fit: %0.5f | delta: %7.1e | secs: %.5f' % (
            itr, fit, fitchange, exectimes[-1]
        ))
        if itr > 0 and fitchange < conv:
            break
    return A, R, f, itr + 1, array(exectimes)


# ------------------ Update A ------------------------------------------------
def _updateA(X, A, R, P, Z, lmbdaA):
    """Update step for A"""
    _log.debug('Updating A')
    n, rank = A.shape
    F = torch.zeros((n, rank),dtype=A.dtype)
    E = torch.zeros((rank, rank),dtype=A.dtype)

    AtA = torch.mm(A.T, A)
    for i in range(len(X)):
        F += torch.sparse.mm(X[i], torch.mm(A,R[i].t()).float()) + torch.sparse.mm(X[i].t(), torch.mm(A, R[i]).float())
        E += torch.mm(R[i], torch.mm(AtA, R[i].T)) + torch.mm(R[i].T, torch.mm(AtA, R[i]))

    # regularization
    I = lmbdaA * torch.eye(rank, dtype= A.dtype)

    # attributes
    for i in range(len(Z)):
        F += torch.dot(P[i],Z[i].T)
        E += torch.dot(Z[i], Z[i].T)
    # finally compute update for A
    A = torch.linalg.solve(I + E.T, F.T).t()
    #_log.debug('Updated A lambda_A:%f, dtype:%s' % (lmbdaA, A.dtype))
    return A



# ------------------ Update R ------------------------------------------------
def _updateR(X, A, lmbdaR):
    """Update step for R (SVD)"""
    rank = A.shape[1]
    U, S, Vt = torch.linalg.svd(A)
    m, n = A.shape
    U = U[:, :min(m, n)]
    Vt = Vt[:min(m, n), :]
    Shat = torch.kron(S, S)
    Shat = (Shat / (Shat ** 2 + lmbdaR)).reshape(rank, rank)
    R = []

    for i in range(len(X)):
        Shat = Shat.to(torch.float64)
        U = U.to(torch.float64)
        X_i = X[i].to(torch.float64)
        Rn = Shat * torch.mm(U.T, torch.mm(X_i, U))
        Rn = torch.mm(Vt.T, torch.mm(Rn, Vt))
        R.append(Rn)

    return R


# ------------------ Update Z ------------------------------------------------
def _updateZ(A, P, lmbdaZ):
    Z = []
    if len(P) == 0:
        return Z

    pinvAt = torch.inverse(torch.mm(A.T, A) + lmbdaZ * torch.eye(A.shape[1], dtype=A.dtype))
    pinvAt = torch.mm(pinvAt, A.T).T

    for i in range(len(P)):
        if isinstance(P[i], torch.sparse.Tensor):
            Zn = torch.sparse.mm(P[i].coalesce().T(), pinvAt).T()
        else:
            Zn = torch.mm(pinvAt.T, P[i])
        Z.append(Zn)

    return Z


def _compute_fit(X, A, R, P, Z, lmbdaA, lmbdaR, lmbdaZ):
    """Compute fit for full slices"""
    f = 0
    # Precompute norms of X
    normX = [torch.norm(M) for M in X]
    sumNorm = sum(normX)
    for i in range(len(X)):
        ARAt = torch.mm(A, torch.mm(R[i], A.T))
        f += torch.norm(X[i].to_dense() - ARAt, p='fro') ** 2

    return 1 - f / sumNorm

