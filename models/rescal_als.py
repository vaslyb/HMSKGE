import logging
import time
import numpy as np
import torch
from torch.linalg import svd
from numpy import array, prod

class RESCAL_ALS():
    def __init__(self, X, rank, **kwargs):

        self.__version__ = "0.4"
        self.__all__ = ['als']
        self.data = X
        self._DEF_MAXITER =  kwargs.pop('maxIter', 500)
        self._DEF_INIT = kwargs.pop('init', 'nvecs')
        self._DEF_CONV = kwargs.pop('conv', 1e-4)
        self.lmbdaA = kwargs.pop('lambda_A', 0)
        self.lmbdaR = kwargs.pop('lambda_R', 0)
        self.lmbdaV = kwargs.pop('lambda_V', 0)
        self._DEF_ATTR =  kwargs.pop('attr',[])
        self._DEF_NO_FIT = 1e9
        self._DEF_FIT_METHOD = kwargs.pop('compute_fit',None)
        self._log = logging.getLogger('RESCAL')
        self.dtype = kwargs.pop('dtype', torch.float)
        self.dim = rank

    def als(self):

        # ------------ init options ----------------------------------------------
        X = self.data
        ainit = self._DEF_INIT
        maxIter = self._DEF_MAXITER
        conv = self._DEF_CONV
        lmbdaA = self.lmbdaA
        lmbdaR = self.lmbdaR
        lmbdaV = self.lmbdaV
        compute_fit = self._DEF_FIT_METHOD
        P = self._DEF_ATTR
        dtype = self.dtype
        rank = self.dim

        # ------------- check input ----------------------------------------------

        if compute_fit is None:
            if prod(X[0].shape) * len(X) > self._DEF_NO_FIT:
                self._log.warn('For large tensors automatic computation of fit is disabled by default\nTo compute the fit, call rescal_als with "compute_fit=True" ')
                compute_fit = False
            else:
                compute_fit = True

    
        sz = X[0].shape
        n = sz[0]
        k = len(X)
        self._log.debug(
            '[Config] rank: %d | maxIter: %d | conv: %7.1e | lmbda: %7.1e' %
            (rank, maxIter, conv, lmbdaA)
        )
        self._log.debug('[Config] dtype: %s / %s' % (dtype, X[0].dtype))

        # Initialize A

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
        R = self._updateR(X, A, lmbdaR)
        Z = self._updateZ(A, P, lmbdaV)
        #  ------ compute factorization ------------------------------------------
        fit = fitchange = fitold = f = 0
        exectimes = []
        for itr in range(maxIter):
            tic = time.time()
            fitold = fit
            A = self._updateA(X, A, R, P, Z, lmbdaA)
            R = self._updateR(X, A, lmbdaR)
            Z = self._updateZ(A, P, lmbdaV)

            # compute fit value
            if compute_fit:
                fit = self._compute_fit(X, A, R)
            else:
                fit = itr

            fitchange = abs(fitold - fit)
            toc = time.time()
            exectimes.append(toc - tic)

            self._log.info('[%3d] fit: %0.5f | delta: %7.1e | secs: %.5f' % (
                itr, fit, fitchange, exectimes[-1]
            ))
            if itr > 0 and fitchange < conv:
                break
        return A, R


    def _updateA(self, X, A, R, P, Z, lmbdaA):
        """Update step for A"""
        self._log.debug('Updating A')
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

        return A
    
    def _updateR(self, X, A, lmbdaR):
        """Update step for R (SVD)"""
        rank = A.shape[1]
        U, S, Vt = svd(A)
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
            Rn = torch.mm(Vt.T.float(), torch.mm(Rn.float(), Vt.float()).float())
            R.append(Rn)

        return R
    
    def _updateZ(self, A, P, lmbdaZ):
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
    def _compute_fit(self, X, A, R):
        """Compute fit for full slices"""
        f = 0
        # Precompute norms of X
        normX = [torch.norm(M) for M in X]
        sumNorm = sum(normX)
        for i in range(len(X)):
            ARAt = torch.mm(A, torch.mm(R[i], A.T))
            f += torch.norm(X[i].to_dense() - ARAt, p='fro') ** 2

        return 1 - f / sumNorm

if __name__ == "__main__":
    rescal = RESCAL_ALS()
