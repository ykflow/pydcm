# -*- coding: utf-8 -*-
"""
Created on Fri Apr 30 09:36:30 2021

@author: Yonas Khanna
"""
#%%
### IMPORTS
import numpy as np
from numpy.linalg import cholesky
from numba import jit

#%%
@jit(nopython=True, cache=True)
def random_normal(n):
    """Generate n random normal deviates."""
    
    u1 = np.random.random(n)
    u2 = np.random.random(n)
    r_squared = -2*np.log(u1)
    r = np.sqrt(r_squared)
    theta = 2*np.pi*u2
    x = r*np.cos(theta)
    z = np.empty(n, dtype=np.float64)
    z = x
    
    return z[:n]

@jit(nopython=True, cache=True)
def random_multivariate_normal(mu, sigma, n=1):
    """Generate n samples from multivarate normal with mean mu and covariance sigma."""
    if np.abs(sigma.sum())>0: 
        A = cholesky(sigma)
    else :
        A = sigma
    p = len(mu)

    zs = np.zeros((n, p), dtype=np.float64)
    for i in range(n):
        z = random_normal(p)
        zs[i] = mu + A @ z
    return zs
