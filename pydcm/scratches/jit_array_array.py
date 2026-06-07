from numba import jit, typeof
from numba.typed import List
import numpy as np

@jit(nopython=True)
def multiply(A, B, n):
    a = List()
    for i in range(n):
        a.append(A[i] @ B[i])
    return a

A = List()
B = List()
for x in [A, B]:
    x.append(np.eye(3, dtype=np.float64))
    x.append(np.eye(4, dtype=np.float64))

n = len(A)
print(multiply(A, B, n))