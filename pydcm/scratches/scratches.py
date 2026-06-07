from scipy.linalg.lapack import dtrtri
import numpy as np
from numba import jit, njit, types
from numba.extending import overload, register_jitable, overload_method
from numba.core.errors import TypingError


@overload(dtrtri)
def jit_inverse(A: np.array):
    invA, message = dtrtri(A)
    if message != 0:
        raise TypingError('INVERSE FAILED')
    return invA


@njit
def inv(A):
    return dtrtri(A)







