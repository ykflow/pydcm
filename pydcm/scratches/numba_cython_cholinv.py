from numba.extending import get_cython_function_address
from numba import vectorize, njit
import ctypes
import numpy as np

_PTR  = ctypes.POINTER

_dble = ctypes.c_double
_char = ctypes.c_char
_int  = ctypes.c_int
_long = ctypes.c_long


# _ptr_select = ctypes.c_voidp
_ptr_dble = _PTR(_dble)
_ptr_char = _PTR(_char)
_ptr_int  = _PTR(_int)
_ptr_c_long = _PTR(_long)


# subroutine dpptri	(
# character 	UPLO,
# integer 	N,
# double precision, dimension( * ) 	AP,
# integer 	INFO
# )
# bind to the real space variant of the function
addr = get_cython_function_address('scipy.linalg.cython_lapack', 'dpptri')
functype = ctypes.CFUNCTYPE( None,
                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p)

dpptri_fn = functype(addr)

_ORD_UPLO = ord('L')
# @njit
def numba_dpptri(x):
    UPLO = np.array([ord('L')], dtype=np.int32)
    print(UPLO.ctypes)
    _, _N = x.shape
    N = np.array(_N, dtype=np.int32)
    AP = x     # in & out
    INFO = np.empty(1, dtype=np.int32)

    def check_info(info):
        print(info[0])
        if info[0] != 0:
            raise RuntimeError("INFO indicates problem")

    dpptri_fn(UPLO.ctypes,
              N.ctypes.data,
              AP.ctypes.data_as(ctypes.c_double).ctypes,
              INFO.ctypes)
    check_info(INFO)
    return AP

# Default example from https://www.wolframalpha.com/input/?i=schur%20decomposition
a = np.eye(3,  dtype=np.float64, order='F') # NOTE F order

AP = numba_dpptri(np.copy(a)) # input is written to so copy on way in
