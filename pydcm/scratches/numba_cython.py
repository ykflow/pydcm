from numba.extending import get_cython_function_address
from numba import vectorize, njit
import ctypes
import numpy as np

_PTR  = ctypes.POINTER

_dble = ctypes.c_double
_char = ctypes.c_char
_int  = ctypes.c_int

_ptr_select = ctypes.c_voidp
_ptr_dble = _PTR(_dble)
_ptr_char = _PTR(_char)
_ptr_int  = _PTR(_int)


# signature is:
# void zgees(
#  char *jobvs,
#  char *sort,
#  zselect1 *select,
#  int *n,
#  z *a,
#  int *lda,
#  int *sdim,
#  z *w,
#  z *vs,
#  int *ldvs,
#  z *work,
#  int *lwork,
#  d *rwork,
#  bint *bwork,
#  int *info
# )
# bind to the real space variant of the function
addr = get_cython_function_address('scipy.linalg.cython_lapack', 'zgees')
functype = ctypes.CFUNCTYPE(None,
                            _ptr_int, # JOBVS
                            _ptr_int, # SORT
                            _ptr_dble, # SELECT
                            _ptr_int, # N
                            _ptr_dble, # A
                            _ptr_int, # LDA
                            _ptr_int, # SDIM
                            _ptr_dble, # W
                            _ptr_dble, # VS
                            _ptr_int, # LDVS
                            _ptr_dble, # WORK
                            _ptr_int, # LWORK
                            _ptr_dble, # RWORK
                            _ptr_int, # BWORK
                            _ptr_int, # INFO
                            )
zgees_fn = functype(addr)

_ORD_JOBVS = ord('V')
_ORD_SORT = ord('N')

@njit
def numba_zgees(x):
    JOBVS = np.array([_ORD_JOBVS], np.int32)
    SORT = np.array([_ORD_SORT], np.int32)
    SELECT = np.empty(1, np.float64)
    _M, _N = x.shape
    N = np.array(_N, np.int32)
    A = x     # in & out
    LDA = np.array(_N, np.int32)
    SDIM = np.empty(1, np.int32) # out
    W = np.empty(_N, dtype=np.complex128) #out
    VS = np.empty((_N, _N), dtype=np.complex128) #out
    LDVS = np.array(_N, np.int32)
    WORK = np.empty((1,), dtype=np.complex128) #out
    LWORK = np.array(-1, dtype=np.int32)
    RWORK = np.empty(_N, dtype=np.float64)
    BWORK = np.empty(_N, dtype=np.int32)
    INFO = np.empty(1, dtype=np.int32)

    def check_info(info):
        if info[0] != 0:
            raise RuntimeError("INFO indicates problem")

    zgees_fn(JOBVS.ctypes,
             SORT.ctypes,
             SELECT.ctypes,
             N.ctypes,
             A.view(np.float64).ctypes,
             LDA.ctypes,
             SDIM.ctypes,
             W.view(np.float64).ctypes,
             VS.view(np.float64).ctypes,
             LDVS.ctypes,
             WORK.view(np.float64).ctypes,
             LWORK.ctypes,
             RWORK.ctypes,
             BWORK.ctypes,
             INFO.ctypes)
    check_info(INFO)
    print("Calculated workspace size as", WORK[0])
    WS_SIZE = np.int32(WORK[0].real)
    LWORK = np.array(WS_SIZE, np.int32)
    WORK = np.empty(WS_SIZE, dtype=np.complex128)
    zgees_fn(JOBVS.ctypes,
             SORT.ctypes,
             SELECT.ctypes,
             N.ctypes,
             A.view(np.float64).ctypes,
             LDA.ctypes,
             SDIM.ctypes,
             W.view(np.float64).ctypes,
             VS.view(np.float64).ctypes,
             LDVS.ctypes,
             WORK.view(np.float64).ctypes,
             LWORK.ctypes,
             RWORK.ctypes,
             BWORK.ctypes,
             INFO.ctypes)
    check_info(INFO)
    return A, VS.T # .T the schur vectors, Fortran vs C order

# Default example from https://www.wolframalpha.com/input/?i=schur%20decomposition
a = np.array([[5.4, 4, 7.7],[3.5, -0.7, 2.8],[-3.2, 5.1, 0.8]],
             dtype=np.complex128, order='F') # NOTE F order

A, VS = numba_zgees(np.copy(a)) # input is written to so copy on way in
print(A.real)
print(VS.real)

# recovery of original from Schur form Z*T*(Z**H).
print(np.allclose(a, np.dot(np.dot(VS, A), VS.conj().T).real))

# check Schur form spectrum against spectrum of input
w, _ = np.linalg.eig(a)
print(np.allclose(np.sort((w.real)), np.sort(np.diag(A).real)))