import numpy as np
from numba import typeof

type_array_1d = typeof(np.array([], dtype=np.float64))
type_array_2d = typeof(np.array([[]], dtype=np.float64))
type_array_3d = typeof(np.array([[[]]], dtype=np.float64))
type_int = typeof(1)
type_float64 = typeof(1.234567890)
type_bool = typeof(True)
type_none = typeof(None)
# type_list_array = typeof(np.array([np.array([[1.]]), np.array([[1.], [[2.]]])]))

