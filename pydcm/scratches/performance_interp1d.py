from scipy.interpolate import interp1d
import numpy as np
from time import time


x = [1/12, 0.5, 1,  3,  5,  7,  10, 15, 20, 30]
y = [50,   40,  50, 40, 5,  7,  10, 11, 12, 11]

M = 1000
start = time()
for i in range(M):
    f = interp1d(x, y, fill_value="extrapolate", kind='cubic')
    x_new = np.linspace(0, 31, 3000*100)
    x_new[1000:10000] = np.nan
    f(x_new)
end = time()
print((end-start))
print((end-start)/M)
