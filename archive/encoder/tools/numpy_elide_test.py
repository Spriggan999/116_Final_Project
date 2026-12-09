import numpy as np, sys
def f():
    a = np.ones((240, 320), np.float64) * 5
    b = np.ones((240, 320), np.float32)
    c = a - b
    return a.max(), c.max()
print(sys.version.split()[0], np.__version__, f(), '(expected (5.0, 4.0))')
