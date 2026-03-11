import numpy as np
print("min/max:", float(np.min(data)), float(np.max(data)))
print("p1/p50/p99:", np.percentile(data, [1, 50, 99]))