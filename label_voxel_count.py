import numpy as np
unique, counts = np.unique(lab, return_counts=True)
print(dict(zip([int(u) for u in unique], [int(c) for c in counts])))