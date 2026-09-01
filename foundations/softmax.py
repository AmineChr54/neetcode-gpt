import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        m = np.max(z)
        z_e = np.array([np.exp(z_c - m) for z_c in z])
        s = np.sum(z_e)
        return np.array([round(z_c/s,4) for z_c in z_e])
