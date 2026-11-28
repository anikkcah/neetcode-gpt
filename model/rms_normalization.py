import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        # Normalize x, then scale by gamma
        # Return result rounded to 4 decimal places as a list

        x = np.array(x)

        gamma = np.array(gamma)

        rms_x = np.sqrt(sum([math.pow(xi,2) for xi in x])/len(x)+eps)

        output = []

        for i in range(0, len(x)):

            xi_hat = x/rms_x #normalizing

            output.append(gamma[i]*xi_hat[i])

        return np.round(output,4)
