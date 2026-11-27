import math
import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], gamma: NDArray[np.float64], beta: NDArray[np.float64]) -> NDArray[np.float64]:
        # x: 1D feature vector
        # gamma: 1D scale parameter (same length as x)
        # beta: 1D shift parameter (same length as x)
        # eps = 1e-5
        # Normalize: x_hat = (x - mean) / sqrt(var + eps)
        # Scale and shift: out = gamma * x_hat + beta
        # return np.round(your_answer, 5)

        eps = math.pow(10,-5)

        mean = sum(x)/len(x)
        var = sum((xi - mean) ** 2 for xi in x) / len(x)

        x_hat = []

        out = []

        for i in range(0,len(x)):

            x_hat.append(( x[i] - mean ) / math.sqrt(var + eps))

            out.append(gamma[i] * x_hat[i] + beta[i])

        return np.round(out,5)







        pass
