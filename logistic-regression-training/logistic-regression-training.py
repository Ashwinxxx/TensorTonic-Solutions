
import numpy as np

def _sigmoid(z):
    z = np.asarray(z, dtype=float)
    result = np.empty_like(z)

    positive = z >= 0

    result[positive] = 1 / (1 + np.exp(-z[positive]))

    exp_z = np.exp(z[~positive])
    result[~positive] = exp_z / (1 + exp_z)

    return result


def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float, steps: int):

    N, D = X.shape

    w = np.zeros(D)
    b = 0.0

    for _ in range(steps):

        # Forward propagation
        z = X @ w + b
        p = _sigmoid(z)

        # Gradients
        error = p - y

        dw = (X.T @ error) / N
        db = np.sum(error) / N

        # Gradient descent
        w -= lr * dw
        b -= lr * db

    return w, float(b)

