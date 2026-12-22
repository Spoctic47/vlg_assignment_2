#PCA code
import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    # Standardize
    X = (data - data.mean(axis=0)) / data.std(axis=0)

    # Covariance and eigendecomposition
    cov = np.atleast_2d(np.cov(X, rowvar=False))
    _, V = np.linalg.eigh(cov)

    # Select top k eigenvectors in descending order
    components = V[:, ::-1][:, :k].copy()

    # Apply sign convention
    for v in components.T:
        if v[np.argmax(np.abs(v) > 1e-10)] < 0:
            v *= -1

    return np.round(components, 4)


#SVD code
import numpy as np

def svd_2x2(A: np.ndarray) -> tuple:
    A = np.asarray(A, dtype=float)

    eigenvalues, V = np.linalg.eigh(A.T @ A)
    V = V[:, np.argsort(eigenvalues)[::-1]]

    AV = A @ V
    s = np.linalg.norm(AV, axis=0)

    if s[0] == 0:
        return np.eye(2), np.zeros(2), np.eye(2)

    u1 = AV[:, 0] / s[0]
    u2 = np.array([-u1[1], u1[0]])

    if u2 @ AV[:, 1] < 0:
        u2 = -u2

    U = np.column_stack((u1, u2))

    return U, s, V.T

#batchnorm code 
import torch

def batchnorm2d(x, gamma, beta, eps=1e-5):
    # Compute per-channel mean and variance
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    var = x.var(dim=(0, 2, 3), unbiased=False, keepdim=True)

    # Normalize the input
    x_hat = (x - mean) / torch.sqrt(var + eps)

    # Reshape gamma and beta for broadcasting
    gamma = gamma.reshape(1, -1, 1, 1)
    beta = beta.reshape(1, -1, 1, 1)

    # Scale and shift
    y = gamma * x_hat + beta

    return y

#backprop code
import numpy as np

def bn_backward(X, gamma, dY, eps=1e-5):
    std = np.sqrt(X.var(axis=0) + eps)
    X_hat = (X - X.mean(axis=0)) / std

    dbeta = dY.sum(axis=0)
    dgamma = (dY * X_hat).sum(axis=0)

    dX = (gamma / std) * (
        dY - dY.mean(axis=0)
        - X_hat * (dY * X_hat).mean(axis=0)
    )

    return dX, dgamma, dbeta

#layernorm code
import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # Compute mean and population variance
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)

    # Normalize the input
    x_hat = (x - mean) / torch.sqrt(var + eps)

    # Apply learnable affine transformation
    y = gamma * x_hat + beta

    return y

#dropout code
import numpy as np

class DropoutLayer:
    def __init__(self, p: float):
        if not 0 <= p < 1:
            raise ValueError("Dropout probability must be in [0, 1).")

        self.p = p
        self.mask = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if not training:
            return x

        self.mask = np.random.binomial(1, 1 - self.p, x.shape)

        return x * self.mask / (1 - self.p)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        if self.mask is None:
            raise ValueError("No training forward pass has been performed.")

        return grad * self.mask / (1 - self.p)

#prelu code
import numpy as np

def prelu_forward(x: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)


def prelu_backward(x: np.ndarray, alpha: float, grad_output: np.ndarray) -> tuple[np.ndarray, float]:

    # Gradient with respect to input
    grad_x = grad_output * np.where(x > 0, 1.0, alpha)

    # Gradient with respect to alpha
    grad_alpha = np.sum(np.where(x <= 0, grad_output * x, 0.0))

    return grad_x, float(grad_alpha)

#sgd update code(tf was this btw?)
import torch

def sgd_step(w, grad, lr):
    return w-grad*lr


#sgd with momentum update code
import torch

def momentum_step(w, grad, v, lr, mu):
    v_new=mu*v+grad
    w_new=w-lr*v_new
    return (w_new,v_new)

#rmsprop update code(why was the convenion so bad for this one?)
import math

def rmsprop_update(params: list[float], grads: list[float], cache: list[float],
                   lr: float = 0.01, beta: float = 0.9,
                   epsilon: float = 1e-8) -> tuple[list[float], list[float]]:

    updated_params = []
    updated_cache = []

    for p, g, v in zip(params, grads, cache):

        v_new = beta * v + (1 - beta) * g**2

        p_new = p - lr * g / (math.sqrt(v_new) + epsilon)

        updated_cache.append(v_new)
        updated_params.append(p_new)

    return updated_params, updated_cache

#Adam update code
import numpy as np

def adam_optimizer(parameter, grad, m, v, t, learning_rate=0.001,
                   beta1=0.9, beta2=0.999, epsilon=1e-8):

    # Convert inputs to NumPy arrays
    parameter = np.asarray(parameter, dtype=float)
    grad = np.asarray(grad, dtype=float)
    m = np.asarray(m, dtype=float)
    v = np.asarray(v, dtype=float)

    # Update first moment
    m = beta1 * m + (1 - beta1) * grad

    # Update second moment
    v = beta2 * v + (1 - beta2) * grad**2

    # Bias correction
    m_hat = m / (1 - beta1**t)
    v_hat = v / (1 - beta2**t)

    # Update parameter
    parameter = parameter - learning_rate * m_hat / (
        np.sqrt(v_hat) + epsilon
    )

    return np.round(parameter, 5), np.round(m, 5), np.round(v, 5)

#muon optimizer code(ye konsa optimizer hai?*insert confused pikachu meme here*)
import numpy as np

def newtonschulz5(G: np.ndarray, steps=5, eps=1e-7) -> np.ndarray:
    a, b, c = 3.4445, -4.7750, 2.0315

    # Transpose tall matrices
    transposed = G.shape[0] > G.shape[1]
    X = G.T if transposed else G

    # Normalize using Frobenius norm
    X = X / (np.linalg.norm(X, ord="fro") + eps)

    # Newton-Schulz quintic iteration
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X

    # Restore original shape
    return X.T if transposed else X


def muon_update(theta: np.ndarray, grad: np.ndarray,
                B_prev: np.ndarray, mu: float, lr: float) -> tuple:

    # Step 1: Update momentum
    B_new = mu * B_prev + grad

    # Step 2: Orthogonalize momentum
    O = newtonschulz5(B_new)

    # Step 3: Update parameters
    theta_new = theta - lr * O

    return theta_new, B_new, O