"""Operator models used by the solver, the paper experiments, and the benchmarks.

The module provides:

* :class:`nn_F` -- a fully connected neural network with tanh, sigmoid or linear
  activation, used as a general real-analytic operator ``F``;
* :class:`payoff_F` -- the gradient operator of a finite normal-form game whose
  payoff tensor has low CP (canonical polyadic) rank;
* :class:`grad_F` -- a selector for the classical gradient-field benchmark
  problems, exposing ``fun``, ``grad`` and ``hess``.

The random operators expose ``value(x)`` and ``value_Jaco(x)``. The latter
returns ``(F(x), JF(x))``, where ``F`` has shape ``(N,)`` and ``JF`` has shape
``(N, N)``, with ``N = x.size``.  The solver's derivative-free mode
(``jac=False`` or ``jac=None``) evaluates ``value(x)``.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import rosen, rosen_der, rosen_hess

# The neural network uses the rescaled Xavier normal initialization: weights
# have standard deviation sqrt(2/(fan_in+fan_out)), which keeps tanh units out of
# saturation; biases are drawn from N(0, 1e-2**2).


def _WEIGHT_INIT_SCALE(fan_in, fan_out):
    return 1 / np.sqrt((fan_in + fan_out) / 2)


_BIAS_INIT_SCALE = 1e-2

# Activation functions and their derivatives, in the order of the ``activation``
# parameter: 0 = tanh, 1 = sigmoid, 2 = linear.
ACTIVATIONS = (np.tanh, lambda x: 1 / (1 + np.exp(-x)), lambda x: x)
ACTIVATION_GRADIENTS = (lambda h: 1 - h**2, lambda h: h *
                        (1 - h), lambda h: np.ones_like(h))


class nn_F:
    """Fully connected neural network used as a random operator ``F``.

    Parameters
    ----------
    seed : int
        Seed of the random parameter draw.
    layer_widths : sequence of int
        Layer widths ``[dim, *hidden_layers, dim]`` of the network.
    activation : int
        ``0`` tanh, ``1`` sigmoid, ``2`` linear.

    Notes
    -----
    Weights use the rescaled Xavier normal distribution, with standard deviation
    ``1 / sqrt((fan_in + fan_out) / 2)``, so the tanh activations stay out of
    saturation and the resulting operator is highly nonlinear.  Biases are
    drawn from ``N(0, 1e-2**2)``.  The model represents a general real-analytic
    operator and can be used on any product of simplices with flat dimension
    ``dim = sum(dims)``; ``Delta_n^m`` is the uniform special case.

    Attributes
    ----------
    ws : list of ndarray
        Weight matrices ``W_l`` of shape ``(width[l+1], width[l])``.
    bs : list of ndarray
        Bias vectors ``b_l`` of shape ``(width[l+1],)``.
    activation, grad_activation : callable
        Activation ``sigma`` and its derivative ``sigma'``.
    """

    def __init__(self, seed, layer_widths, activation):
        np.random.seed(seed)
        widths = list(layer_widths)
        self.ws = [
            np.random.normal(loc=0.0,
                             scale=_WEIGHT_INIT_SCALE(widths[i], widths[i + 1]),
                             size=(widths[i + 1], widths[i]))
            for i in range(len(widths) - 1)
        ]
        self.bs = [
            np.random.normal(loc=0.0, scale=_BIAS_INIT_SCALE, size=widths[i + 1])
            for i in range(len(widths) - 1)
        ]
        self.activation = ACTIVATIONS[activation]
        self.grad_activation = ACTIVATION_GRADIENTS[activation]

    def value(self, x):
        """Evaluate ``F(x)``; the result has the shape of ``x``."""
        shape = x.shape
        hidden = x.ravel()
        for weight, bias in zip(self.ws, self.bs):
            hidden = self.activation(np.dot(weight, hidden) + bias)
        return hidden.reshape(shape)

    def value_Jaco(self, x):
        """Return ``F(x)`` and its Jacobian.

        Both are flat: ``F`` has shape ``(N,)`` and the Jacobian ``(N, N)``,
        with ``N = x.size``.
        """
        hidden = x.ravel()
        forward_cache = [hidden]
        for weight, bias in zip(self.ws, self.bs):
            hidden = self.activation(np.dot(weight, hidden) + bias)
            forward_cache.append(hidden)
        jacobian = self.grad_activation(forward_cache[-1])[:, None] * self.ws[-1]
        for i in reversed(range(len(self.ws) - 1)):
            jacobian *= self.grad_activation(forward_cache[i + 1])[None, :]
            jacobian = np.dot(jacobian, self.ws[i])
        return hidden, jacobian


class payoff_F:
    """Gradient operator of a finite normal-form game with a low-rank CP payoff.

    For ``m`` players, where player ``i`` has ``n_i`` actions, the payoff
    function of player ``i`` is

        f_i(pi) = sum_{r=1}^{R} prod_{j=1}^{m} (U_{r,i,j} pi_j),

    with ``pi_j`` in ``Delta_{n_j}``, and the operator is the gradient of the
    payoff, ``F_i(pi) = grad_{pi_i} f_i(pi)``.

    Parameters
    ----------
    seed : int
        Seed of the random payoff draw.
    dims : sequence of int
        Numbers of actions of the players, ``(n_1, ..., n_m)``.
    r : int
        CP rank ``R`` of the payoff tensor.

    Notes
    -----
    When all players have the same number of actions, the original optimized
    ``(R, m, n, m)`` layout and the original vectorized :meth:`value` and
    :meth:`value_Jaco` are used.  When the players have different numbers of
    actions, a flat ``(R, m, N)`` layout with per-block matmuls is used.
    """

    def __init__(self, seed, dims, r):
        self.dims = np.asarray(dims, dtype=np.intp)
        self.m = self.dims.size
        self.size = self.dims.sum()
        self.offsets = np.concatenate(([0], np.cumsum(self.dims)))
        uniform = (self.dims == self.dims[0]).all()
        np.random.seed(seed)
        if uniform:
            self.n = self.dims[0]
            self.payoff = np.random.normal(loc=1.0, scale=1 / np.sqrt(self.m),
                                           size=(r, self.m, self.n, self.m))
            self.payoff_T = self.payoff.transpose(0, 1, 3, 2)
            self.U_ii = self.payoff.diagonal(axis1=1, axis2=3).transpose(0, 2, 1)
            self.U_ii_T = np.ascontiguousarray(self.U_ii.transpose(1, 2, 0))
            self.pf = np.ascontiguousarray(self.payoff.transpose(3, 0, 1, 2))
            self._idx_m = np.arange(self.m)
            self._cT = np.empty((self.m, r, self.m))
            self._W = np.empty((r, self.m * self.n))
            self._W3 = self._W.reshape(r, self.m, self.n)
            self._J = np.empty((self.m, self.n, self.m * self.n))
            self._cT_block = max(1, min(self.m, (1 << 21) // (8 * r * self.m)))
        else:
            self.n = self.dims.max()
            self.U = np.random.normal(loc=1.0, scale=1 / np.sqrt(self.m),
                                      size=(r, self.m, self.size))
            self._idx = np.arange(self.m)
            self._slices = list(zip(self.offsets[:-1], self.offsets[1:]))
            self._block_id = np.repeat(np.arange(self.m), self.dims)
            self._starts = self.offsets[:-1]
            self._idx_N = np.arange(self.size)
            self._U_self = self.U[:, self._block_id, self._idx_N]
            self._Upi = np.empty_like(self.U)
            self._contracted = np.empty((r, self.m, self.m))
            self._scaled = np.empty((r, self.m, self.m))
            self._J = np.empty((self.size, self.size))
        self.value = self._uniform_value if uniform else self._flat_value
        self.value_Jaco = self._uniform_value_Jaco if uniform else self._flat_value_Jaco

    def _flat_value(self, pi):
        """Ragged case with the flat (R, m, N) layout, value only."""
        Upi = np.multiply(self.U, pi, out=self._Upi)
        contracted = np.add.reduceat(Upi, self._starts, axis=2, out=self._contracted)
        product = np.prod(contracted, axis=2)
        diagonal = contracted[:, self._idx, self._idx]
        factor = product / diagonal
        value = (factor[:, self._block_id] * self._U_self).sum(axis=0)
        return value

    def _flat_value_Jaco(self, pi):
        """Ragged case with the flat (R, m, N) layout."""
        Upi = np.multiply(self.U, pi, out=self._Upi)
        contracted = np.add.reduceat(Upi, self._starts, axis=2, out=self._contracted)
        product = np.prod(contracted, axis=2)
        diagonal = contracted[:, self._idx, self._idx]
        factor = product / diagonal
        values = (factor[:, self._block_id] * self._U_self).sum(axis=0)
        scaled = self._scaled
        np.divide(product[:, :, None], diagonal[:, :, None] * contracted, out=scaled)
        scaled[:, self._idx, self._idx] = 0.0
        jacobian = self._J
        for i, (start, stop) in enumerate(self._slices):
            scaled_i = scaled[:, i, :][:, self._block_id]
            weighted = self.U[:, i, :] * scaled_i
            jacobian[start:stop] = self.U[:, i, start:stop].T @ weighted
        return values, jacobian

    def _uniform_value(self, pi):
        """Uniform case with the (R, m, m, n) layout, value only."""
        pi = pi.reshape(self.m, self.n)
        contracted = np.matmul(self.payoff_T, pi[..., None])[..., 0]
        product = np.prod(contracted, axis=1)
        diagonal = contracted.diagonal(axis1=1, axis2=2)
        values = np.einsum("ri,rip->ip", product / diagonal, self.U_ii)
        return values.ravel()

    def _uniform_value_Jaco(self, pi):
        """Uniform case with the (R, m, m, n) layout."""
        pi = pi.reshape(self.m, self.n)
        contracted = np.matmul(self.payoff_T, pi[..., None])[..., 0]
        product = np.prod(contracted, axis=1)
        diagonal = contracted.diagonal(axis1=1, axis2=2)
        values = np.einsum("ri,rip->ip", product / diagonal, self.U_ii)
        scaled = self._cT
        for start in range(0, self.m, self._cT_block):
            stop = min(start + self._cT_block, self.m)
            np.divide(
                product[:, start:stop].T[..., None],
                np.einsum("ri,rji->irj", diagonal[:, start:stop],
                          contracted[:, :, start:stop]), out=scaled[start:stop])
        scaled[self._idx_m, :, self._idx_m] = 0
        weight, blocks = self._W, self._W3
        jacobian, permuted, diagonal_t = self._J, self.pf, self.U_ii_T
        for i in range(self.m):
            np.einsum("rjq,rj->rjq", permuted[i], scaled[i], out=blocks)
            np.matmul(diagonal_t[i], weight, out=jacobian[i])
        return values.ravel(), jacobian.reshape(self.size, self.size)


MINIMIZATION_PROBLEMS = ("rosenbrock", "dixon_price", "zakharov", "quadratic",
                         "styblinski_tang", "rastrigin")


def dixon_price(z):
    i = np.arange(2, z.size + 1)
    return (z[0] - 1)**2 + np.sum(i * (2 * z[1:]**2 - z[:-1])**2)


def dixon_price_der(z):
    n = z.size
    i = np.arange(2, n + 1)
    residual = 2 * z[1:]**2 - z[:-1]
    gradient = np.zeros(n)
    gradient[0] += 2 * (z[0] - 1)
    gradient[1:] += i * 2 * residual * 4 * z[1:]
    gradient[:-1] += i * 2 * residual * (-1)
    return gradient


def dixon_price_hess(z):
    n = z.size
    i = np.arange(2, n + 1)
    residual = 2 * z[1:]**2 - z[:-1]
    hessian = np.zeros((n, n))
    hessian[0, 0] = 2.0
    hessian[1:, 1:] += np.diag(i * (8 * residual + 32 * z[1:]**2))
    for index in range(n - 1):
        value = -8 * i[index] * z[index + 1]
        hessian[index, index + 1] += value
        hessian[index + 1, index] += value
    return hessian


def zakharov(z):
    k = 0.5 * np.arange(1, z.size + 1)
    s = np.sum(k * z)
    return np.sum(z**2) + s**2 + s**4


def zakharov_der(z):
    k = 0.5 * np.arange(1, z.size + 1)
    s = np.sum(k * z)
    return 2 * z + (2 * s + 4 * s**3) * k


def zakharov_hess(z):
    n = z.size
    k = 0.5 * np.arange(1, n + 1)
    s = np.sum(k * z)
    return 2 * np.eye(n) + (2 + 12 * s**2) * np.outer(k, k)


class grad_F:
    """Gradient-field model selected from the classical benchmark problems.

    Parameters
    ----------
    name : str
        One of ``rosenbrock``, ``dixon_price``, ``zakharov``, ``quadratic``,
        ``styblinski_tang`` or ``rastrigin``.
    size : int
        Flat dimension ``sum(dims)`` of the product of simplices.
    """

    def __init__(self, name, size):
        self.name = name
        if name == "rosenbrock":
            self.fun, self.grad, self.hess = rosen, rosen_der, rosen_hess
        elif name == "dixon_price":
            self.fun, self.grad, self.hess = dixon_price, dixon_price_der, dixon_price_hess
        elif name == "zakharov":
            self.fun, self.grad, self.hess = zakharov, zakharov_der, zakharov_hess
        elif name == "quadratic":
            diagonal = np.logspace(0, np.log10(1e3), size)
            self.fun = lambda z: 0.5 * np.sum(diagonal * (z - 1.0)**2)
            self.grad = lambda z: diagonal * (z - 1.0)
            self.hess = lambda z: np.diag(diagonal)
        elif name == "styblinski_tang":
            self.fun = lambda z: 0.5 * np.sum(z**4 - 16 * z**2 + 5 * z)
            self.grad = lambda z: 0.5 * (4 * z**3 - 32 * z + 5)
            self.hess = lambda z: np.diag(0.5 * (12 * z**2 - 32))
        elif name == "rastrigin":
            self.fun = lambda z: 10 * z.size + np.sum(z**2 - 10 * np.cos(2 * np.pi * z))
            self.grad = lambda z: 2 * z + 20 * np.pi * np.sin(2 * np.pi * z)
            self.hess = lambda z: np.diag(2 + 40 * np.pi**2 * np.cos(2 * np.pi * z))
        else:
            raise ValueError(
                f"unknown gradient-field problem {name!r}; expected one of " +
                ", ".join(MINIMIZATION_PROBLEMS))


__all__ = ["nn_F", "payoff_F", "grad_F", "MINIMIZATION_PROBLEMS"]
