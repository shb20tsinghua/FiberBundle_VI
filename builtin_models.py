"""Operator models used by the solver, the paper experiments and the benchmarks.

The module provides the two random operators used in the experiments:

* :class:`nn_F` -- a fully connected neural network with tanh, sigmoid or linear
  activation, used as a general real-analytic operator ``F``;
* :class:`payoff_F` -- the gradient operator of a finite normal-form game whose
  payoff tensor has low CP (canonical polyadic) rank;
* :class:`grad_F` -- a selector for the classical gradient-field benchmark
  problems, exposing ``fun``, ``grad`` and ``hess``.

The random operators expose ``value(x)`` and ``value_Jaco(x)``. The latter
returns ``(F(x), JF(x))``, where ``F`` has shape ``x.shape`` and ``JF`` has
shape ``x.shape + x.shape``. The solver needs only ``value_Jaco``; ``value`` is
what its derivative-free mode (``jac=False``) evaluates.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import rosen, rosen_der, rosen_hess

FloatArray = NDArray[np.float64]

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
    operator and can be used on ``Delta_n`` (``dim = n``) as well as on
    ``Delta_n^m`` (``dim = m*n``).

    Attributes
    ----------
    ws : list of ndarray
        Weight matrices ``W_l`` of shape ``(width[l+1], width[l])``.
    bs : list of ndarray
        Bias vectors ``b_l`` of shape ``(width[l+1],)``.
    activation, grad_activation : callable
        Activation ``sigma`` and its derivative ``sigma'``.
    """

    def __init__(self, seed: int, layer_widths: Sequence[int], activation: int) -> None:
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

    def value(self, x: FloatArray) -> FloatArray:
        """Evaluate ``F(x)``; the result has the shape of ``x``."""
        shape = x.shape
        hidden = x.ravel()
        for weight, bias in zip(self.ws, self.bs):
            hidden = self.activation(np.dot(weight, hidden) + bias)
        return hidden.reshape(shape)

    def value_Jaco(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return ``F(x)`` and its Jacobian, both with the shape of ``x``.

        The Jacobian has shape ``x.shape + x.shape``; it is obtained by
        backpropagation through the cached forward pass.
        """
        shape = x.shape
        hidden = x.ravel()
        forward_cache = [hidden]
        for weight, bias in zip(self.ws, self.bs):
            hidden = self.activation(np.dot(weight, hidden) + bias)
            forward_cache.append(hidden)
        jacobian = self.grad_activation(forward_cache[-1])[:, None] * self.ws[-1]
        for i in reversed(range(len(self.ws) - 1)):
            jacobian *= self.grad_activation(forward_cache[i + 1])[None, :]
            jacobian = np.dot(jacobian, self.ws[i])
        return hidden.reshape(shape), jacobian.reshape(shape + shape)


class payoff_F:
    """Gradient operator of a finite normal-form game with a low-rank CP payoff.

    For ``m`` players with ``n`` actions each, the payoff function of player
    ``i`` is

        f_i(pi) = sum_{r=1}^{R} prod_{j=1}^{m} (U_{r,i,j} pi_j),

    with ``pi_j`` in ``Delta_n``, and the operator is the gradient of the payoff,
    ``F_i(pi) = grad_{pi_i} f_i(pi)``.  The tensor
    ``U`` has shape ``(R, m, n, m)`` and is represented in CP form, so the
    storage is ``O(R m n)`` instead of the ``O(n^m)`` of a dense tensor.

    Parameters
    ----------
    seed : int
        Seed of the random payoff draw.
    m : int
        Number of players.
    n : int
        Number of actions per player.
    r : int
        CP rank ``R`` of the payoff tensor; ``R = m*n`` is the setting used in
        the experiments.

    Notes
    -----
    The tensor entries are drawn from ``N(1, 1/m)``.  The operator is defined on
    the product domain ``Delta_n^m``; at ``m = 1`` it reduces to an operator on
    ``Delta_n``.  The model precomputes the layouts

    * ``payoff`` -- ``U`` in its natural ``(R, m, n, m)`` layout,
    * ``payoff_T`` -- ``U`` transposed to contract with ``pi``,
    * ``U_ii`` / ``U_ii_T`` -- the diagonal players ``j = i`` of ``U`` and its
      transposed layout, used by the Jacobian,
    * ``pf`` -- ``U`` permuted to the layout of the Jacobian product,

    and the temporaries reused by :meth:`value_Jaco`.
    """

    def __init__(self, seed: int, m: int, n: int, r: int) -> None:
        np.random.seed(seed)
        self.payoff = np.random.normal(loc=1.0, scale=1 / np.sqrt(m), size=(r, m, n, m))
        self.m, self.n = m, n
        self.payoff_T = self.payoff.transpose(0, 1, 3, 2)
        self.U_ii = self.payoff.diagonal(axis1=1, axis2=3).transpose(0, 2, 1)
        self.U_ii_T = np.ascontiguousarray(self.U_ii.transpose(1, 2, 0))
        self.pf = np.ascontiguousarray(self.payoff.transpose(3, 0, 1, 2))
        self._idx_m = np.arange(m)
        self._cT = np.empty((m, r, m))
        self._W = np.empty((r, m * n))
        self._W3 = self._W.reshape(r, m, n)
        self._J = np.empty((m, n, m * n))
        # Bound the temporary of the broadcast division below (~2 M doubles).
        self._cT_block = max(1, min(m, (1 << 21) // (8 * r * m)))

    def value(self, pi: FloatArray) -> FloatArray:
        """Evaluate ``F(pi)``; the result has the shape of ``pi``."""
        shape = pi.shape
        pi = np.atleast_2d(pi)
        contracted = np.matmul(self.payoff_T, pi[..., None])[..., 0]
        product = np.prod(contracted, axis=1)
        diagonal = contracted.diagonal(axis1=1, axis2=2)
        values = np.einsum("ri,rip->ip", product / diagonal, self.U_ii)
        return values.reshape(shape)

    def value_Jaco(self, pi: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return ``F(pi)`` and its Jacobian, both with the shape of ``pi``.

        The Jacobian has shape ``pi.shape + pi.shape``, i.e. ``(m, n, m, n)``;
        ``JF[i, :, j, :]`` is the derivative of block ``F_i`` with respect to
        block ``pi_j``.
        """
        m = self.m
        shape = pi.shape
        pi = np.atleast_2d(pi)
        contracted = np.matmul(self.payoff_T, pi[..., None])[..., 0]
        product = np.prod(contracted, axis=1)
        diagonal = contracted.diagonal(axis1=1, axis2=2)
        values = np.einsum("ri,rip->ip", product / diagonal, self.U_ii)

        scaled = self._cT
        for start in range(0, m, self._cT_block):
            stop = min(start + self._cT_block, m)
            # scaled[i, r, j] = prod_r / (U_{r,i,j} pi_j) for j != i; the
            # diagonal j = i is overwritten with zero below.
            np.divide(
                product[:, start:stop].T[..., None],
                np.einsum("ri,rji->irj", diagonal[:, start:stop],
                          contracted[:, :, start:stop]), out=scaled[start:stop])
        scaled[self._idx_m, :, self._idx_m] = 0

        weight, blocks = self._W, self._W3
        jacobian, permuted, diagonal_t = self._J, self.pf, self.U_ii_T
        for i in range(m):
            np.einsum("rjq,rj->rjq", permuted[i], scaled[i], out=blocks)
            np.matmul(diagonal_t[i], weight, out=jacobian[i])
        return values.reshape(shape), jacobian.reshape(shape + shape)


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
    dim : int
        Flat dimension ``m*n`` of the product-of-simplex variable.
    """

    def __init__(self, name: str, dim: int) -> None:
        self.name = name
        self.dim = dim
        if name == "rosenbrock":
            self._fun, self._grad, self._hess = rosen, rosen_der, rosen_hess
        elif name == "dixon_price":
            self._fun, self._grad, self._hess = dixon_price, dixon_price_der, dixon_price_hess
        elif name == "zakharov":
            self._fun, self._grad, self._hess = zakharov, zakharov_der, zakharov_hess
        elif name == "quadratic":
            diagonal = np.logspace(0, np.log10(1e3), dim)
            self._fun = lambda z: 0.5 * np.sum(diagonal * (z - 1.0)**2)
            self._grad = lambda z: diagonal * (z - 1.0)
            self._hess = lambda z: np.diag(diagonal)
        elif name == "styblinski_tang":
            self._fun = lambda z: 0.5 * np.sum(z**4 - 16 * z**2 + 5 * z)
            self._grad = lambda z: 0.5 * (4 * z**3 - 32 * z + 5)
            self._hess = lambda z: np.diag(0.5 * (12 * z**2 - 32))
        elif name == "rastrigin":
            self._fun = lambda z: 10 * z.size + np.sum(z**2 - 10 * np.cos(2 * np.pi * z))
            self._grad = lambda z: 2 * z + 20 * np.pi * np.sin(2 * np.pi * z)
            self._hess = lambda z: np.diag(2 + 40 * np.pi**2 * np.cos(2 * np.pi * z))
        else:
            raise ValueError(
                f"unknown gradient-field problem {name!r}; expected one of " +
                ", ".join(MINIMIZATION_PROBLEMS))

    def fun(self, pi):
        """Evaluate the scalar objective at ``pi``."""
        return self._fun(np.asarray(pi).ravel())

    def grad(self, pi):
        """Evaluate the gradient, reshaped like ``pi``."""
        pi = np.asarray(pi)
        return self._grad(pi.ravel()).reshape(pi.shape)

    def hess(self, pi):
        """Evaluate the Hessian, with shape ``pi.shape + pi.shape``."""
        pi = np.asarray(pi)
        return self._hess(pi.ravel()).reshape(pi.shape + pi.shape)


__all__ = ["nn_F", "payoff_F", "grad_F", "MINIMIZATION_PROBLEMS"]
