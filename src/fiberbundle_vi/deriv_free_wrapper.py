"""Broyden rank-one wrapper used by the derivative-free solver mode."""
from __future__ import annotations

import numpy as np

_EPS_SQUARE = np.finfo(float).eps**2


class _DerivFreeWrapper:
    """Broyden rank-one wrapper around a value function.

    The wrapper turns ``value(x) -> F`` into ``value_Jaco(x) -> (F, JF)``.  It
    maintains an approximate Jacobian ``B``: the first call builds ``B`` by
    one-sided finite differences, and every following call performs the
    rank-one secant (Broyden) update.

    Parameters
    ----------
    oper : callable
        The value function ``x -> F(x)``.
    rel_step : float
        Relative finite-difference step used to initialize ``B``; the absolute
        step for coordinate ``k`` is ``rel_step * max(1, |x_k|)``.
    refresh_every : int
        Re-initialize ``B`` by finite differences after this many Broyden
        updates; prevents drift. ``0`` disables re-initialization.
    """

    def __init__(self, oper, rel_step=1e-6, refresh_every=200):
        self.oper = oper
        self.rel_step = rel_step
        self.refresh_every = refresh_every
        self.B = None
        self.x_prev = None
        self.F_prev = None
        self.n_updates = 0

    def _init_B(self, x, F):
        """Build ``B`` by one-sided finite differences around ``x``."""
        x_flat = x.ravel()
        F_flat = F.ravel()
        dim = x_flat.size
        B = np.empty((dim, dim))
        for k in range(dim):
            h = self.rel_step * max(1.0, abs(x_flat[k]))
            if h == 0.0:
                h = self.rel_step
            x_perturbed = x_flat.copy()
            x_perturbed[k] += h
            B[:, k] = (self.oper(x_perturbed.reshape(x.shape)).ravel() - F_flat) / h
        self.B = B
        self.x_prev = x_flat.copy()
        self.F_prev = F_flat.copy()
        self.n_updates = 0

    def value_Jaco(self, x):
        """Return ``F(x)`` and the current Broyden approximation of ``JF(x)``."""
        F = self.oper(x)
        if self.B is None:
            self._init_B(x, F)
        else:
            s = x - self.x_prev
            s_norm2 = s.dot(s)
            if s_norm2 > _EPS_SQUARE * max(1.0, x.dot(x)):
                y = F - self.F_prev
                self.B += np.outer(y - self.B.dot(s), s) / s_norm2
                self.n_updates += 1
                if self.refresh_every and self.n_updates >= self.refresh_every:
                    self._init_B(x, F)
                else:
                    self.x_prev = x.copy()
                    self.F_prev = F.copy()

        return F, self.B
