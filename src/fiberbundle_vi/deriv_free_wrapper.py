"""Dense and low-rank Broyden wrappers used by derivative-free mode."""
from __future__ import annotations

import numpy as np

from .linear_solver import _FastLinearOperator

_EPS_SQUARE = np.finfo(float).eps**2


class _DerivFreeWrapper:
    """Dense Broyden wrapper.

    The wrapper turns ``value(x) -> F`` into ``value_Jaco(x) -> (F, JF)``. It
    maintains a dense approximate Jacobian ``B``: the first call builds ``B``
    by one-sided finite differences, subsequent calls perform rank-one secant
    (Broyden) updates, and ``B`` is periodically rebuilt by finite differences.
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
        dim = x.size
        B = np.empty((dim, dim))
        for k in range(dim):
            h = self.rel_step * max(1.0, abs(x[k]))
            x_perturbed = x.copy()
            x_perturbed[k] += h
            B[:, k] = (self.oper(x_perturbed) - F) / h
        self.B = B
        self.x_prev = x.copy()
        self.F_prev = F.copy()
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


class _LowRankDerivFreeWrapper:
    """Low-rank Broyden wrapper.

    ``B = diag(D) + U V.T``. One-sided finite differences supply the diagonal
    seed, subsequent nonzero steps add rank-one Broyden updates to the
    low-rank factors, and the seed is periodically recomputed. The number of
    columns is compressed when it exceeds ``max_rank``.
    """

    def __init__(self, oper, max_rank, rel_step=1e-6, refresh_every=200):
        self.oper = oper
        self.rel_step = rel_step
        self.refresh_every = refresh_every
        self.max_rank = max_rank
        self.B = None
        self.B_size = 0
        self.x_prev = None
        self.F_prev = None
        self.n_updates = 0

    def _init_B(self, x, F):
        """Build a diagonal seed from one-sided finite differences."""
        dim = x.size
        diagonal = np.ones(dim)
        for k in range(dim):
            h = self.rel_step * max(1.0, abs(x[k]))
            x_perturbed = x.copy()
            x_perturbed[k] += h
            perturbed = self.oper(x_perturbed)
            slope = (perturbed[k] - F[k]) / h
            if abs(slope) > _EPS_SQUARE:
                diagonal[k] = slope
        self._columns = np.empty((dim, 0))
        self._rows = np.empty((dim, 0))
        self._diagonal = diagonal
        self.B_size = dim
        self.B = _FastLinearOperator((dim, dim), self._B_matvec, self._B_rmatvec,
                                     matmat=self._B_matmat, factors=self._factors)
        self.x_prev = x.copy()
        self.F_prev = F.copy()
        self.n_updates = 0

    def _B_matvec(self, v):
        """Apply ``B`` to a vector."""
        return self._diagonal * v + self._columns.dot(self._rows.T.dot(v))

    def _B_rmatvec(self, v):
        """Apply ``B.T`` to a vector."""
        return self._diagonal * v + self._rows.dot(self._columns.T.dot(v))

    def _B_matmat(self, v):
        """Apply ``B`` to the columns of a matrix."""
        return self._diagonal[:, None] * v + self._columns.dot(self._rows.T.dot(v))

    def _factors(self):
        """Return the diagonal and low-rank factors of ``B``."""
        return self._diagonal, self._columns, self._rows

    def _update_B(self, s, y):
        """Add one Broyden update and compress the factors if needed."""
        if self._columns.shape[1] >= self.max_rank + 1:
            columns = self._columns
            rows = self._rows
            qc, rc = np.linalg.qr(columns, mode="reduced")
            qr, rr = np.linalg.qr(rows, mode="reduced")
            ua, singular, vta = np.linalg.svd(rc.dot(rr.T), full_matrices=False)
            keep = min(self.max_rank - 1, singular.size)
            columns_new = qc.dot(ua[:, :keep] * singular[:keep])
            rows_new = qr.dot(vta[:keep].T)
            self._columns = columns_new
            self._rows = rows_new
        Bs = self._B_matvec(s)
        new_column = (y - Bs) / s.dot(s)
        self._columns = np.column_stack((self._columns, new_column))
        self._rows = np.column_stack((self._rows, s.copy()))

    def value_Jaco(self, x):
        """Return ``F(x)`` and the current low-rank Jacobian operator."""
        F = self.oper(x)
        if self.B is None:
            self._init_B(x, F)
        else:
            s = x - self.x_prev
            s_norm2 = s.dot(s)
            if s_norm2 > _EPS_SQUARE * max(1.0, x.dot(x)):
                self._update_B(s, F - self.F_prev)
                self.n_updates += 1
                if self.refresh_every and self.n_updates >= self.refresh_every:
                    self._init_B(x, F)
                else:
                    self.x_prev = x.copy()
                    self.F_prev = F.copy()
        return F, self.B
