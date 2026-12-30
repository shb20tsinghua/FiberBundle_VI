"""Per-block algebra for a product of simplices on flat vectors."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.optimize.elementwise import find_root

from .find_root_scipy import find_root_isum

_VECTOR_PROJECT_CROSSOVER = 2500


class _BlockOperations:
    """Per-block algebra of a product of simplices on flat vectors.

    Two implementations are selected at construction:

    * ``uniform`` (all ``n_i`` equal): the flat vector is viewed as ``(m, n)``;
    * ``ragged`` (the ``n_i`` differ): the flat vector is viewed as a
      concatenation of rows of different lengths.

    All methods take and return flat ``(N,)`` arrays, except block reductions,
    which return ``(m,)`` arrays.

    Parameters
    ----------
    dims : sequence of int
        Block dimensions ``(n_1, ..., n_m)``.
    """

    def __init__(self, dims):
        dims = np.asarray(dims, dtype=np.intp)
        self.m = dims.size
        self.size = dims.sum()
        self.dims = dims
        self.offsets = np.concatenate(([0], np.cumsum(dims)))
        self.block_id = np.repeat(np.arange(self.m, dtype=np.intp), dims)
        self.uniform = (dims == dims[0]).all()
        self.zeros = np.zeros(self.m)
        self.index_m = np.arange(self.m)
        if self.uniform:
            self.n = dims[0]
            self.sum = lambda x: x.reshape(self.m, self.n).sum(axis=-1)
            self.min = lambda x: x.reshape(self.m, self.n).min(axis=-1)
            self.dot = lambda a, b: np.vecdot(a.reshape(self.m, self.n),
                                              b.reshape(self.m, self.n), axis=-1)
            self.expand = lambda block_values: np.repeat(block_values, self.n)
            self.project = self._uniform_project
            self._project_left = self._uniform_project_left
            self._project_left_transpose = self._uniform_project_left_transpose
            self.find_roots = self._uniform_find_roots
        else:
            starts = self.offsets[:-1]
            self.sum = lambda x: np.add.reduceat(x, starts)
            self.min = lambda x: np.minimum.reduceat(x, starts)
            self.dot = lambda a, b: np.add.reduceat(a * b, starts)
            self.expand = lambda block_values: block_values[self.block_id]
            self.project = self._ragged_project
            self._project_left = self._ragged_project_left
            self._project_left_transpose = self._ragged_project_left_transpose
            self.find_roots = self._ragged_find_roots
        self.normalize = lambda x: x / self.expand(self.sum(x))
        if self.m == 1:
            self.find_roots = lambda reduced, tau, tau_isum: np.array(
                [brentq(lambda v: (tau / (reduced + v)).sum() - 1, 0, tau_isum[0])])

    def _uniform_find_roots(self, reduced, tau, tau_isum):
        """Roots finding for uniform block sizes."""
        r, t = reduced.reshape(self.m, self.n), tau.reshape(self.m, self.n)
        if (_USE_SCIPY := False):
            equation = lambda v, index: (t[index] /
                                         (r[index] + v[:, None])).sum(axis=-1) - 1
            return find_root(equation, (self.zeros, tau_isum), args=(self.index_m, )).x

        def drop(keep):
            nonlocal r, t
            r, t = r[keep], t[keep]

        equation = lambda x: (t / (r + x[:, None])).sum(axis=-1) - 1
        return find_root_isum(equation, drop, self.m, tau_isum)

    def _ragged_find_roots(self, reduced, tau, tau_isum):
        """Roots finding for ragged block sizes."""
        r, t = reduced, tau
        dims = self.dims.copy()
        starts = self.offsets[:-1]
        block_id = self.block_id
        if (_USE_SCIPY := False):

            def equation(v, index):
                full = np.zeros(self.m)
                full[index] = v
                return self.sum(tau / (reduced + self.expand(full)))[index] - 1

            return find_root(equation, (self.zeros, tau_isum), args=(self.index_m, )).x

        def drop(keep):
            nonlocal r, t, dims, starts, block_id
            mask = np.repeat(keep, dims)
            r, t = r[mask], t[mask]
            dims = dims[keep]
            starts = np.concatenate(([0], np.cumsum(dims)[:-1]))
            block_id = np.repeat(np.arange(dims.size, dtype=np.intp), dims)

        equation = lambda x: np.add.reduceat(t / (r + x[block_id]), starts) - 1
        return find_root_isum(equation, drop, self.m, tau_isum)

    def _uniform_project(self, matrix, pi):
        """Apply ``I - 1 pi_i^T`` on both sides of every uniform block."""
        pi_ = pi.reshape(self.m, self.n)
        rows = matrix.reshape(self.m, self.n, self.size)
        rows -= np.matmul(pi_[:, None, :], rows)
        cols = rows.reshape(self.size, self.m, self.n)
        cols -= np.einsum("rj,jb->rjb", cols.sum(axis=2), pi_)

    def _ragged_project(self, matrix, pi):
        """Apply ``I - 1 pi_i^T`` on both sides of every ragged block."""
        offsets, starts, m = self.offsets, self.offsets[:-1], self.m
        if self.size * self.size <= _VECTOR_PROJECT_CROSSOVER * m:
            # Vectorization is faster for many small blocks.
            weighted = matrix * pi[:, None]
            block_rows = np.add.reduceat(weighted, starts, axis=0)
            matrix -= block_rows[self.block_id]
            block_sums = np.add.reduceat(matrix, starts, axis=1)
            cols = block_sums[:, self.block_id]
            cols *= pi[None, :]
            matrix -= cols
        else:
            for i in range(m):
                start, stop = offsets[i], offsets[i + 1]
                matrix[start:stop] -= np.dot(pi[start:stop], matrix[start:stop])
            block_sums = np.add.reduceat(matrix, starts, axis=1)
            for j in range(m):
                start, stop = offsets[j], offsets[j + 1]
                matrix[:, start:stop] -= block_sums[:, j, None] * pi[None, start:stop]

    def _uniform_project_left(self, x, pi):
        """Apply ``I - 1 pi_i^T`` to vectors or columns of a matrix."""
        pi_ = pi.reshape(self.m, self.n)
        view = x.reshape(self.m, self.n, -1)
        return (view - (pi_[..., None] * view).sum(axis=1, keepdims=True)).reshape(
            x.shape)

    def _uniform_project_left_transpose(self, x, pi):
        """Apply ``I - pi_i 1^T`` to vectors or columns of a matrix."""
        pi_ = pi.reshape(self.m, self.n)
        view = x.reshape(self.m, self.n, -1)
        return (view - pi_[..., None] * view.sum(axis=1, keepdims=True)).reshape(
            x.shape)

    def _ragged_project_left(self, x, pi):
        """Apply ``I - 1 pi_i^T`` to vectors or columns of a matrix."""
        pi_view = pi[:, None] if x.ndim == 2 else pi
        block_rows = np.add.reduceat(pi_view * x, self.offsets[:-1], axis=0)
        return x - block_rows[self.block_id]

    def _ragged_project_left_transpose(self, x, pi):
        """Apply ``I - pi_i 1^T`` to vectors or columns of a matrix."""
        block_sums = np.add.reduceat(x, self.offsets[:-1], axis=0)
        pi_view = pi[:, None] if x.ndim == 2 else pi
        return x - pi_view * block_sums[self.block_id]

    def bundle_matvec(self, v, pi, centered, jacobian):
        """Apply the projected bundle Jacobian to a vector."""
        projected = self._project_left(v, pi)
        result = (jacobian.matvec(pi * projected) + centered * projected)
        return self._project_left(result, pi)

    def bundle_rmatvec(self, v, pi, centered, jacobian):
        """Apply the transpose of the projected bundle Jacobian to a vector."""
        projected = self._project_left_transpose(v, pi)
        result = pi * jacobian.rmatvec(projected) + centered * projected
        return self._project_left_transpose(result, pi)

    def bundle_matmat(self, v, pi, centered, jacobian):
        """Apply the projected bundle Jacobian to a matrix of column vectors."""
        projected = self._project_left(v, pi)
        result = (jacobian.matmat(pi[:, None] * projected) +
                  centered[:, None] * projected)
        return self._project_left(result, pi)
