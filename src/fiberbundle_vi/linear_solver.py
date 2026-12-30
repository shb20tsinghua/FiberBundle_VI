"""Dense and low-rank linear algebra for the path-following solver."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator


class _FastLinearOperator(LinearOperator):
    """LinearOperator with direct matvec/rmatvec/matmat dispatch."""

    def __init__(self, shape, matvec, rmatvec=None, dtype=float, matmat=None,
                 factors=None):
        super().__init__(dtype=dtype, shape=shape)
        self._matvec = matvec
        self._rmatvec = rmatvec
        self._matmat = matmat
        self.factors = factors

    def matvec(self, v):
        """Apply the operator to a vector."""
        return self._matvec(v)

    def rmatvec(self, v):
        """Apply the adjoint operator to a vector."""
        return self._rmatvec(v)

    def matmat(self, v):
        """Apply the operator to the columns of a matrix."""
        return self._matmat(v)


def _cofactor_solve(matrix, rhs):
    """Solve the 2x2 capacity system S y=b by cofactors."""
    a, b = matrix[0]
    c, d = matrix[1]
    determinant = a * d - b * c
    solution = np.empty_like(rhs)
    solution[0] = (d * rhs[0] - b * rhs[1]) / determinant
    solution[1] = (-c * rhs[0] + a * rhs[1]) / determinant
    return solution


def _woodbury_solve(base_rhs, base_columns, rows, return_capacity=False,
                    solver=np.linalg.solve):
    """Apply (A+UV^T)^{-1} using base solves."""
    capacity = np.eye(rows.shape[1]) + rows.T.dot(base_columns)
    result = base_rhs - base_columns.dot(solver(capacity, rows.T.dot(base_rhs)))
    return result if not return_capacity else (result, capacity)


class _LowRankBundleJaco(_FastLinearOperator):
    """Projected bundle Jacobian as a block base plus one global low-rank part.

    The block base is block diagonal and diagonal plus rank two inside each
    block.  ``columns`` and ``rows`` are the projected Broyden factors.
    """

    def __init__(self, blockop, pi, values, jacobian):
        centered = values - blockop.expand(blockop.dot(pi, values))
        if not hasattr(jacobian, "factors"):
            dense_jacobian = np.asarray(jacobian)
            diagonal = np.diag(dense_jacobian).copy()
            remainder = dense_jacobian - np.diag(diagonal)
            left, singular, right_t = np.linalg.svd(remainder, full_matrices=False)
            columns = left * singular
            rows = right_t.T
            jacobian = _FastLinearOperator(dense_jacobian.shape,
                                           lambda v: dense_jacobian.dot(v),
                                           lambda v: dense_jacobian.T.dot(v),
                                           dtype=dense_jacobian.dtype,
                                           matmat=lambda v: dense_jacobian.dot(v))
        else:
            diagonal, columns, rows = jacobian.factors()
        super().__init__(
            (blockop.size, blockop.size),
            lambda v: blockop.bundle_matvec(v, pi, centered, jacobian),
            lambda v: blockop.bundle_rmatvec(v, pi, centered, jacobian),
            dtype=values.dtype,
            matmat=lambda v: blockop.bundle_matmat(v, pi, centered, jacobian))
        block_diagonal = diagonal * pi + centered
        block_sums = blockop.dot(pi, block_diagonal)
        self.block_diagonal = block_diagonal
        self.diagonal = block_diagonal.copy()
        self.block_sums = block_sums
        self.tau_diagonal = np.zeros_like(block_diagonal)
        self.columns = blockop._project_left(columns, pi)
        self.rows = blockop._project_left_transpose(rows * pi[:, None], pi)
        self.slices = [
            slice(blockop.offsets[i], blockop.offsets[i + 1]) for i in range(blockop.m)
        ]
        self.block_columns = []
        self.block_rows = []
        for i, block_slice in enumerate(self.slices):
            n = block_slice.stop - block_slice.start
            self.block_columns.append(
                np.column_stack(
                    (np.ones(n), block_sums[i] - block_diagonal[block_slice])))
            self.block_rows.append(
                np.column_stack(
                    (-block_diagonal[block_slice] * pi[block_slice], pi[block_slice])))

    def add_tau(self, tau_diagonal):
        """Add diag(tau) to the base matrix A."""
        self.tau_diagonal = tau_diagonal.copy()
        self.diagonal = self.block_diagonal + tau_diagonal
        matvec = self._matvec
        rmatvec = self._rmatvec
        matmat = self._matmat
        self._matvec = lambda v: matvec(v) + tau_diagonal * v
        self._rmatvec = lambda v: rmatvec(v) + tau_diagonal * v
        self._matmat = lambda v: matmat(v) + tau_diagonal[:, None] * v

    def _block_capacity_detsign(self):
        """Return the sign product of det S_i, S_i=I+E_i^T D_i^{-1}C_i."""
        sign = 1
        for i, block_slice in enumerate(self.slices):
            diagonal = self.diagonal[block_slice]
            d = self.block_diagonal[block_slice]
            tau = self.tau_diagonal[block_slice]
            pi = self.block_rows[i][:, 1]
            b = self.block_sums[i]
            m11 = (pi * tau / diagonal).sum()
            m12 = (pi * tau * (b - d) / diagonal).sum()
            m21 = (pi / diagonal).sum()
            m22 = (pi * (b + tau) / diagonal).sum()
            sign *= 1 if m11 * m22 > m12 * m21 else -1
        return sign

    def _base_solve(self, rhs):
        """Apply A^{-1} blockwise."""
        result = np.empty_like(rhs)
        for i, block_slice in enumerate(self.slices):
            inverse_diagonal = 1.0 / self.diagonal[block_slice]
            base_rhs = rhs[block_slice] * inverse_diagonal[:, None]
            base_columns = self.block_columns[i] * inverse_diagonal[:, None]
            result[block_slice] = _woodbury_solve(base_rhs, base_columns,
                                                  self.block_rows[i],
                                                  solver=_cofactor_solve)
        return result

    def predictor_solve(self, rhs):
        """Solve J_Gx=r via J_G=A+UV^T; return x and sign det J_G."""
        base_result = self._base_solve(np.column_stack((rhs, self.columns)))
        tangent, capacity = _woodbury_solve(base_result[:, 0], base_result[:, 1:],
                                            self.rows, return_capacity=True)
        diagonal_detsign = -1.0 if np.count_nonzero(self.diagonal < 0) % 2 else 1.0
        block_capacity_detsign = self._block_capacity_detsign()
        capacity_detsign = np.linalg.slogdet(capacity)[0]
        direction_sign = diagonal_detsign * block_capacity_detsign * capacity_detsign
        return tangent, direction_sign

    def _base_rmatvec(self, vector):
        """Apply A^T blockwise."""
        result = self.diagonal[:, None] * vector
        for i, block_slice in enumerate(self.slices):
            result[block_slice] += self.block_rows[i].dot(self.block_columns[i].T.dot(
                vector[block_slice]))
        return result

    def _normal_base_factors(self, weights, regularization):
        """Build the factors of N_{0,i}=A_i^T W_iA_i+lambda I."""
        factors = []
        for i, block_slice in enumerate(self.slices):
            diagonal = self.diagonal[block_slice]
            columns = self.block_columns[i]
            rows = self.block_rows[i]
            weight = weights[block_slice]
            weighted_columns = weight[:, None] * columns
            diagonal_weighted_columns = diagonal[:, None] * weighted_columns
            weighted_gram = columns.T.dot(weighted_columns)
            normal_columns = np.column_stack((diagonal_weighted_columns, rows))
            normal_rows = np.column_stack(
                (rows, diagonal_weighted_columns + rows.dot(weighted_gram)))
            normal_diagonal = diagonal * diagonal * weight + regularization
            factors.append((block_slice, normal_diagonal, normal_columns, normal_rows))
        return factors

    def _normal_base_solve(self, factors, rhs):
        """Apply N_0^{-1} blockwise."""
        result = np.empty_like(rhs)
        for block_slice, diagonal, columns, rows in factors:
            inverse_diagonal = 1.0 / diagonal
            base_rhs = rhs[block_slice] * inverse_diagonal[:, None]
            base_columns = columns * inverse_diagonal[:, None]
            result[block_slice] = _woodbury_solve(base_rhs, base_columns, rows)
        return result

    def corrector_solve(self, weight, rhs, regularization):
        """Solve (J_G^T WJ_G+lambda I)x=J_G^T r using N=N_1+VY^T, N_1=N_0+XV^T."""
        rank = self.columns.shape[1]
        normal_factors = self._normal_base_factors(weight, regularization)
        weighted_columns = weight[:, None] * self.columns
        normal_columns = self.columns.T.dot(weighted_columns)
        result = self._base_rmatvec(np.column_stack((rhs, weighted_columns)))
        normal_rhs, cross_columns = result[:, 0], result[:, 1:]
        normal_rhs += self.rows.dot(self.columns.T.dot(rhs))

        base_result = self._normal_base_solve(
            normal_factors, np.column_stack((normal_rhs, self.rows, cross_columns)))
        first_result = _woodbury_solve(base_result[:, :1 + rank],
                                       base_result[:, 1 + rank:], self.rows)
        second_result = _woodbury_solve(first_result[:, 0], first_result[:, 1:],
                                        cross_columns + self.rows.dot(normal_columns))
        return second_result


class _LinearSolver:
    """Select the dense or matrix-free linear-algebra implementation."""

    def __init__(self, matrix_free, size):
        self._size = size
        self._index_mn = np.arange(size)
        if matrix_free:
            self.compute_corrector = self._compute_corrector_lowrank
            self.evaluate_state = self._evaluate_state_lowrank
            self.compute_predictor = self._compute_predictor_lowrank
            self.select_corrector = self._select_corrector_lowrank
        else:
            self.compute_corrector = self._compute_corrector_dense
            self.evaluate_state = self._evaluate_state_dense
            self.compute_predictor = self._compute_predictor_dense
            self.select_corrector = self._select_corrector_dense

    def _compute_corrector_dense(self, bundle_jacobian, tau_diagonal):
        """Add diag(tau) to the dense bundle Jacobian."""
        bundle_jacobian.reshape(-1)[::self._size + 1] += tau_diagonal
        return bundle_jacobian

    def _compute_corrector_lowrank(self, bundle_jacobian, tau_diagonal):
        """Add diag(tau) to the low-rank bundle Jacobian."""
        bundle_jacobian.add_tau(tau_diagonal)
        return bundle_jacobian

    def _evaluate_state_dense(self, blockop, jacobian, pi, values):
        """Form the dense bundle Jacobian."""
        bundle_jacobian = np.multiply(jacobian, pi[None, :], order="C")
        bundle_jacobian.reshape(-1)[::self._size +
                                    1] += (values -
                                           blockop.expand(blockop.dot(pi, values)))
        blockop.project(bundle_jacobian, pi)
        return bundle_jacobian

    def _evaluate_state_lowrank(self, blockop, jacobian, pi, values):
        """Form the low-rank bundle Jacobian."""
        return _LowRankBundleJaco(blockop, pi, values, jacobian)

    def _compute_predictor_dense(self, bundle_jacobian, rhs):
        """Solve the tangent equation densely."""
        lu, pivots = lu_factor(bundle_jacobian, check_finite=False)
        direction_sign = np.prod(np.sign(
            np.diagonal(lu))) * (-1)**np.count_nonzero(pivots != self._index_mn)
        tangent = lu_solve((lu, pivots), rhs, check_finite=False)
        return tangent, direction_sign

    def _compute_predictor_lowrank(self, bundle_jacobian, rhs):
        """Solve tangent equation by low-rank Woodbury solves."""
        return bundle_jacobian.predictor_solve(rhs)

    def _select_corrector_dense(self, bundle_jacobian, weight, rhs, regularization):
        """Solve the regularized weighted normal equation densely."""
        normal_matrix = (bundle_jacobian.T * weight[None, :]).dot(bundle_jacobian)
        normal_matrix.reshape(-1)[::self._size + 1] += regularization
        normal_rhs = bundle_jacobian.T.dot(rhs)
        try:
            step = cho_solve(cho_factor(normal_matrix, lower=True, check_finite=False),
                             normal_rhs, check_finite=False)
        except np.linalg.LinAlgError:
            step = np.linalg.solve(normal_matrix, normal_rhs)
        return step

    def _select_corrector_lowrank(self, bundle_jacobian, weight, rhs, regularization):
        """Solve the regularized weighted normal equation by low-rank Woodbury solves."""
        return bundle_jacobian.corrector_solve(weight, rhs, regularization)
