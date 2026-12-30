"""Predictor-corrector path-following solver for ``VI(F, Delta_{n_1} x ... x Delta_{n_m})``.

``fpbvi_solve`` follows paths on the fixed-point bundle. Derivative-based mode
uses the supplied Jacobian. Derivative-free mode approximates it internally
with Broyden updates, either in densely or in low-rank. The paper's
notation is used:

* ``dims``    -- block dimensions ``(n_1, ..., n_m)``; ``N = sum_i n_i``;
* ``pi``      -- primal point, a ``(N,)`` array whose every block lies in
  ``Delta_{n_i}``;
* ``tau``     -- barrier parameter, a ``(N,)`` array (``tau_isum`` is its
  block-sum vector, of shape ``(m,)``);
* ``F``       -- operator value, a ``(N,)`` array;
* ``JF``      -- operator Jacobian, an ``(N, N)`` array;
* ``G``       -- fixed-point bundle residual.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .block_operations import _BlockOperations
from .deriv_free_wrapper import _DerivFreeWrapper, _LowRankDerivFreeWrapper
from .linear_solver import _FastLinearOperator, _LinearSolver

# Iteration-trace layout (printed by ``fpbvi_solve`` when ``verbose=True``).
_RECORD_COLUMNS = ("nit", "gap", "barrier_sum", "G_norm", "d_sign", "ratio", "accept",
                   "eta", "tan", "avoid_n")
_INT_COLUMNS = frozenset(("nit", "d_sign", "accept", "avoid_n"))
_SUMMARY_COLUMNS = ("nit", "gap", "barrier_sum", "G_norm", "avoid_n")

_EPS = np.finfo(float).eps
_ROUNDOFF = 64.0 * _EPS
_TINY = np.finfo(float).tiny


def _scale_jacobian(jacobian, scale):
    """Return a scaled dense matrix or scaled factor-carrying operator."""
    if hasattr(jacobian, "factors"):

        def factors():
            diagonal, columns, rows = jacobian.factors()
            return scale * diagonal, scale * columns, rows

        return _FastLinearOperator(jacobian.shape, lambda v: scale * jacobian.matvec(v),
                                   lambda v: scale * jacobian.rmatvec(v),
                                   dtype=jacobian.dtype,
                                   matmat=lambda v: scale * jacobian.matmat(v),
                                   factors=factors)
    return jacobian * scale


@dataclass
class _Record:
    """One row of the iteration trace."""

    nit: int = 0
    gap: float = 0
    barrier_sum: float = 0
    G_norm: float = 0
    d_sign: int = 0
    ratio: float = 0
    accept: bool = False
    eta: float = 0
    tan: float = 0
    avoid_n: int = 0


def _format_header(print_precision: int) -> str:
    """Format the iteration-trace header."""
    width = 6 + print_precision
    cells = [
        f"{column:^{7 if column in _INT_COLUMNS else width}}"
        for column in _RECORD_COLUMNS
    ]
    return "|" + "|".join(cells) + "|\n"


def _format_row(record: _Record, print_precision: int) -> str:
    """Format one iteration-trace row."""
    cells = [
        f"{getattr(record, column):^7d}"
        if column in _INT_COLUMNS else f"{getattr(record, column):.{print_precision}e}"
        for column in _RECORD_COLUMNS
    ]
    return "|" + "|".join(cells) + "|\n"


class _PathController:
    """Adaptive step size, regularization and singularity avoidance.

    Parameters
    ----------
    size : int
        Total dimension ``N = sum_i n_i``.
    tan0, tan_max, tan_min : float
        Initial, maximum and minimum tangent step length.
    eta0, eta_max, eta_min : float
        Initial, maximum and minimum barrier reduction.
    reg_max, reg_min : float
        Upper and lower bounds of the corrector regularization multiplier.
    avoid_every : int
        Force singularity avoidance every this many iterations.
    """

    def __init__(self, size, tan0=0.1, tan_max=1.2, tan_min=1e-5, eta0=0.1, eta_max=0.8,
                 eta_min=1e-4, reg_max=10.0, reg_min=0.1, avoid_every=300):
        self.tan0, self.tan_max, self.tan_min = tan0, tan_max, tan_min
        self.eta0, self.eta_max, self.eta_min = eta0, eta_max, eta_min
        self.reg_max, self.reg_min = reg_max, reg_min
        self.avoid_every = avoid_every
        self._res_floor = _ROUNDOFF * np.sqrt(size)
        self.scale = 1.0
        self.res_floor = self.scale * self._res_floor
        self.tau_floor = _ROUNDOFF
        self.offbundle_tol = np.sqrt(_ROUNDOFF)

        self.tan = self.tan0
        self.eta = self.eta0
        self.reg = 1.0
        self.avoided = 0

    def update_scale(self, values):
        """Raise the characteristic scale if the operator grew at ``values``."""
        magnitude = np.abs(values).max()
        if np.isfinite(magnitude) and magnitude > self.scale:
            self.scale = magnitude
            self.res_floor = self.scale * self._res_floor

    def propose_eta(self, tan_len):
        """Choose the next barrier reduction from the tangent length."""
        self.eta = min(self.eta_max, min(self.tan_max, self.tan) / tan_len)
        self.tan = self.eta * tan_len
        return self.eta

    def update(self, ratio, res_after, nit, pi_new, tau_isum_new, tau_check_new,
               tau_check):
        """Update the step length and regularization from one iteration."""
        finite = np.isfinite(ratio) and np.isfinite(pi_new).all() and np.isfinite(
            tau_isum_new).all() and np.isfinite(tau_check_new).all()
        off_bundle = (tau_isum_new - tau_check_new
                      < -self.offbundle_tol * np.abs(tau_isum_new)).any()
        corrupt = (not finite) or off_bundle
        correct = res_after < self.res_floor
        accept = not corrupt and (ratio < 1.0 or
                                  (correct and tau_check_new.max() < tau_check.max()))
        if accept:
            if ratio < 0.1:
                tan_factor, reg_factor = 2.0, 0.5
            elif ratio < 0.5 or correct:
                tan_factor, reg_factor = 1.5, 0.8
            elif ratio < 0.9:
                tan_factor, reg_factor = 1 + 1e-8, 1 + 1e-8
            else:
                tan_factor, reg_factor = 0.5, 1.5
            self.tan *= tan_factor
            self.reg *= reg_factor
        else:
            self.tan *= 0.5
            self.reg *= 1.5
        self.reg = min(self.reg_max, max(self.reg_min, self.reg))
        avoid = corrupt or self.eta < self.eta_min or nit % self.avoid_every == 0
        if avoid:
            self.tan, self.reg = self.tan0, 1.0
            self.avoided += 1
        return accept, avoid


# Default scheduling constants of the path-following scheme.
_INITIAL_BARRIER_SUM = 1e3
_SINGULARITY_INFLATION = 1.2
_AVOIDANCE_TOLERANCE = 0.1


class _PathEngine:
    """Solve ``VI(F, Delta_{n_1} x ... x Delta_{n_m})`` by path-following on the
    fixed-point bundle.

    Parameters
    ----------
    value_Jaco : callable
        Function ``value_Jaco(x) -> (F, JF)`` returning the value and Jacobian
        of an operator.
    path_controller : _PathController
        The controller handling adaptation of the path-following process.
    blockop : _BlockOperations
        Block operations for the domain.
    linear_solver : _LinearSolver
        Linear-algebra back end for dense or low-rank solves.
    """

    def __init__(self, value_Jaco, path_controller, blockop, linear_solver):
        self._value_Jaco = value_Jaco
        self._controller = path_controller
        self._blockop = blockop
        self._record = _Record()
        self._m, self._size = self._blockop.m, self._blockop.size
        self._linear_solver = linear_solver
        self._index_mn = np.arange(self._size)
        self._ones = np.ones(self._m)

    def _follow_path(self, pi, gap_tol, corrector, maxnit, verbose, print_preci):
        """Follow the path on the fixed-point bundle until ``gap_tol`` is reached."""
        self._auto_corrector = corrector == "auto"
        self._use_kkt_corrector = corrector != "barr"
        tau_isum, tau_check = _INITIAL_BARRIER_SUM * np.ones(self._m), np.ones(self._m)
        for nit in range(1, maxnit + 1):
            pi_new, tau_isum_new, tau_check_new = pi, tau_isum, tau_check
            dsign, ratio, res_after = 0, np.nan, np.nan
            try:
                (pi_new, tau_isum_new, tau_check_new, dsign, ratio,
                 res_after) = self._predictor_corrector(pi, tau_isum)
            except (np.linalg.LinAlgError, ValueError):
                pass

            accept, avoid = self._controller.update(ratio, res_after, nit, pi_new,
                                                    tau_isum_new, tau_check_new,
                                                    tau_check)
            if accept:
                pi, tau_isum, tau_check = pi_new, tau_isum_new, tau_check_new
            if avoid:
                tau_isum = self._avoid_singularity(tau_isum, tau_check)

            self._record.nit = nit
            self._record.gap = tau_check.max()
            self._record.barrier_sum = tau_isum.sum()
            self._record.G_norm = res_after
            self._record.d_sign = int(dsign) if not np.isnan(dsign) else 0
            self._record.ratio = ratio
            self._record.accept = accept
            self._record.eta = self._controller.eta
            self._record.tan = self._controller.tan
            self._record.avoid_n = self._controller.avoided
            if verbose:
                print(_format_row(self._record, print_preci), end="", flush=True)
            if (tau_check <= gap_tol).all():
                return pi, [
                    getattr(self._record, column) for column in _SUMMARY_COLUMNS
                ]
        print("Maximum Iteration Number Exceeded!")
        return pi, [getattr(self._record, column) for column in _SUMMARY_COLUMNS]

    def _avoid_singularity(self, tau_isum, tau_check):
        """Redistribute the barrier mass away from a singular point."""
        weights = np.random.dirichlet(self._ones)
        tau_sum, tau_check_sum = tau_isum.sum(), tau_check.sum()
        tau_sum_max = _SINGULARITY_INFLATION * tau_sum
        if tau_sum > 1e4 * tau_check_sum:
            tau_isum_new = tau_check.copy()
        else:
            tau_isum_new = weights * (
                (1 - _AVOIDANCE_TOLERANCE) * tau_sum_max - tau_check_sum
            ) + tau_check + _AVOIDANCE_TOLERANCE / self._m * tau_sum_max
        return tau_isum_new

    def _evaluate_state(self, pi, value_only=False):
        """Evaluate ``F`` and the gaps at ``pi``; also return the bundle Jacobian
        unless ``value_only`` is true."""
        blockop = self._blockop
        values, jacobian = self._value_Jaco(pi)
        self._controller.update_scale(values)
        reduced = values - blockop.expand(blockop.min(values))
        tau_check = blockop.dot(pi, reduced)
        if value_only:
            return values, reduced, tau_check

        bundle_jacobian = self._linear_solver.evaluate_state(blockop, jacobian, pi,
                                                             values)
        return values, reduced, tau_check, bundle_jacobian

    def _compute_predictor(self, pi, tau_isum, enforce_decrease=False):
        """Compute one tangent predictor step at ``pi``."""
        blockop = self._blockop
        values, reduced, tau_check, bundle_jacobian = self._evaluate_state(pi)
        regret = reduced + blockop.expand(tau_isum - tau_check)
        floor = self._controller.tau_floor * np.maximum(tau_isum, _TINY)
        tau = np.maximum(pi * regret, blockop.expand(floor))
        tau_isum = blockop.sum(tau)
        bundle_jacobian = self._linear_solver.compute_corrector(
            bundle_jacobian, blockop.expand(tau_isum))
        rhs = reduced - blockop.expand(tau_check)
        tangent, direction_sign = self._linear_solver.compute_predictor(
            bundle_jacobian, rhs)
        direction_sign = 1 if enforce_decrease else direction_sign
        tangent -= blockop.expand(blockop.dot(pi, tangent))
        return tangent, tau, direction_sign

    def _select_corrector(self, pi, bundle_jacobian, reduced, tau, tau_isum, residual,
                          res_norm):
        """Compute a corrector step from the KKT or barrier system."""
        blockop = self._blockop
        if self._use_kkt_corrector:
            weight = pi
            rhs = residual
            res_regu = res_norm
        else:
            regret = reduced + blockop.expand(blockop.find_roots(
                reduced, tau, tau_isum))
            weight = pi / regret
            rhs = pi - tau / regret
            pi_regret = np.sqrt(pi * regret)
            product = pi_regret - tau / pi_regret
            res_regu = np.sqrt(product.dot(product))
        regularization = self._controller.reg * min(1.0, res_regu / self._size)
        return self._linear_solver.select_corrector(bundle_jacobian, weight, rhs,
                                                    regularization)

    def _compute_corrector(self, pi, tau):
        """Compute one regularized Newton corrector step at ``pi``."""
        blockop = self._blockop
        values, reduced, tau_check, bundle_jacobian = self._evaluate_state(pi)
        tau_isum = blockop.sum(tau)
        _residual = pi * values - tau
        residual = _residual - pi * blockop.expand(blockop.sum(_residual))
        res_norm = np.sqrt(residual.dot(residual))
        bundle_jacobian = self._linear_solver.compute_corrector(
            bundle_jacobian, blockop.expand(tau_isum))
        try:
            step = self._select_corrector(pi, bundle_jacobian, reduced, tau, tau_isum,
                                          residual, res_norm)
        except np.linalg.LinAlgError as err:
            if self._auto_corrector:
                self._use_kkt_corrector = not self._use_kkt_corrector
                step = self._select_corrector(pi, bundle_jacobian, reduced, tau,
                                              tau_isum, residual, res_norm)
            else:
                raise err
        step -= blockop.expand(blockop.dot(pi, step))
        return step, res_norm, tau_check

    def _predictor_corrector(self, pi, tau_isum):
        """Perform a predictor step and a corrector step for one iteration."""
        blockop = self._blockop
        tangent, tau, dsign = self._compute_predictor(pi, tau_isum)
        eta = self._controller.propose_eta(np.sqrt(1 + tangent.dot(tangent)))
        tau_new = tau * (1.0 - eta * dsign)
        pi_pred = blockop.normalize(pi * np.exp(-tangent * eta * dsign))
        step, res_before, _ = self._compute_corrector(pi_pred, tau_new)
        pi_new = blockop.normalize(pi_pred * np.exp(-step))
        values, _, tau_check = self._evaluate_state(pi_new, value_only=True)
        _residual = pi_new * values - tau_new
        residual = _residual - pi_new * blockop.expand(blockop.sum(_residual))
        res_after = np.sqrt(residual.dot(residual))
        ratio = res_after / res_before
        return pi_new, blockop.sum(tau_new), tau_check, dsign, ratio, res_after


def fpbvi_solve(oper, pi0, dims, jac=None, matfree_rank=None, gap_tol=1e-8,
                corrector='auto', maxnit=5000, verbose=False, print_preci=6):
    """Run the path-following iteration.

    Parameters
    ----------
    oper : callable
        The operator function on flat ``(N,)`` vectors.  Expected
        ``value_Jaco(x) -> (F, JF)`` for ``jac=True``, and ``value(x) -> F``
        for ``jac=False``, ``jac=None``, or a callable ``jac``.  The required
        shapes are ``F.shape == x.shape`` and ``JF.shape == x.shape + x.shape``.
    pi0 : (N,) array
        Flat starting point in the interior of the product of simplices.
    dims : sequence of int
        Block dimensions ``(n_1, ..., n_m)``, with ``sum_i n_i = pi0.size``.
    jac : {None, True, False, callable}, optional
        How to obtain the Jacobian (default ``None``).  `True`: `oper` returns
        `(F, JF)`. `None` or `False`: derivative-free mode, the Jacobian is
        approximated internally with Broyden updates. Callable: `oper(x)`
        returns the function value and `jac(x)` returns the Jacobian.
    matfree_rank : int, optional
        Rank of the low-rank Broyden approximation for derivative-free input.
        If supplied and smaller than ``pi0.size``, the solver uses the
        matrix-free branch with a low-rank Jacobian and Woodbury solves. If
        ``None`` (the default), or if the rank is at least ``pi0.size``, the
        dense derivative-free branch is used. The parameter is ignored when
        an explicit Jacobian is supplied.
    gap_tol : float, optional
        Required precision (default ``1e-8``).  The solver stops when
        ``max_i gap_i(pi) <= gap_tol``, where
        ``gap_i(pi) = pi_i^T F_i(pi) - min_a F_{i,a}(pi)``.
    corrector : {'auto', 'kkt', 'barr'}, optional
        Corrector to use (default ``'auto'``).  ``'kkt'`` uses the corrector
        derived from the perturbed KKT conditions and ``'barr'`` uses the
        corrector derived from the barrier problem.  ``'auto'`` switches
        between the two automatically.
    maxnit : int, optional
        Maximum total number of predictor-corrector iterations (default
        ``5000``).
    verbose : bool, optional
        ``True`` prints the iteration trace to stdout; ``False`` (the default)
        prints nothing.
    print_preci : int, optional
        Number of decimal places in the printed trace (default ``6``).
    Returns
    -------
    (solution, info)
        ``solution`` is the final iterate.  ``info`` is
        ``[nit, gap, barrier_sum, G_norm, avoid_n]``.

    Raises
    ------
    ValueError
        If ``dims`` is not a non-empty 1-D sequence of positive integers summing
        to ``pi0.size``, if ``pi0`` is not in the interior of the product of
        simplices, if ``oper`` and ``jac`` do not return an operator value and
        Jacobian with the required shapes, or if ``corrector`` is not
        ``'auto'``, ``'kkt'`` or ``'barr'``.
    """
    try:
        raw_dims = np.asarray(dims)
        if raw_dims.ndim != 1 or raw_dims.size == 0 or not np.issubdtype(
                raw_dims.dtype, np.integer):
            raise ValueError
        dims = raw_dims.astype(np.intp)
        if (dims <= 0).any():
            raise ValueError
    except (TypeError, ValueError) as error:
        raise ValueError(
            "dims must be a non-empty 1-D sequence of positive integers") from error

    try:
        pi0 = np.asarray(pi0, dtype=float)
        if pi0.ndim != 1 or pi0.size == 0:
            raise ValueError
    except (TypeError, ValueError) as error:
        raise ValueError("pi0 must be a non-empty 1-D array") from error

    if dims.sum() != pi0.size:
        raise ValueError("dims must sum to pi0.size")

    block_sums = np.add.reduceat(pi0, np.concatenate(([0], np.cumsum(dims)[:-1])))
    if not ((pi0 > 0).all() and np.allclose(block_sums, 1.0, rtol=1e-12, atol=1e-12)):
        raise ValueError("pi0 must be in the interior of the product of simplices")

    derivative_free = jac is None or jac is False
    matrix_free = matfree_rank is not None and derivative_free
    if jac is True:
        value_Jaco = oper
    elif derivative_free:
        if matrix_free and matfree_rank < pi0.size:
            value_Jaco = _LowRankDerivFreeWrapper(oper, matfree_rank).value_Jaco
        else:
            value_Jaco = _DerivFreeWrapper(oper).value_Jaco
    else:
        value_Jaco = lambda pi: (oper(pi), jac(pi))

    values, jacobian = value_Jaco(pi0)
    if np.shape(values) != pi0.shape:
        raise ValueError("operator value must be an array of shape (pi0.size,)")
    if np.shape(jacobian) != pi0.shape + pi0.shape:
        raise ValueError("jacobian must be an array of shape (pi0.size, pi0.size)")

    max_value = np.max(np.abs(values))
    scale = min(1.0, _INITIAL_BARRIER_SUM / max_value) if max_value > 0.0 else 1.0
    if scale != 1.0:
        gap_tol *= scale
        value_Jaco_raw = value_Jaco

        def value_Jaco(pi):
            values, jacobian = value_Jaco_raw(pi)
            return values * scale, _scale_jacobian(jacobian, scale)

    if corrector not in ["auto", "kkt", "barr"]:
        raise ValueError("corrector can only be auto, kkt, or barr")

    if (dims == 1).all():
        return pi0.copy(), [0, 0.0, 0.0, 0.0, 0]

    if verbose:
        print(_format_header(print_preci), end="", flush=True)
    path_controller = _PathController(size=pi0.size)
    blockop = _BlockOperations(dims)
    linear_solver = _LinearSolver(matrix_free, pi0.size)
    engine = _PathEngine(value_Jaco, path_controller, blockop, linear_solver)
    solution, info = engine._follow_path(pi0, gap_tol, corrector, maxnit, verbose,
                                         print_preci)
    if scale != 1.0:
        info[1] /= scale
        info[2] /= scale
        info[3] /= scale
    return solution, info
