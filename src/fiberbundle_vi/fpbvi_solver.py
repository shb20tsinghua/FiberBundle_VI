"""Predictor-corrector path-following solver for ``VI(F, Delta_n^m)``.

``fpbvi_solve`` follows paths on the fixed-point bundle.  Derivative-free mode uses
an internal Broyden approximation of the Jacobian.  The paper's notation is
kept:

* ``pi``      -- primal point, an ``(m, n)`` array with each row in ``Delta_n``;
* ``tau``     -- barrier parameter, an ``(m, n)`` array (``tau_isum`` is its
  row-sum vector);
* ``F``       -- operator value, an ``(m, n)`` array;
* ``G``       -- fixed-point bundle residual.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve
from scipy.optimize import brentq
from scipy.optimize.elementwise import find_root
from .find_root_scipy import find_root_isum

# Iteration-trace layout (printed by ``fpbvi_solve`` when ``verbose=True``).
_RECORD_COLUMNS = ("nit", "gap", "barrier_sum", "G_norm", "d_sign", "ratio", "accept",
                   "eta", "tan", "avoid_n")
_INT_COLUMNS = frozenset(("nit", "d_sign", "accept", "avoid_n"))
_SUMMARY_COLUMNS = ("nit", "gap", "barrier_sum", "G_norm", "avoid_n")

_EPS = np.finfo(float).eps
_ROUNDOFF = 64.0 * _EPS
_TINY = np.finfo(float).tiny
_EPS_SQUARE = _EPS * _EPS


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
        Total dimension ``m * n``.
    tan0, tan_max, tan_min : float
        Initial, maximum and minimum tangent step length.
    eta0, eta_max, eta_min : float
        Initial, maximum and minimum barrier reduction.
    reg_max, reg_min : float
        Upper and lower bounds of the corrector regularization multiplier.
    avoid_every : int
        Force avoidance every this many iterations.
    """

    def __init__(self, size, tan0=0.1, tan_max=1.0, tan_min=1e-5, eta0=0.1, eta_max=0.8,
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
    """Solve ``VI(F, Delta_n^m)`` by path-following on the fixed-point bundle.

    Parameters
    ----------
    value_Jaco : callable
        Function ``value_Jaco(x) -> (F, JF)`` returning the value and Jacobian of an operator.
    path_controller : _PathController
        The controller handling adaptation of the path-following process.
    """

    def __init__(self, value_Jaco, path_controller):
        self._value_Jaco = value_Jaco
        self._controller = path_controller
        self._record = _Record()

    def _setup(self, pi):
        """Pre-construct arrays to avoid rebuilding them every iteration."""
        self._m, self._n = pi.shape
        self._mn = self._m * self._n
        self._identity = np.eye(self._n)[None, :, :]
        self._diagonal = np.diag_indices(self._mn)
        self._ones = np.ones(self._m)
        self._index_mn = np.arange(self._mn)
        self._zeros = np.zeros(self._m)
        self._index_m = np.arange(self._m)
        if self._m == 1:
            self.find_root_isum = lambda reduced, tau, tau_isum: np.array([
                brentq(lambda v: (tau[0] / (reduced[0] + v)).sum() - 1, 0, tau_isum[0])
            ])
        else:
            if (_USE_SCIPY := False):
                self.find_root_isum = lambda reduced, tau, tau_isum: find_root(
                    lambda v, index: (tau[index] /
                                      (reduced[index] + v[:, None])).sum(axis=-1) - 1,
                    (self._zeros, tau_isum), args=(self._index_m, )).x
            else:
                self.find_root_isum = find_root_isum

    def _follow_path(self, pi, gap_tol, corrector, maxnit, verbose, print_preci):
        """Follow the path on the fixed-point bundle until ``gap_tol`` is reached."""
        self._setup(pi)
        self._auto_corrector = corrector == "auto"
        self._use_kkt_corrector = corrector != "barr"
        tau_isum, tau_check = _INITIAL_BARRIER_SUM * np.ones(self._m), np.ones(self._m)
        for nit in range(1, maxnit + 1):
            pi_new, tau_isum_new, tau_check_new = pi, tau_isum, tau_check
            dsign, ratio, res_after = 0, np.nan, np.nan
            try:
                pi_new, tau_isum_new, tau_check_new, dsign, ratio, res_after = self._predictor_corrector(
                    pi, tau_isum)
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
        return None, [getattr(self._record, column) for column in _SUMMARY_COLUMNS]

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
        """Evaluate ``F``, the gaps and the bundle Jacobian at ``pi``."""
        values, jacobian = self._value_Jaco(pi)
        self._controller.update_scale(values)
        reduced = values - values.min(axis=-1, keepdims=True)
        tau_check = np.vecdot(pi, reduced, axis=-1)
        projector = self._identity - pi[:, None, :]
        if value_only:
            return values, reduced, tau_check, projector
        bundle_jacobian = np.multiply(jacobian, pi,
                                      order="C").reshape(self._mn, self._mn)
        bundle_jacobian.reshape(-1)[::self._mn + 1] += np.matvec(projector,
                                                                 values).ravel()
        bundle_jacobian_rows = bundle_jacobian.reshape(self._m, self._n, self._mn)
        bundle_jacobian_rows -= np.matmul(pi[:, None, :], bundle_jacobian_rows)
        bundle_jacobian_cols = bundle_jacobian_rows.reshape(self._mn, self._m, self._n)
        bundle_jacobian_cols -= np.einsum("rj,jb->rjb",
                                          bundle_jacobian_cols.sum(axis=2), pi)
        return values, reduced, tau_check, projector, bundle_jacobian

    def _compute_predictor(self, pi, tau_isum, enforce_decrease=False):
        """Compute one tangent predictor step at ``pi``."""
        values, reduced, tau_check, projector, bundle_jacobian = self._evaluate_state(
            pi)
        regret = reduced + (tau_isum - tau_check)[:, None]
        tau = (pi * regret).clip(min=self._controller.tau_floor *
                                 tau_isum.clip(min=_TINY)[:, None])
        tau_isum = tau.sum(axis=-1)
        bundle_jacobian[self._diagonal] += np.repeat(tau_isum, self._n)
        rhs = np.matvec(projector, reduced).ravel()
        if enforce_decrease:
            direction_sign = 1
            tangent = np.linalg.solve(bundle_jacobian, rhs).reshape(self._m, self._n)
        else:
            lu, pivots = lu_factor(bundle_jacobian, check_finite=False)
            direction_sign = np.prod(np.sign(
                np.diagonal(lu))) * (-1)**np.count_nonzero(pivots != self._index_mn)
            tangent = lu_solve((lu, pivots), rhs,
                               check_finite=False).reshape(self._m, self._n)
        tangent -= np.vecdot(pi, tangent)[:, None]
        return tangent, tau, direction_sign

    def _select_corrector(self, pi, bundle_jacobian, reduced, tau, tau_isum, residual,
                          res_norm):
        """Compute a corrector step from the KKT or barrier system."""
        if self._use_kkt_corrector:
            weight = pi
            rhs = residual
            res_regu = res_norm
        else:
            regret = reduced + self.find_root_isum(reduced, tau, tau_isum)[:, None]
            weight = pi / regret
            rhs = (pi - tau / regret).ravel()
            pi_regret = np.sqrt(pi * regret)
            product = (pi_regret - tau / pi_regret).ravel()
            res_regu = np.sqrt(product.dot(product))
        normal = (bundle_jacobian.T * weight.ravel()[None, :]).dot(bundle_jacobian)
        normal[self._diagonal] += self._controller.reg * min(1.0, res_regu / self._mn)
        normal_rhs = bundle_jacobian.T.dot(rhs)
        try:
            step = cho_solve(cho_factor(normal, lower=True, check_finite=False),
                             normal_rhs, check_finite=False)
        except np.linalg.LinAlgError:
            step = np.linalg.solve(normal, normal_rhs)
        return step.reshape(self._m, self._n)

    def _compute_corrector(self, pi, tau):
        """Compute one regularized Newton corrector step at ``pi``."""
        values, reduced, tau_check, projector, bundle_jacobian = self._evaluate_state(
            pi)
        tau_isum = tau.sum(axis=-1)
        residual = np.matvec(projector.swapaxes(1, 2), pi * values - tau).ravel()
        res_norm = np.sqrt(residual.dot(residual))
        bundle_jacobian[self._diagonal] += np.repeat(tau_isum, self._n)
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
        step -= np.vecdot(pi, step)[:, None]
        return step, res_norm, tau_check

    def _predictor_corrector(self, pi, tau_isum):
        """Perform a predictor step and a corrector step for one iteration."""
        tangent, tau, dsign = self._compute_predictor(pi, tau_isum)
        tan_flat = tangent.ravel()
        eta = self._controller.propose_eta(np.sqrt(1 + tan_flat.dot(tan_flat)))
        tau_new = tau * (1.0 - eta * dsign)
        pi_pred = pi * np.exp(-tangent * eta * dsign)
        pi_pred /= pi_pred.sum(axis=-1, keepdims=True)
        step, res_before, _ = self._compute_corrector(pi_pred, tau_new)
        pi_new = pi_pred * np.exp(-step)
        pi_new /= pi_new.sum(axis=-1, keepdims=True)
        values, reduced, tau_check, projector = self._evaluate_state(
            pi_new, value_only=True)
        residual = np.matvec(projector.swapaxes(1, 2),
                             pi_new * values - tau_new).ravel()
        res_after = np.sqrt(residual.dot(residual))
        ratio = res_after / res_before
        return pi_new, tau_new.sum(axis=-1), tau_check, dsign, ratio, res_after


class _DerivFreeWrapper:
    """Broyden rank-one wrapper around a value function.

    The wrapper turns ``value(x) -> F`` into ``value_Jaco(x) -> (F, JF)``. It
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
        shape = x.shape
        x_flat = x.ravel()
        F = self.oper(x)
        F_flat = F.ravel()

        if self.B is None:
            self._init_B(x, F)
        else:
            s = x_flat - self.x_prev
            s_norm2 = s.dot(s)
            if s_norm2 > _EPS_SQUARE * max(1.0, x_flat.dot(x_flat)):
                y = F_flat - self.F_prev
                self.B += np.outer(y - self.B.dot(s), s) / s_norm2
                self.n_updates += 1
                if self.refresh_every and self.n_updates >= self.refresh_every:
                    self._init_B(x, F)
                else:
                    self.x_prev = x_flat.copy()
                    self.F_prev = F_flat.copy()

        return F, self.B.reshape(shape + shape)


def fpbvi_solve(oper, pi0, jac=None, gap_tol=1e-8, corrector='auto', maxnit=5000,
                verbose=False, print_preci=6):
    """Run the path-following iteration.

    Parameters
    ----------
    oper : callable
        The operator function. Expected ``value_Jaco(x) -> (F, JF)`` for
        ``jac=True``, and ``value(x) -> F`` for ``jac=False``, ``jac=None``,
        or a callable ``jac``.
    pi0 : (m, n) or (n,) array
        Starting point, each row in the interior of ``Delta_n``. A 1-D array
        is solved as the simplex case and returned with shape ``(n,)``.
    jac : {None, True, False, callable}
        How to obtain the Jacobian. ``True``: ``oper(x)`` returns
        ``(F, Jacobian)``. ``None`` or ``False``: derivative-free mode, where
        ``oper(x)`` returns only ``F``. Callable: ``oper(x)`` returns only
        ``F`` and ``jac(x)`` returns ``JF``.
    gap_tol : float
        Stop once ``gap_i(pi) = pi_i^T F_i(pi) - min_a F_{i,a}(pi)`` is at
        most this value for every block ``i``.
    corrector : {'auto', 'kkt', 'barr'}
        Corrector to use.  ``'kkt'``
        uses the corrector derived from the perturbed KKT conditions and
        ``'barr'`` uses the corrector derived from the barrier problem.
        ``'auto'`` (default) switches between the two automatically.
    maxnit : int
        Maximum number of predictor-corrector iterations.
    verbose : bool
        ``True`` prints the iteration trace to stdout.  ``False`` (the default)
        prints nothing.
    print_preci : int
        Number of decimal places in the printed trace.

    Returns
    -------
    (solution, info)
        ``solution`` is the final iterate (or ``None`` if the iteration
        limit was hit); ``info`` is
        ``[nit, gap, barrier_sum, G_norm, avoid_n]``.

    Raises
    ------
    ValueError
        If ``pi0`` is not in the interior of the product-of-simplex,
        if the selected operator does not return an operator value
        and Jacobian with the required shapes, or if ``corrector`` is
        not ``'auto'``, ``'kkt'`` or ``'barr'``.
    """
    try:
        pi0 = np.asarray(pi0, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("pi0 must be a non-empty array") from error
    if pi0.ndim not in (1, 2):
        raise ValueError("pi0 must be 1-D or 2-D")
    if pi0.size == 0:
        raise ValueError("pi0 must be a non-empty array")

    if jac is True:
        value_Jaco = oper
    elif jac is None or jac is False:
        value_Jaco = _DerivFreeWrapper(oper).value_Jaco
    else:
        value_Jaco = lambda pi: (oper(pi), jac(pi))

    values, jacobian = value_Jaco(pi0)
    if np.shape(values) != pi0.shape:
        raise ValueError("operator value must be an array in pi0.shape")
    if np.shape(jacobian) != pi0.shape + pi0.shape:
        raise ValueError("jacobian must be an array in pi0.shape + pi0.shape")

    pi0_ndim = pi0.ndim
    if pi0_ndim == 1:
        value_Jaco_1d = value_Jaco
        pi0 = np.atleast_2d(pi0)
        jac_shape = pi0.shape + pi0.shape

        def value_Jaco(pi):
            values, jacobian = value_Jaco_1d(pi[0])
            return np.atleast_2d(values), jacobian.reshape(jac_shape)

    max_value = np.max(np.abs(values))
    scale = min(1.0, _INITIAL_BARRIER_SUM / max_value) if max_value > 0.0 else 1.0
    if scale != 1.0:
        value_Jaco_raw = value_Jaco
        gap_tol *= scale

        def value_Jaco(pi):
            values, jacobian = value_Jaco_raw(pi)
            return values * scale, jacobian * scale

    if (not np.all(pi0 > 0) or
            not np.allclose(pi0.sum(axis=-1), 1.0, rtol=1e-12, atol=1e-12)):
        raise ValueError("Each row of pi0 must be in the interior of a simplex")

    if corrector not in ["auto", "kkt", "barr"]:
        raise ValueError(
            "Corrector can only be kkt or barr, use auto for adaptive switch")

    if verbose:
        print(_format_header(print_preci), end="", flush=True)
    path_controller = _PathController(size=pi0.size)
    solution, info = _PathEngine(value_Jaco, path_controller)._follow_path(
        pi0, gap_tol, corrector, maxnit, verbose, print_preci)
    if scale != 1.0:
        info[1] /= scale
        info[2] /= scale
        info[3] /= scale
    if solution is None or pi0_ndim > 1:
        return solution, info
    return solution[0], info
