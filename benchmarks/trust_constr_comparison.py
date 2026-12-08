"""Compare ``fpbvi_solve`` with SciPy's ``trust-constr`` on simplex-constrained problems.

For every smooth test function ``f`` the benchmark solves

    minimize f(z)   subject to   sum(z) = 1,  z >= 0,

in two ways: with ``scipy.optimize.minimize(method="trust-constr")`` (analytic
gradient, Hessian approximated with quasi-Newton updates), and with
``fpbvi_solve`` on the variational inequality ``VI(grad f, Delta_n)`` in
derivative-free mode.

Both solvers use the same optimality measure and stopping rule: the simplex gap

    gap(z) = z^T grad f(z) - min_a (grad f(z))_a,

with tolerance ``OPT_TOL``. ``fpbvi_solve`` stops on this gap directly;
``trust-constr`` is run with its native stopping criteria disabled
(``gtol = xtol = barrier_tol = 0``) and is stopped by a callback as soon as the
same gap reaches ``OPT_TOL`` at a feasible point. A run counts as solved when
the returned point is feasible and its gap is at most ``OPT_TOL``.

The settings are the constants below; edit them and run the script. The
problems are nonconvex in general, so an unsolved run is a result of the
comparison, not an error.
"""
from __future__ import annotations

import contextlib
import io
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from fiberbundle_vi import fpbvi_solve  # noqa: E402
from builtin_models import MINIMIZATION_PROBLEMS, grad_F  # noqa: E402

# -------------------------------------------------------------------- settings
DOMAINS = [(m, n) for m in [1, 2, 5, 10, 20, 50, 100]
           for n in [2, 5, 10, 20, 50, 100, 200] if m * n <= 200]
N_STARTS = 10
OPT_TOL = 1e-5
MAXITER = 1000
FEAS_TOL = 1e-6  # feasibility tolerance for trust-constr only
METHODS = ["trust-constr", "fpbvi-auto"]

# ------------------------------------------------------- optimality


def gap_optimality(pi, values):
    """Return the worst-row gap ``max_i (pi_i^T F_i - min_a F_{i,a})``."""
    return np.max(np.vecdot(pi, values - values.min(axis=-1, keepdims=True), axis=-1))


def is_feasible(pi):
    """Return whether every row of ``pi`` is feasible up to ``FEAS_TOL``."""
    return (np.abs(pi.sum(axis=-1) - 1.0) <= FEAS_TOL).all() and (pi >= -FEAS_TOL).all()


# ---------------------------------------------------------------------- runners
class _ReachedGap(Exception):
    """Raised by the callback once the gap tolerance is reached."""


def run_trust_constr(problem, x0, hess_free=True):
    """Solve one product-of-simplex instance with trust-constr."""
    fun_value, gradient, hessian = problem.fun, problem.grad, problem.hess
    m, n = x0.shape
    total = m * n
    block_sum = np.eye(m).repeat(n, axis=1)
    last = {"pi": np.array(x0, dtype=float), "nit": 0}

    def callback(xk, state=None):
        last["pi"] = np.asarray(xk, dtype=float).reshape(m, n).copy()
        last["nit"] += 1
        if state is not None and hasattr(state, "grad"):
            oper_value = state.grad
        else:
            oper_value = gradient(xk)
        pi = last["pi"]
        if (is_feasible(pi) and
                gap_optimality(pi,
                               np.asarray(oper_value).reshape(m, n)) <= OPT_TOL):
            raise _ReachedGap

    started = time.perf_counter()
    try:
        # Native criteria disabled: the callback stops on the gap tolerance.
        result = minimize(
            fun_value, x0.ravel(), jac=gradient, hess=None if hess_free else hessian,
            method="trust-constr", bounds=Bounds(np.zeros(total),
                                                 np.full(total, np.inf)),
            constraints=[LinearConstraint(block_sum, 1.0, 1.0)], callback=callback,
            options=dict(maxiter=MAXITER, gtol=0.0, xtol=0.0, barrier_tol=0.0))
        pi, nit = result.x.reshape(m, n), int(result.nit)
    except _ReachedGap:
        pi, nit = last["pi"], last["nit"]
    elapsed = time.perf_counter() - started
    feasible = is_feasible(pi)
    grad = gradient(pi.ravel()).reshape(m, n)
    return dict(pi=pi, nit=nit, time=elapsed,
                gap=gap_optimality(pi, grad) if feasible else np.inf, feasible=feasible)


def run_fpbvi(problem, x0, corrector, hess_free=True):
    """Solve one product-of-simplex instance by ``VI(grad f, Delta_n^m)``."""
    m, n = x0.shape
    np.random.seed(0)
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()):
        solution, info = fpbvi_solve(problem.grad, x0,
                                     jac=False if hess_free else problem.hess,
                                     gap_tol=OPT_TOL, corrector=corrector,
                                     maxnit=MAXITER)
    elapsed = time.perf_counter() - started
    if solution is None:
        return dict(pi=x0, nit=int(info[0]), time=elapsed, gap=np.inf, feasible=False)
    pi = np.asarray(solution).reshape(m, n)
    feasible = is_feasible(pi)
    grad = problem.grad(pi)
    return dict(pi=pi, nit=int(info[0]), time=elapsed,
                gap=gap_optimality(pi, grad) if feasible else np.inf, feasible=feasible)


def run(method, problem, x0):
    """Dispatch one run to the requested method."""
    if method == "trust-constr":
        return run_trust_constr(problem, x0)
    return run_fpbvi(problem, x0, corrector=method.split("-")[1])


def summarize(results):
    """Return solved count, median time, median iterations and median optimality."""
    solved = sum(result["feasible"] and result["gap"] <= OPT_TOL for result in results)
    good = [result for result in results if np.isfinite(result["gap"])]
    return (solved, np.median([result["time"] for result in results]),
            int(np.median([result["nit"] for result in good])) if good else 0,
            np.median([result["gap"] for result in good]) if good else np.nan)


# ---------------------------------------------------------------------- report
def main():
    """Run the benchmark and print one row per domain and problem."""
    warnings.filterwarnings("ignore")
    header = f"{'shape':>7} {'problem':<16}" + "".join(f" | {method:^33}"
                                                       for method in METHODS)
    subheader = f"{'':>7} {'':<16}" + "".join(
        f" | {'solved':>8} {'t_med':>9} {'nit':>5} {'opt':>9}" for _ in METHODS)
    print(header)
    print(subheader)
    print("-" * len(header))
    for m, n in DOMAINS:
        for problem in [grad_F(name, m * n) for name in MINIMIZATION_PROBLEMS]:
            starts = [
                np.random.default_rng(index).dirichlet(np.ones(n), size=(m, ))
                for index in range(N_STARTS)
            ]
            results = {method: [] for method in METHODS}
            for x0 in starts:
                for method in METHODS:
                    results[method].append(run(method, problem, x0))

            fields = []
            for method in METHODS:
                solved, elapsed, nit, median_opt = summarize(results[method])
                fields.append(
                    f" {solved:>2}/{len(results[method]):<2} {elapsed:>9.4f} {nit:>5d} {median_opt:>9.3e}"
                )
            print(f"{f'{m}x{n}':>7} {problem.name:<16}" + " |".join(fields), flush=True)


if __name__ == "__main__":
    main()
