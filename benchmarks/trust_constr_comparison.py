"""Compare ``fpbvi_solve`` with SciPy's ``trust-constr`` on simplex-constrained problems.

For every smooth test function ``f`` the benchmark solves

    minimize f(z)   subject to   sum_a z_{i,a} = 1,  z_{i,a} >= 0
                                  for every block i,

in two ways: with ``scipy.optimize.minimize(method="trust-constr")`` (analytic
gradient, Hessian approximated with quasi-Newton updates), and with
``fpbvi_solve`` on the variational inequality
``VI(grad f, Delta_{n_1} x ... x Delta_{n_m})`` in derivative-free mode.

Both solvers use the same optimality measure and stopping rule: the worst-block
simplex gap

    gap(z) = max_i [ z_i^T grad_i f(z) - min_a grad_{i,a} f(z) ],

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
from fiberbundle_vi.fpbvi_solver import _BlockOperations  # noqa: E402
from builtin_models import MINIMIZATION_PROBLEMS, grad_F  # noqa: E402

# -------------------------------------------------------------------- settings
DOMAINS = [[n] * m for m in [1, 2, 5, 10, 20, 50, 100]
           for n in [2, 5, 10, 20, 50, 100, 200] if m * n <= 200]
N_STARTS = 10
OPT_TOL = 1e-5
MAXITER = 1000
FEAS_TOL = 1e-6  # feasibility tolerance for trust-constr only
METHODS = ["trust-constr", "fpbvi-auto"]

# ------------------------------------------------------- optimality


def gap_optimality(pi, values, blockop):
    """Return the worst-block gap ``max_i (pi_i^T F_i - min_a F_{i,a})``."""
    reduced = values - blockop.expand(blockop.min(values))
    return np.max(blockop.dot(pi, reduced))


def is_feasible(pi, blockop):
    """Return whether every block of ``pi`` is feasible up to ``FEAS_TOL``."""
    return ((np.abs(blockop.sum(pi) - 1.0) <= FEAS_TOL).all() and
            (pi >= -FEAS_TOL).all())


# ---------------------------------------------------------------------- runners
class _ReachedGap(Exception):
    """Raised by the callback once the gap tolerance is reached."""


def run_trust_constr(problem, x0, blockop, hess_free=True):
    """Solve one product-of-simplex instance with trust-constr."""
    fun_value, gradient, hessian = problem.fun, problem.grad, problem.hess
    m, total = blockop.m, blockop.size
    offsets = blockop.offsets
    block_sum = np.zeros((m, total))
    for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        block_sum[i, start:stop] = 1.0
    last = {"pi": np.array(x0, dtype=float), "nit": 0}

    def callback(xk, state=None):
        last["nit"] += 1
        if state is not None and hasattr(state, "grad"):
            oper_value = state.grad
        else:
            oper_value = gradient(xk)
        if (is_feasible(xk, blockop) and
                gap_optimality(xk, oper_value, blockop) <= OPT_TOL):
            last["pi"] = xk.copy()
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
        pi, nit = result.x, result.nit
    except _ReachedGap:
        pi, nit = last["pi"], last["nit"]
    elapsed = time.perf_counter() - started
    feasible = is_feasible(pi, blockop)
    grad = gradient(pi)
    return dict(pi=pi, nit=nit, time=elapsed,
                gap=gap_optimality(pi, grad, blockop) if feasible else np.inf,
                feasible=feasible)


def run_fpbvi(problem, x0, corrector, blockop, hess_free=True):
    """Solve one product-of-simplex instance by ``VI(grad f, Delta_{n_1} x ... x Delta_{n_m})``."""
    np.random.seed(0)
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()):
        solution, info = fpbvi_solve(problem.grad, x0, blockop.dims,
                                     jac=False if hess_free else problem.hess,
                                     gap_tol=OPT_TOL, corrector=corrector,
                                     maxnit=MAXITER)
    elapsed = time.perf_counter() - started
    if solution is None:
        return dict(pi=x0, nit=info[0], time=elapsed, gap=np.inf, feasible=False)
    pi = solution
    feasible = is_feasible(pi, blockop)
    grad = problem.grad(pi)
    return dict(pi=pi, nit=info[0], time=elapsed,
                gap=gap_optimality(pi, grad, blockop) if feasible else np.inf,
                feasible=feasible)


def run(method, problem, x0, blockop):
    """Dispatch one run to the requested method."""
    if method == "trust-constr":
        return run_trust_constr(problem, x0, blockop)
    return run_fpbvi(problem, x0, corrector=method.split("-")[1], blockop=blockop)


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
    for dims in DOMAINS:
        blockop = _BlockOperations(dims)
        for problem in [grad_F(name, blockop.size) for name in MINIMIZATION_PROBLEMS]:
            starts = []
            for index in range(N_STARTS):
                rng = np.random.default_rng(index)
                starts.append(
                    np.concatenate([rng.dirichlet(np.ones(n)) for n in blockop.dims]))
            results = {method: [] for method in METHODS}
            for x0 in starts:
                for method in METHODS:
                    results[method].append(run(method, problem, x0, blockop))

            fields = []
            for method in METHODS:
                solved, elapsed, nit, median_opt = summarize(results[method])
                fields.append(f" {solved:>2}/{len(results[method]):<2}"
                              f" {elapsed:>9.4f} {nit:>5d} {median_opt:>9.3e}")
            label = f"{blockop.m}x{dims[0]}"
            print(f"{label:>7} {problem.name:<16}" + " |".join(fields), flush=True)


if __name__ == "__main__":
    main()
