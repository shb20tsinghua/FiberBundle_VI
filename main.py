"""Experiment driver: build one problem and call the solver.

The experiment is configured by the constants below. Running ``python main.py``
solves the configured instance and prints the iteration trace (when
``VERBOSE`` is true) followed by one result line.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np

from builtin_models import grad_F, nn_F, payoff_F
from fiberbundle_vi import fpbvi_solve

# ------------------------------------------------------------ experiment setup
# Edit these constants to configure the single experiment run by ``main()``.

SEED = 0  # random seed of the operator and starting point
DIMS = [16] * 16 + [10, 2]  # number of actions per player
DIMS = np.asarray(DIMS, dtype=np.intp)
DERIVATIVE_FREE = True  # use derivative-free mode
MATFREE_RANK = None  # None uses the dense branch; int < sum(DIMS) is matrix-free


class CustomOperator:
    """F(x) = b + A x + x**2 / 2."""

    def __init__(self, A, b):
        self.A, self.b = A, b

    def value(self, x):  # implement this for derivative-free mode
        return self.b + self.A @ x + 0.5 * x**2

    def Jaco(self, x):  # implement this for derivative-based mode
        jacobian = self.A.copy()
        jacobian[np.diag_indices_from(jacobian)] += x
        return jacobian


def make_custom_F(seed=SEED, dimension=DIMS, derivative_free=DERIVATIVE_FREE):
    """Build the demo custom operator and its Jacobian mode."""
    total = dimension.sum()
    np.random.seed(seed)
    A = np.random.randn(total, total)
    b = np.random.randn(total)
    operator_model = CustomOperator(A, b)
    oper = operator_model.value
    jac = operator_model.Jaco if not derivative_free else None
    return oper, jac


HIDDEN_LAYERS = [DIMS.sum()]  # nn_F hidden widths


def make_nn_F(seed=SEED, dimension=DIMS, hidden_layers=HIDDEN_LAYERS,
              derivative_free=DERIVATIVE_FREE):
    """Build the neural-network operator and its Jacobian mode."""
    total = dimension.sum()
    operator_model = nn_F(seed, [total, *hidden_layers, total], 0)
    oper = operator_model.value if derivative_free else operator_model.value_Jaco
    jac = not derivative_free
    return oper, jac


RANK = DIMS.sum()  # payoff_F CP rank


def make_payoff_F(seed=SEED, dimension=DIMS, rank=RANK,
                  derivative_free=DERIVATIVE_FREE):
    """Build the payoff-tensor operator and its Jacobian mode."""
    operator_model = payoff_F(seed, dimension, rank)
    oper = operator_model.value if derivative_free else operator_model.value_Jaco
    jac = not derivative_free
    return oper, jac


MINIMIZATION_PROBLEMS = ("rosenbrock", "dixon_price", "zakharov", "quadratic",
                         "styblinski_tang", "rastrigin")
GRAD_PROBLEM = "rosenbrock"  # grad_F problem name


def make_grad_F(dimension=DIMS, grad_problem=GRAD_PROBLEM,
                derivative_free=DERIVATIVE_FREE):
    """Build a classical gradient-field operator and its Jacobian mode."""
    operator_model = grad_F(grad_problem, dimension.sum())
    oper = operator_model.grad
    jac = operator_model.hess if not derivative_free else None
    return oper, jac


MODEL_CUSTOM = "custom F"
MODEL_NN = "neural-network F"
MODEL_PAYOFF = "payoff-tensor F"
MODEL_GRAD = "gradient-field F"
MODEL = MODEL_PAYOFF  # selected operator: MODEL_CUSTOM, MODEL_NN, MODEL_PAYOFF or MODEL_GRAD

CORRECTOR = "auto"  # "auto", "kkt" or "barr"
GAP_TOL = 1e-8  # required gap tolerance
MAX_ITERATIONS = 5_000  # iteration limit
PRINT_PRECISION = 6  # decimals in the printed trace
VERBOSE = True  # print the iteration trace


def run_instance(seed=SEED, model=MODEL, verbose=VERBOSE):
    """Build the configured operator, solve it, and return one result line."""
    if model == MODEL_NN:
        oper, jac = make_nn_F(seed=seed)
    elif model == MODEL_PAYOFF:
        oper, jac = make_payoff_F(seed=seed)
    elif model == MODEL_GRAD:
        oper, jac = make_grad_F()
    else:
        oper, jac = make_custom_F(seed=seed)

    np.random.seed(seed)
    initial_point = np.concatenate([np.random.dirichlet(np.ones(n)) for n in DIMS])

    solution, summary = fpbvi_solve(oper, initial_point, DIMS, jac=jac,
                                    matfree_rank=MATFREE_RANK, gap_tol=GAP_TOL,
                                    corrector=CORRECTOR, maxnit=MAX_ITERATIONS,
                                    verbose=verbose, print_preci=PRINT_PRECISION)
    formatted = "|".join(
        f"{item:^7d}" if type(item) is int else f"{item:.{PRINT_PRECISION}e}"
        for item in summary)
    success = summary[1] <= GAP_TOL
    return f"|{seed:^5d}|{repr(bool(success)):7}|{formatted}|\n"


PLOT = False  # plot the convergence trace of the configured run
PLOT_OUTPUT = Path(__file__).resolve().parent / "docs" / "overview.png"  # figure path


def plot_overview():
    """Plot the convergence trace of the configured run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        run_instance(verbose=True)
    output = buffer.getvalue()
    print(output, end="")

    trace_lines = [line for line in output.splitlines() if line.count("|") == 11]
    if not trace_lines:
        raise RuntimeError(f"no iteration trace in the output: {output!r}")
    rows = [line.split("|") for line in trace_lines[1:]]
    nits = np.array([int(row[1]) for row in rows])
    gaps = np.array([float(row[2]) for row in rows])

    fig, ax = plt.subplots(figsize=(6, 4), dpi=160)
    ax.semilogy(nits, gaps, color="#1f77b4", linewidth=1.6)
    label = f"m={len(DIMS)}, sum(dims)={sum(DIMS)}"
    ax.set_title(r"${\rm VI}(F,\Delta_{n_1}\times\cdots\times\Delta_{n_m})$" +
                 f" ({label}) with {MODEL}")
    ax.set_xlabel("iteration")
    ax.set_ylabel("gap")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_OUTPUT, bbox_inches="tight")
    print("wrote", PLOT_OUTPUT)


if __name__ == "__main__":
    if PLOT:
        plot_overview()
    else:
        print(run_instance())
