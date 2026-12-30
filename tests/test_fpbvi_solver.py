"""Unit tests for the fixed-point bundle path-following solver ``fpbvi_solve``.

The suite is self-contained (no conftest.py helpers) and covers uniform and
ragged block dimensions:

* validation of ``pi0``, ``dims`` and of the ``value_Jaco`` interface;
* the bundle Jacobian against the differential of the bundle section:
  ``d tilde{tau}_i = pi_i o sum_j J_{ij}(pi) (I - 1 pi_j^T) dtheta_j``;
* the singularity-avoidance update of the barrier mass;
* convergence on a problem with a known solution for both correctors;
* the ``gap_tol`` and ``maxnit`` stopping rules;
* exactness of the Broyden Jacobian of the dense derivative-free wrapper on
  linear operators;
* convergence of the matrix-free derivative-free branch.
"""
from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from fiberbundle_vi import fpbvi_solve
from fiberbundle_vi.fpbvi_solver import (_BlockOperations, _DerivFreeWrapper,
                                         _PathController, _PathEngine, _LinearSolver)


# --------------------------------------------------------------------- models
class _LinearOperator:
    """Operator ``F(x) = A x.ravel() + b`` with constant Jacobian ``A``."""

    def __init__(self, A, b):
        self.A = np.asarray(A, dtype=float)
        self.b = np.asarray(b, dtype=float)

    def value(self, x):
        shape = np.shape(x)
        return (self.A @ np.ravel(x) + self.b).reshape(shape)

    def value_Jaco(self, x):
        shape = np.shape(x)
        return self.value(x), self.A.reshape(shape + shape)


class _BrokenOperator:
    """Operator whose ``value_Jaco`` violates the documented interface."""

    def __init__(self, mode):
        self.mode = mode

    def value_Jaco(self, x):
        if self.mode == "wrong-value-shape":
            return np.zeros(x.size + 1), np.zeros((x.size, x.size))
        if self.mode == "wrong-jacobian-shape":
            return np.zeros(x.size), np.zeros((x.size, x.size + 1))
        raise ValueError(f"unknown mode {self.mode!r}")


# -------------------------------------------------------------------- helpers
@pytest.fixture(autouse=True)
def _seed_global_numpy_rng():
    """The singularity-avoidance step draws from the global NumPy RNG."""
    np.random.seed(0)


def _block_softmax(theta, blockop):
    """Per-block softmax of a flat vector."""
    pi = np.empty_like(theta, dtype=float)
    for start, stop in zip(blockop.offsets[:-1], blockop.offsets[1:]):
        exponential = np.exp(theta[start:stop] - theta[start:stop].max())
        pi[start:stop] = exponential / exponential.sum()
    return pi


def _block_tau_tilde(operator, theta, blockop):
    """Bundle section ``tilde{tau}_i = pi_i o (F_i - (pi_i^T F_i) 1)``."""
    pi = _block_softmax(theta, blockop)
    values = operator.value(pi)
    return pi * (values - blockop.expand(blockop.dot(pi, values)))


def _make_linear_problem(blockop, seed=0):
    """Return ``(operator, p)`` for ``F(x) = A (x - p)``; ``p`` is the solution."""
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.dirichlet(np.ones(n)) for n in blockop.dims])
    A = np.zeros((blockop.size, blockop.size))
    for start, stop in zip(blockop.offsets[:-1], blockop.offsets[1:]):
        factor = rng.standard_normal((stop - start, stop - start))
        A[start:stop, start:stop] = factor @ factor.T + np.eye(stop - start)
    return _LinearOperator(A, -A @ p), p


def _configured_engine(operator, blockop):
    """Initialise ``_PathEngine`` exactly as ``fpbvi_solve`` does, without iterating."""
    return _PathEngine(operator.value_Jaco, _PathController(blockop.size), blockop,
                       _LinearSolver(False, blockop.size))


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize(
    ("pi0", "dims", "message"),
    [
        pytest.param(np.array([0.4, 0.5]), [2], "interior",
                     id="block-not-summing-to-one"),
        pytest.param(np.array([0.0, 1.0]), [2], "interior", id="zero-entry"),
        pytest.param(np.array([-0.1, 1.1]), [2], "interior", id="negative-entry"),
        pytest.param(np.array([np.nan, 1.0]), [2], "interior", id="nan-entry"),
        pytest.param(np.array([]), [1], "non-empty", id="empty"),
        pytest.param(np.zeros((2, 1, 2)), [4], "1-D", id="three-dimensional"),
    ],
)
def test_pi0_must_be_in_the_relative_interior(pi0, dims, message):
    """A start outside the interior raises a ValueError."""
    blockop = _BlockOperations([2])
    operator, _ = _make_linear_problem(blockop)

    with pytest.raises(ValueError, match=message):
        fpbvi_solve(operator.value_Jaco, pi0, dims, jac=True, gap_tol=1e-8)


@pytest.mark.parametrize(
    ("dims", "message"),
    [
        pytest.param(np.array([[2, 3]]), "dims must be", id="not-one-dimensional"),
        pytest.param([], "dims must be", id="empty"),
        pytest.param([0, 5], "dims must be", id="zero"),
        pytest.param([-1, 6], "dims must be", id="negative"),
        pytest.param([2.5, 2.5], "dims must be", id="non-integer"),
        pytest.param([2.0, 3.0], "dims must be", id="float"),
        pytest.param([2, 2], "dims must sum", id="sum-mismatch"),
    ],
)
def test_dims_validation(dims, message):
    """Invalid block dimensions raise a ValueError."""
    blockop = _BlockOperations([5])
    operator, _ = _make_linear_problem(blockop)

    with pytest.raises(ValueError, match=message):
        fpbvi_solve(operator.value_Jaco, np.full(5, 0.2), dims, jac=True, gap_tol=1e-8)


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        pytest.param("wrong-value-shape", "operator value", id="wrong-value-shape"),
        pytest.param("wrong-jacobian-shape", "jacobian", id="wrong-jacobian-shape"),
    ],
)
def test_value_jaco_interface_failure(mode, message):
    """A ``value_Jaco`` return with the wrong shapes raises a ValueError."""
    start = np.array([0.5, 0.5])

    with pytest.raises(ValueError, match=message):
        fpbvi_solve(
            _BrokenOperator(mode).value_Jaco, start, [2], jac=True, gap_tol=1e-8)


# ------------------------------------------------------- bundle Jacobian test
@pytest.mark.parametrize(
    "dims",
    [
        pytest.param([3, 3], id="uniform"),
        pytest.param([2, 3], id="ragged-2"),
        pytest.param([1, 2, 3], id="ragged-3"),
        pytest.param([2, 3, 4, 5], id="ragged-4"),
    ],
)
def test_bundle_jacobian_matches_the_bundle_section_differential(dims):
    """``d tilde{tau}_i = pi_i o sum_j J_{ij}(pi) (I - 1 pi_j^T) dtheta_j``.

    ``J`` is the bundle Jacobian returned by ``_evaluate_state``; both uniform
    and ragged block dimensions are exercised.
    """
    blockop = _BlockOperations(dims)
    operator, p = _make_linear_problem(blockop, seed=0)
    rng = np.random.default_rng(7)
    pi = _block_softmax(np.log(p) + 0.05 * rng.standard_normal(p.size), blockop)
    engine = _configured_engine(operator, blockop)

    *_, bundle_jacobian = engine._evaluate_state(pi)

    dtheta = rng.standard_normal(p.size)
    dtheta_tilde = dtheta - blockop.expand(blockop.dot(pi, dtheta))
    predicted = pi * (bundle_jacobian @ dtheta_tilde)

    theta = np.log(pi)
    step = 1e-6
    tau_plus = _block_tau_tilde(operator, theta + step * dtheta, blockop)
    tau_minus = _block_tau_tilde(operator, theta - step * dtheta, blockop)
    actual = (tau_plus - tau_minus) / (2.0 * step)

    assert_allclose(predicted, actual, rtol=1e-7, atol=1e-8)


# ------------------------------------------------------- singularity avoidance
@pytest.mark.parametrize(
    "dims",
    [
        pytest.param([2], id="single"),
        pytest.param([2, 3], id="ragged-2"),
        pytest.param([2, 3, 4], id="ragged-3"),
    ],
)
def test_avoid_singularity_keeps_barrier_mass_above_the_gap(dims):
    """After ``_avoid_singularity`` the new ``tau_isum`` exceeds ``tau_check_isum``."""
    blockop = _BlockOperations(dims)
    operator, _ = _make_linear_problem(blockop, seed=0)
    engine = _configured_engine(operator, blockop)
    m = blockop.m
    tau_isum = np.full(m, 1000.0)
    tau_check_isum = np.linspace(0.2, 0.6, m)

    tau_isum_new = engine._avoid_singularity(tau_isum, tau_check_isum)

    assert tau_isum_new.shape == tau_check_isum.shape
    assert np.all(tau_isum_new > tau_check_isum)


# --------------------------------------------------------------- convergence
@pytest.mark.parametrize(
    "dims",
    [
        pytest.param([2, 3], id="ragged-2"),
        pytest.param([1, 4], id="ragged-with-singleton"),
        pytest.param([2, 2, 3], id="ragged-3"),
    ],
)
def test_solver_returns_known_solution_with_both_correctors(dims):
    """Both correctors return the known solution of a linear problem."""
    blockop = _BlockOperations(dims)
    operator, p = _make_linear_problem(blockop, seed=0)
    for corrector in ("kkt", "barr"):
        solution, summary = fpbvi_solve(operator.value_Jaco, p, blockop.dims, jac=True,
                                        gap_tol=1e-8, corrector=corrector)
        assert summary[1] <= 1e-8
        assert np.all(solution > 0)
        assert_allclose(blockop.sum(solution), np.ones(blockop.m), rtol=0, atol=1e-12)
        assert_allclose(solution, p, atol=1e-6)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("matfree_rank", [1, 2])
def test_matrix_free_derivative_free_solver(matfree_rank):
    """The matrix-free derivative-free branch solves a known linear problem."""
    blockop = _BlockOperations([2, 3])
    operator, p = _make_linear_problem(blockop, seed=0)

    solution, summary = fpbvi_solve(operator.value, p, blockop.dims, jac=None,
                                    matfree_rank=matfree_rank, gap_tol=1e-8)

    assert summary[1] <= 1e-8
    assert_allclose(solution, p, atol=1e-6)


def test_corrector_is_validated():
    """An unknown corrector name raises a ValueError."""
    blockop = _BlockOperations([2])
    operator, p = _make_linear_problem(blockop)

    with pytest.raises(ValueError, match="corrector"):
        fpbvi_solve(operator.value_Jaco, p, blockop.dims, jac=True, corrector="bad")


# ---------------------------------------------------------------- tolerances
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "dims",
    [
        pytest.param([3], id="single"),
        pytest.param([2, 3], id="ragged"),
    ],
)
def test_gap_tol_is_respected(dims):
    """A loose and a tight gap tolerance are both honoured."""
    blockop = _BlockOperations(dims)
    operator, _ = _make_linear_problem(blockop)
    start = np.concatenate([np.full(n, 1.0 / n) for n in blockop.dims])
    nits = []
    for gap_tol in (1e-3, 1e-6):
        solution, summary = fpbvi_solve(operator.value_Jaco, start, blockop.dims,
                                        jac=True, gap_tol=gap_tol)
        assert summary[1] <= gap_tol
        values = operator.value(solution)
        reduced = values - blockop.expand(blockop.min(values))
        gaps = blockop.dot(solution, reduced)
        assert gaps.max() <= gap_tol
        nits.append(summary[0])

    assert nits[0] <= nits[1]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("maxnit", [1, 5])
def test_maxnit_is_respected(maxnit, capsys):
    """The iteration limit stops the solver and is reported in ``summary[0]``."""
    blockop = _BlockOperations([2, 3])
    operator, _ = _make_linear_problem(blockop, seed=0)
    start = np.concatenate([np.full(n, 1.0 / n) for n in blockop.dims])

    solution, summary = fpbvi_solve(operator.value_Jaco, start, blockop.dims, jac=True,
                                    gap_tol=1e-12, maxnit=maxnit)

    assert solution.shape == start.shape
    assert not (summary[1] <= 1e-12)
    assert summary[0] == maxnit
    assert "Maximum Iteration Number Exceeded!" in capsys.readouterr().out


# --------------------------------------------- derivative-free wrapper exactness
@pytest.mark.parametrize(
    "dims",
    [
        pytest.param([2, 3], id="ragged-2"),
        pytest.param([1, 2, 3], id="ragged-3"),
    ],
)
def test_deriv_free_wrapper_is_exact_for_linear_operators(dims):
    """Broyden updates keep ``B`` equal to the exact Jacobian of a linear operator."""
    dims = np.asarray(dims, dtype=np.intp)
    dim = dims.sum()
    rng = np.random.default_rng(4)
    A = rng.standard_normal((dim, dim))
    b = rng.standard_normal(dim)
    model = _LinearOperator(A, b)
    wrapper = _DerivFreeWrapper(model.value)

    points = [np.full(dim, 0.25)]
    points.extend(0.3 * rng.standard_normal(dim) for _ in range(5))
    for step, x in enumerate(points):
        values, jacobian = wrapper.value_Jaco(x)
        assert values.shape == (dim, )
        assert jacobian.shape == (dim, dim)
        assert_allclose(jacobian, A, rtol=1e-8, atol=1e-8)
        assert wrapper.n_updates == step
