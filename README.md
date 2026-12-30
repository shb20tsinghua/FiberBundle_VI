# Fixed-Point Bundle Method for Variational Inequalities and Game Equilibria

[![PyPI version](https://img.shields.io/pypi/v/fiberbundle-vi.svg)](https://pypi.org/project/fiberbundle-vi/)
[![arXiv 2606.00778](https://img.shields.io/badge/arXiv-2606.00778-b31b1b)](https://arxiv.org/abs/2606.00778)
[![arXiv 2609.16158](https://img.shields.io/badge/arXiv-2609.16158-b31b1b)](https://arxiv.org/abs/2609.16158)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shb20tsinghua/FiberBundle_VI/blob/main/examples/quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/LICENSE)

Reference implementation of the *fixed-point bundle* predictor–corrector path-following method:

- A general-purpose solver for variational inequalities on the product of simplices, $\mathrm{VI}(F,\Delta_n^m)$, including the Nash equilibrium problem of $m$-player $n$-action general-sum games.
- The solver also supports domains of the form $\prod_i\Delta_{n_i}=\Delta_{n_1}\times\cdots\times\Delta_{n_m}$, i.e., different players can have different numbers of actions.
- The method requires no monotonicity or other structural assumptions: it performs path-following on a fiber bundle from an arbitrary starting point, detects and avoids singularities, and guarantees global linear convergence.
- The solver supports derivative-free mode, which requires only a value function `value(x) -> F`, and derivative-based mode, which additionally requires an operator Jacobian function `Jaco(x) -> JF`.
- The solver supports matrix-free mode, which uses linear equation solving of at most `r × r` for a user provided rank `r`. See [docs/matfree_mode.md](https://raw.githubusercontent.com/shb20tsinghua/FiberBundle_VI/main/docs/matfree_mode.md).

**Contents:** [Overview](#overview) · [Performance](#performance) · [Installation](#installation) · [Quick start](#quick-start) · [Solver API](#solver-api) · [What's in the package](#whats-in-the-package) · [Repository guide](#repository-guide) · [Experiments on VIs and Games](#experiments-on-vis-and-games) · [Experiments on Minimization Benchmarks](#experiments-on-minimization-benchmarks) · [Citation](#citation) · [License](#license)

## Overview

The solver accompanies two papers:

| #   | Paper                                                                                                                                                                                                                | Implementation                                                                      |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| 1   | *A path-following framework on fiber bundle for variational inequalities* — [arXiv:2606.00778](https://arxiv.org/abs/2606.00778), [Optimization Online](https://optimization-online.org/?p=34972)                    | `fiberbundle_vi/fpbvi_solver.py` — `fpbvi_solve`, simplex case $m = 1$              |
| 2   | *The fixed-point bundle method over product-of-simplex domains arising from game equilibria* — [arXiv:2609.16158](https://arxiv.org/abs/2609.16158), [Optimization Online](https://optimization-online.org/?p=36751) | `fiberbundle_vi/fpbvi_solver.py` — `fpbvi_solve`, product-of-simplex case $m \ge 1$ |

Applications of the solver:

- Variational inequalities provide a general framework for finding equilibria of vector fields. An equilibrium can occur where the vector field vanishes or, under constraints, where the field points outward at the boundary, so that no further movement in that direction is possible. This framework also captures fixed points of continuous maps on compact convex sets and, in particular, Nash equilibria in game theory.
- The solver acts directly on products of simplices, $\prod_i\Delta_{n_i}$. Variational inequalities on general polytopes or compact convex sets can be brought into this form by a suitable transformation, applied in user-defined preprocessing.

## Performance

The solver is tested on two experiment families:

- **VIs and games:** 36,000 highly nonlinear instances with dimensions `(m, n)` up to `(1, 1024)`, or from `(2, 128)` to `(128, 2)`, in both derivative-free and derivative-based modes, with the `gap_tol = 1e-5` target met on every instance.
- **Minimization benchmarks:** against SciPy's `trust-constr` on 26 dimensions × 6 classical problems × 10 starts. `fpbvi_solve` solves 100% of runs at `gap_tol = 1e-5`, `1e-8` and `1e-12`; `trust-constr` solves 95.6%, 65.7% and 24.2%. `fpbvi_solve` is also about 3.5×, 4.5× and 16.6× faster in median.

<p align="center">
  <img src="https://raw.githubusercontent.com/shb20tsinghua/FiberBundle_VI/main/docs/overview1.png" width="49%">
  <img src="https://raw.githubusercontent.com/shb20tsinghua/FiberBundle_VI/main/docs/overview2.png" width="49%">
</p>
<p align="center"><em>Illustration of linear convergence. Each figure is produced by a configured run in <code>main.py</code>.</em></p>

The per-instance tables behind these numbers are in [Experiments on VIs and Games](#experiments-on-vis-and-games) and [Experiments on Minimization Benchmarks](#experiments-on-minimization-benchmarks).

## Installation

```bash
pip install fiberbundle-vi
# Or,
# pip install fiberbundle_vi
```

This installs the package `fiberbundle_vi`, which only contains the Python files in `src`; see [What's in the package](#whats-in-the-package). Python ≥ 3.10, NumPy ≥ 2.2 and SciPy ≥ 1.15 are installed automatically.

## Try the Colab notebook without installation

A self-contained Colab notebook builds one operator on $\prod_i\Delta_{n_i}$ with arbitrary `dims`, solves it with `fpbvi_solve`, and plots the convergence trace.
It can use the custom operator, `nn_F`, `payoff_F`, or `grad_F`, in derivative-free or derivative-based mode, and can also enable the matrix-free mode.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shb20tsinghua/FiberBundle_VI/blob/main/examples/quickstart.ipynb)

## Quick start

`fpbvi_solve` is the only user entry point in the solver.
It needs a value function `value(x) -> F` and, for derivative-based mode, a separate Jacobian function `Jaco(x) -> JF`. Pass `matfree_rank=r` to use the matrix-free mode.

```python
import numpy as np
from fiberbundle_vi import fpbvi_solve


class CustomOperator:
    """F(x) = b + A x + x**2 / 2."""

    def __init__(self, A, b):
        self.A, self.b = A, b

    def value(self, x):  # derivative-free mode
        return self.b + self.A @ x + 0.5 * x**2

    def Jaco(self, x):  # derivative-based mode
        jacobian = self.A.copy()
        jacobian[np.diag_indices_from(jacobian)] += x
        return jacobian


dims = [8] * 2 + [10, 2]  # block dimensions
total = sum(dims)
rng = np.random.default_rng(0)
operator = CustomOperator(
    rng.standard_normal((total, total)),
    rng.standard_normal(total),
)
pi0 = np.concatenate([rng.dirichlet(np.ones(n)) for n in dims])  # interior start, flat

solution, info = fpbvi_solve(operator.value, pi0, dims, jac=None)           # dense derivative-free
solution, info = fpbvi_solve(operator.value, pi0, dims, jac=operator.Jaco)  # derivative-based
solution, info = fpbvi_solve(operator.value, pi0, dims, jac=None,
                             matfree_rank=16)  # matrix-free
```

## Solver API

```python
from fiberbundle_vi import fpbvi_solve

solution, info = fpbvi_solve(
    oper, pi0, dims, jac=None, matfree_rank=None, gap_tol=1e-8,
    corrector="auto", maxnit=5000,
    verbose=False, print_preci=6,
)
```

### `fpbvi_solve(...)` parameters

| Parameter      | Default  | Meaning                                                                                                                                                                                                                                                                                                                                                                             |
| -------------- | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `oper`         | required | The operator function on flat `(N,)` vectors. Expected ``value_Jaco(x) -> (F, JF)`` for ``jac=True``, and ``value(x) -> F`` for ``jac=False``, ``jac=None``, or a callable ``jac``. The required shapes are `F.shape == x.shape` and `JF.shape == x.shape + x.shape`.                                                                                                               |
| `pi0`          | required | Flat starting point in the interior of the product of simplices.                                                                                                                                                                                                                                                                                                                    |
| `dims`         | required | Block dimensions `(n_1, ..., n_m)`, with `sum_i n_i = pi0.size`.                                                                                                                                                                                                                                                                                                                    |
| `jac`          | `None`   | How to obtain the Jacobian. `True`: `oper` returns `(F, JF)`. `None` or `False`: derivative-free mode, the Jacobian is approximated internally with Broyden updates. Callable: `oper(x)` returns the function value and `jac(x)` returns the Jacobian.                                                                                                                              |
| `matfree_rank` | `None`   | Rank of the low-rank Broyden approximation for derivative-free input. If supplied and smaller than ``pi0.size``, the solver uses the matrix-free branch with a low-rank Jacobian and Woodbury solves. If ``None`` (the default), or if the rank is at least ``pi0.size``, the dense derivative-free branch is used. The parameter is ignored when an explicit Jacobian is supplied. |
| `gap_tol`      | `1e-8`   | Required precision. The solver stops when `max_i gap_i(π) <= gap_tol`, where `gap_i(π) = π_i^T F_i(π) - min_a F_{i,a}(π)`.                                                                                                                                                                                                                                                          |
| `corrector`    | `'auto'` | Corrector to use. `'kkt'` uses the corrector derived from the perturbed KKT conditions and `'barr'` uses the corrector derived from the barrier problem. `'auto'` switches between the two automatically.                                                                                                                                                                           |
| `maxnit`       | `5000`   | Maximum total number of predictor–corrector iterations.                                                                                                                                                                                                                                                                                                                             |
| `verbose`      | `False`  | `True` prints the iteration trace to stdout; `False` (the default) prints nothing.                                                                                                                                                                                                                                                                                                  |
| `print_preci`  | `6`      | Number of decimal places in the printed trace.                                                                                                                                                                                                                                                                                                                                      |

### Return value

`fpbvi_solve` returns `(solution, info)`:

|            | Meaning                                                                      |
| ---------- | ---------------------------------------------------------------------------- |
| `solution` | Final iterate as a flat array of shape `(N,)` in $\prod_i\Delta_{n_i}$.      |
| `info[0]`  | `nit` — total number of predictor–corrector iterations.                      |
| `info[1]`  | Final gap: $\max_i \mathrm{gap}_i(\pi)$.                                     |
| `info[2]`  | `barrier_sum` — final barrier-parameter sum, $\sum_i \mathbf{1}^\top\tau_i$. |
| `info[3]`  | `G_norm` — norm of the fixed-point bundle equation residual.                 |
| `info[4]`  | `avoid_n` — number of singularity-avoidance steps.                           |

When `verbose=True`, the solver prints a header followed by one row per predictor–corrector iteration to stdout. The columns are `nit | gap | barrier_sum | G_norm | d_sign | ratio | accept | eta | tan | avoid_n`.

## What's in the package

`pip install fiberbundle-vi` installs exactly six modules:

| Module                                 | Contents                                                                                                                                                                            |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fiberbundle_vi/__init__.py`           | Exports `fpbvi_solve` and `__version__`.                                                                                                                                            |
| `fiberbundle_vi/fpbvi_solver.py`       | The solver.                                                                                                                                                                         |
| `fiberbundle_vi/linear_solver.py`      | Dense linear equation solving and the low-rank linear equation solving.                                                                                                             |
| `fiberbundle_vi/block_operations.py`   | Internal `_BlockOperations` handling block algebra for uniform and ragged block dimensions.                                                                                         |
| `fiberbundle_vi/deriv_free_wrapper.py` | Internal `_DerivFreeWrapper` (dense) and `_LowRankDerivFreeWrapper` (low-rank) for derivative-free mode.                                                                            |
| `fiberbundle_vi/find_root_scipy.py`    | Bit-identical reimplementation of `scipy.optimize.elementwise.find_root`, used because it is faster than calling the SciPy function. See the SciPy documentation for the algorithm. |

Everything else — `main.py`, `builtin_models.py`, `benchmarks/`, `tests/`, `data/`, `docs/`, `examples/` — lives only in the [GitHub repository](https://github.com/shb20tsinghua/FiberBundle_VI).

## Repository guide

### Repository structure

| Path                         | Description                                                                                                                                                                                                   |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `main.py`                    | Experiment driver: construct and solve an instance, printing and plotting the iteration trace.                                                                                                                |
| `builtin_models.py`          | Built-in operator models `nn_F`, `payoff_F`, `grad_F`.                                                                                                                                                        |
| `src/fiberbundle_vi/`        | `fiberbundle-vi` package source files.                                                                                                                                                                        |
| `tests/test_fpbvi_solver.py` | Self-contained pytest suite for input validation, the bundle Jacobian, both correctors and the stopping rules.                                                                                                |
| `benchmarks/`                | Benchmarks with `trust-constr` on minimization with product-of-simplex constraints; see [Experiments on Minimization Benchmarks](#experiments-on-minimization-benchmarks).                                    |
| `data/`                      | Per-instance experiment logs of the three experiment families on general VIs (180 log files, 36,000 results); see [data/README.md](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/data/README.md). |
| `examples/quickstart.ipynb`  | Notebook for the Colab quickstart.                                                                                                                                                                            |

### Built-in operator models

`builtin_models.py` provides three model classes. `nn_F` and `payoff_F` are the random operators used in the paper experiments; they expose `value(x)`, which returns `F`, and `value_Jaco(x)`, which returns `(F, JF)`. `grad_F` wraps the classical minimization benchmark problems and exposes `fun(z)`, `grad(z)` and `hess(z)`.

These models live in the repository, not in the pip package (`pip install fiberbundle-vi` installs the solver only).

#### `nn_F` — neural-network operator

```python
nn_F(seed, layer_widths, activation)
```

A fully connected network with widths `layer_widths = [N, *hidden_layers, N]`, where `N = sum(dims)` is the flat dimension, and activation `0 = tanh`, `1 = sigmoid`, `2 = linear`. Weights use the rescaled Xavier normal distribution, which keeps the tanh activations out of saturation; biases are drawn from $N(0, 10^{-4})$. The input is a flat vector of length `N`; the value and Jacobian are returned flat, of shapes `(N,)` and `(N, N)`.

```python
from builtin_models import nn_F

network = nn_F(0, [256, 256, 256], 0)  # activation 0 = tanh
value, jacobian = network.value_Jaco(x)
```

#### `payoff_F` — payoff-tensor operator

```python
payoff_F(seed, dims, r)
```

This class represents the VI operator of a finite normal-form game with `m` players, where player `i` has `n_i` actions (`dims = [n_1, ..., n_m]`), as the gradient of a low-rank CP (canonical
polyadic) payoff function

$$f_i(\pi)=\sum_{r=1}^{R}\prod_{j=1}^{m}\left(U_{r,i,j}\,\pi_j\right),
\qquad
F_i(\pi)=\nabla_{\pi_i} f_i(\pi), \qquad \pi_i\in\Delta_{n_i} ,$$

reducing the storage from $\prod_i n_i$ to $R\sum_i n_i$. The entries of $U$ are drawn from $N(1, 1/m)$.

```python
from builtin_models import payoff_F

dims = [16] * 16
payoff = payoff_F(0, dims, sum(dims))  # 16 players, 16 actions each, CP rank R = 256
value, jacobian = payoff.value_Jaco(x)
```

#### `grad_F` — gradient-field operator

```python
grad_F(name, size)
```

The VI operator of classical minimization benchmark problems with product-of-simplex constraints

$$\min_{\pi} f({\rm flatten}(\pi))
\quad\text{subject to}\quad
\sum_a \pi_{i,a}=1,\ \pi_{i,a}\ge 0
\quad (i=1,\dots,m) .$$

`name` selects one of `rosenbrock`, `dixon_price`, `zakharov`, `quadratic`, `styblinski_tang` or `rastrigin`; `size = sum(dims)` is the flat dimension. The input is a flat vector of length `size`; `fun` returns a scalar, `grad` returns a flat gradient and `hess` returns the `(size, size)` Hessian.

```python
from builtin_models import grad_F

model = grad_F("zakharov", 10)
value = model.fun(x)       # scalar objective, not used by fpbvi_solve
gradient = model.grad(x)   # operator for VI
hessian = model.hess(x)    # Jacobian in shape x.shape + x.shape
```

### Run the configured experiment

`main.py` builds one operator and calls `fpbvi_solve`. Configure the run by editing the constants at the top of `main.py`. Then run:

```bash
python main.py
```

The default is a payoff-tensor game with `DIMS = [16] * 16 + [10, 2]`, CP rank `sum(DIMS) = 268` and seed `0` in matrix-based derivative-free mode. It prints the iteration trace and one result line such as:

```text
|  0  |True   |  393  |9.736664e-09|1.533936e-07|2.004509e-13|   5   |
```

The main settings are:

| Constant          | Explanation and associated settings                                                                                                                                                                                                                 |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SEED`            | Seed for the operator parameters and the random Dirichlet starting point.                                                                                                                                                                           |
| `DIMS`            | Block dimensions of the product-of-simplex domain, for example `[3, 5, 8]` (or `[n] * m` for the uniform case).                                                                                                                                     |
| `DERIVATIVE_FREE` | `True` uses derivative-free mode; `False` uses the operator's Jacobian.                                                                                                                                                                             |
| `MATFREE_RANK`    | Rank for the matrix-free mode. `None` (default) uses the dense branch; set an integer smaller than `sum(DIMS)` to enable matrix-free mode. Ignored when `DERIVATIVE_FREE = False`.                                                                  |
| `MODEL_NN`        | Neural-network operator. The network has widths `[N, *HIDDEN_LAYERS, N]` with `N = sum(DIMS)`; configure `HIDDEN_LAYERS` (default `[N]`). Example: `MODEL = MODEL_NN; HIDDEN_LAYERS = [256, 128]`.                                                  |
| `MODEL_PAYOFF`    | Payoff-tensor operator. The payoff tensor has `m` players, with numbers of actions `DIMS`, and CP rank `RANK` (default `sum(DIMS)`). Example: `MODEL = MODEL_PAYOFF; RANK = 256`.                                                                   |
| `MODEL_GRAD`      | Gradient-field operator. Select the field with `GRAD_PROBLEM` (default `"rosenbrock"`); options are `rosenbrock`, `dixon_price`, `zakharov`, `quadratic`, `styblinski_tang`, `rastrigin`. Example: `MODEL = MODEL_GRAD; GRAD_PROBLEM = "zakharov"`. |
| `PLOT`            | Set `PLOT = True` to plot the iteration trace. The figure is written to `PLOT_OUTPUT` (default `docs/overview.png`).                                                                                                                                |

### Experiment data

`data/` holds the per-instance logs of the three experiment families on general VIs: 180 log files, 36,000 results. See [data/README.md](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/data/README.md) for the layout and reading instructions.

## Experiments on VIs and Games

The headline experiments use the single-level `fpbvi_solve` iteration in derivative-free mode. Each iteration is one predictor step plus one corrector step, with accept/reject step-size adaptation. Unlike the classical two-level iteration, there is no inner corrector subiteration loop.

The single-level derivative-based implementation and the two-level derivative-based implementation are also included in the experiments.
The two-level derivative-based runs are based on release v0.1.0. The single-level derivative-based and single-level derivative-free runs are based on release v0.2.0, and the latest release has strictly better performance.
See [data/README.md](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/data/README.md) for the 36,000 per-instance results of the entire experiment.

All settings use `gap_tol = 1e-5`, 200 instances per setting (seeds `0 ... 199`), and the algorithm converged on every instance. Tables 1 and 2 report the mean and median iteration counts as `int(mean(nit)) / int(median(nit))`.

### $\mathrm{VI}(F,\Delta_n)$ — simplex case (`m = 1`)

- **Operator:** tanh network, Xavier normal initialization, architecture `[n, n, n]` with `n` from 2 to 1024, and `[256]*d` with depth `d` from 2 to 8.
- **Starting point:** random in $\Delta_n$ (shape `(1, n)`).
- **Precision:** `gap_tol = 1e-5`, i.e. $\mathrm{gap}(\sigma)\le 1\text{e-}5$.
- **Correctors:** both the KKT corrector and the barrier corrector.
- **Dense derivative-free:** `jac=False`, `matfree_rank=None`.
- **Instances:** 200 per setting, 6400 in total. The algorithm converged on every instance.

**Table 1.** Iteration counts (mean / median) solving $\mathrm{VI}(F,\Delta_n)$ with the single-level derivative-free iteration.

| Architecture | `n` or `d` | KKT       | Barrier   |
| ------------ | ---------- | --------- | --------- |
| `[n, n, n]`  | 2          | 163 / 166 | 163 / 166 |
| `[n, n, n]`  | 4          | 171 / 171 | 171 / 171 |
| `[n, n, n]`  | 8          | 179 / 173 | 176 / 173 |
| `[n, n, n]`  | 16         | 176 / 174 | 176 / 174 |
| `[n, n, n]`  | 32         | 181 / 176 | 181 / 175 |
| `[n, n, n]`  | 64         | 192 / 185 | 203 / 185 |
| `[n, n, n]`  | 128        | 219 / 208 | 221 / 208 |
| `[n, n, n]`  | 256        | 272 / 250 | 273 / 252 |
| `[n, n, n]`  | 512        | 359 / 337 | 349 / 322 |
| `[n, n, n]`  | 1024       | 606 / 557 | 443 / 400 |
| `[256]*d`    | 2          | 294 / 264 | 298 / 267 |
| `[256]*d`    | 3          | 272 / 250 | 273 / 252 |
| `[256]*d`    | 4          | 268 / 250 | 276 / 253 |
| `[256]*d`    | 5          | 263 / 248 | 265 / 248 |
| `[256]*d`    | 6          | 255 / 243 | 258 / 246 |
| `[256]*d`    | 7          | 259 / 240 | 259 / 243 |
| `[256]*d`    | 8          | 253 / 242 | 255 / 242 |

For the tanh network with Xavier normal initialization, the function complexity actually *decreases*
as the depth increases, which is why the iteration count generally falls with `d`.

When the dimension is large, the KKT corrector needs more iterations than the barrier corrector, because its barrier residual contains a `1/pi_i` term that can overflow when some `pi_i[a]` is small; this becomes more likely as `n` grows.

### $\mathrm{VI}(F,\Delta_n^m)$ — product-of-simplex case (`m > 1`)

- **Operators:**
  - *Neural-network model:* tanh network with architecture `[mn, mn, mn]`, Xavier normal initialization.
  - *Payoff-tensor model:* low-rank CP payoff with `R = mn`, `U ~ N(1, 1/m)`.
- **Starting point:** random in $\Delta_n^m$.
- **Precision:** `gap_tol = 1e-5`, i.e. $\mathrm{gap}_i(\pi)\le 1\text{e-}5$ for every player.
- **Corrector:** barrier corrector only (`corrector="barr"`).
- **Dense derivative-free:** `jac=False`, `matfree_rank=None`.
- **Dimensions:** fixed player number `m = 8` with action number `n` from 2 to 32; fixed action number `n = 8` with player number `m` from 2 to 32; fixed total dimension `mn = 256` with `(m, n)` from `(2, 128)` to `(128, 2)`.
- **Instances:** 200 per setting, 5600 in total. The algorithm converged on every instance.

**Table 2.** Iteration counts (mean / median) solving $\mathrm{VI}(F,\Delta_n^m)$ with the single-level derivative-free iteration.

| `m`, `n` | NN        | Payoff    |
| -------- | --------- | --------- |
| 8,2      | 175 / 173 | 173 / 173 |
| 8,4      | 181 / 176 | 179 / 174 |
| 8,8      | 198 / 188 | 187 / 178 |
| 8,16     | 251 / 228 | 210 / 201 |
| 8,32     | 409 / 342 | 310 / 289 |
| 2,8      | 176 / 174 | 174 / 174 |
| 4,8      | 181 / 175 | 178 / 174 |
| 8,8      | 198 / 188 | 187 / 178 |
| 16,8     | 264 / 235 | 218 / 203 |
| 32,8     | 494 / 427 | 374 / 333 |
| 2,128    | 320 / 280 | 271 / 266 |
| 4,64     | 371 / 313 | 283 / 270 |
| 8,32     | 409 / 342 | 310 / 289 |
| 16,16    | 469 / 386 | 344 / 314 |
| 32,8     | 494 / 427 | 374 / 333 |
| 64,4     | 438 / 393 | 369 / 339 |
| 128,2    | 297 / 248 | 251 / 225 |

Solving with the payoff operator is significantly easier than with the neural-network operator:
networks produce stronger nonlinearity and a more twisted singular manifold.

### Cost per Iteration

The cost of a run can be estimated as `CPU time ≈ nit × c`, where `c` is the average CPU time per
solver iteration. The figure below gives `c` for both problem families. The values are measured with `gap_tol=1e-5`.

![Average CPU time per solver iteration](https://raw.githubusercontent.com/shb20tsinghua/FiberBundle_VI/main/docs/cpu_per_iteration.png)

In the left panel (simplex VI with the neural-network operator), `c` grows smoothly with the
dimension `n` for both correctors; the barrier corrector is slightly more expensive because it solves
a scalar root per iteration. In the right panel (product-of-simplex VI with the barrier corrector), the total
dimension is fixed at `m*n = 256`, so the comparison isolates the shape: the payoff-tensor cost grows
strongly with `m` (but still polynomially), because the Jacobian assembly cost grows with the number of player blocks, while
the neural-network operator — with architecture `[256, 256, 256]` for every shape in this test — stays
at about constant.

**Caveats.** `c` is hardware-dependent (reference machine: Intel Tiger Lake laptop, 8 logical cores,
Windows, NumPy 2.5/OpenBLAS, SciPy 1.18, Python 3.14); expect ±20–30% on another machine. Use the
values as an order-of-magnitude guide, not as a benchmark.

## Experiments on Minimization Benchmarks

SciPy's `trust-constr` is a widely used general-purpose minimizer, and `fpbvi_solve` applies to minimization over product-of-simplex constraints by using the gradient as the operator. `benchmarks/trust_constr_comparison.py` compares the two methods on the minimization problem defined by `grad_F`. The six smooth test functions — Rosenbrock, an ill-conditioned quadratic, Styblinski–Tang, Rastrigin, Dixon–Price and Zakharov — are evaluated on the flattened point on feasible set $\Delta_n^m$. The two methods are:

| Method         | Solver                                                                                                                                 |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `trust-constr` | `scipy.optimize.minimize` with product-of-simplex constraint given by `Bounds` and `LinearConstraint`, analytic gradient, Hessian-free |
| `fpbvi-auto`   | `fpbvi_solve(grad, x0, dims, jac=False, corrector="auto")`, derivative-free                                                            |

Both methods use the same gap optimality measure and stopping rule. `fpbvi_solve` stops on this gap directly; `trust-constr` is stopped on the same gap by a callback, with its native criteria disabled.

The full tables — one per tolerance, all 26 shapes, and all four metrics (solved rate, median time, median iterations, median final gap) — are in [`benchmarks/README.md`](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/benchmarks/README.md). They summarize the results in [`benchmark_1e-5.log`](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/benchmarks/benchmark_1e-5.log), [`benchmark_1e-8.log`](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/benchmarks/benchmark_1e-8.log) and [`benchmark_1e-12.log`](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/benchmarks/benchmark_1e-12.log). Each shape row aggregates the six test problems and ten starting points.

The table below shows the aggregate row of each tolerance.

| gap_tol | trust-constr solved | trust-constr median (s) | trust-constr nit | trust-constr gap | fpbvi-auto solved | fpbvi-auto median (s) | fpbvi-auto nit | fpbvi-auto gap |
| ------- | ------------------- | ----------------------- | ---------------- | ---------------- | ----------------- | --------------------- | -------------- | -------------- |
| 1e-5    | 1492/1560           | 0.1208                  | 40               | 5.627e-06        | 1560/1560         | 0.0343                | 73             | 7.471e-06      |
| 1e-8    | 1025/1560           | 0.2423                  | 62               | 8.028e-09        | 1560/1560         | 0.0540                | 90             | 7.825e-09      |
| 1e-12   | 378/1560            | 1.1509                  | 1200             | 1.021e-09        | 1560/1560         | 0.0694                | 108            | 7.905e-13      |

![Solved rate and median wall-clock time at gap_tol = 1e-5, 1e-8 and 1e-12, fpbvi-auto versus trust-constr](https://raw.githubusercontent.com/shb20tsinghua/FiberBundle_VI/main/docs/benchmark_summary.png)

`fpbvi-auto` solved all 1,560 runs at all three tolerances. `trust-constr` solved 1492/1560 (95.6%) at `1e-5`, 1025/1560 (65.7%) at `1e-8` and 378/1560 (24.2%) at `1e-12`. The overall median wall-clock times are 0.0343 s versus 0.1208 s at `1e-5` (about 3.5× faster for `fpbvi-auto`), 0.0540 s versus 0.2423 s at `1e-8` (about 4.5×), and 0.0694 s versus 1.1509 s at `1e-12` (about 16.6×).

## Citation

```bibtex
@misc{paper1,
      title={A path-following framework on fiber bundle for variational inequalities},
      author={Hongbo Sun},
      year={2026},
      eprint={2606.00778},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2606.00778}
}

@misc{paper2,
      title={The fixed-point bundle method over product-of-simplex domains arising from game equilibria},
      author={Hongbo Sun},
      year={2026},
      eprint={2609.16158},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2609.16158}
}
```

## License

Released under the [MIT License](https://github.com/shb20tsinghua/FiberBundle_VI/blob/main/LICENSE).

---

If you find this repository useful, a ⭐ is much appreciated. Questions and suggestions are welcome
in the [issue tracker](https://github.com/shb20tsinghua/FiberBundle_VI/issues).
